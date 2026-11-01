#include "server-disk-cache.h"

#include "server-common.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

// Upstream moved off nlohmann and server-common.h now declares
// `using json = common_json;`. Re-aliasing it here is a redefinition, so the
// local alias is gone and this file uses upstream's. Key ORDER is therefore no
// longer guaranteed on write (this used to be ordered_json), which is fine: the
// index is addressed by content hash and parsed by key, never by position.

uint64_t server_disk_cache::identity_hash64(const std::string & text) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char c : text) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

static int64_t server_disk_cache_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

server_disk_cache_identity_builder::server_disk_cache_identity_builder() {
    add("identity_schema", "rupayan_llama_disk_identity.v2");
}

void server_disk_cache_identity_builder::add(const std::string & key, const std::string & value) {
    data += std::to_string(key.size());
    data.push_back(':');
    data += key;
    data.push_back('=');
    data += std::to_string(value.size());
    data.push_back(':');
    data += value;
    data.push_back(';');
}

void server_disk_cache_identity_builder::add_i64(const std::string & key, int64_t value) {
    add(key, std::to_string(value));
}

void server_disk_cache_identity_builder::add_u64(const std::string & key, uint64_t value) {
    add(key, std::to_string(value));
}

void server_disk_cache_identity_builder::add_bool(const std::string & key, bool value) {
    add(key, value ? "1" : "0");
}

void server_disk_cache_identity_builder::add_float(const std::string & key, float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "unexpected float width");
    std::memcpy(&bits, &value, sizeof(bits));
    std::ostringstream encoded;
    encoded << std::hex << std::setfill('0') << std::setw(8) << bits;
    add(key, encoded.str());
}

void server_disk_cache_identity_builder::add_file(const std::string & key, const std::string & path) {
    std::error_code ec;
    const std::filesystem::path absolute = path.empty()
        ? std::filesystem::path()
        : std::filesystem::absolute(path, ec);
    add(key + ".path", ec ? path : absolute.string());
    ec.clear();
    const uint64_t size = path.empty() ? 0 : std::filesystem::file_size(path, ec);
    add_bool(key + ".exists", !path.empty() && !ec);
    add_u64(key + ".size", ec ? 0 : size);
    ec.clear();
    const auto modified = path.empty() ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(path, ec);
    add_i64(key + ".mtime", ec || path.empty() ? 0 : modified.time_since_epoch().count());
}

bool server_disk_cache_save_policy::should_attempt(int slot_id, uint64_t content_hash, int64_t now_ms) {
    auto it = slots.find(slot_id);
    if (it == slots.end()) {
        return true;
    }
    slot_state & state = it->second;
    if (state.content_hash != content_hash) {
        slots.erase(it);
        return true;
    }
    return !state.complete && !state.permanent && now_ms >= state.next_retry_ms;
}

void server_disk_cache_save_policy::mark_success(int slot_id, uint64_t content_hash) {
    slot_state & state = slots[slot_id];
    state = {};
    state.content_hash = content_hash;
    state.complete = true;
}

void server_disk_cache_save_policy::mark_failure(
        int slot_id, uint64_t content_hash, bool retryable, int64_t now_ms) {
    slot_state & state = slots[slot_id];
    if (state.content_hash != content_hash) {
        state = {};
        state.content_hash = content_hash;
    }
    state.complete = false;
    state.permanent = !retryable;
    if (!retryable) {
        state.next_retry_ms = std::numeric_limits<int64_t>::max();
        return;
    }
    state.failures = std::min<uint32_t>(state.failures + 1, 32);
    const uint32_t shift = std::min<uint32_t>(state.failures - 1, 16);
    const int64_t delay = std::min<int64_t>(RETRY_MAX_MS, RETRY_BASE_MS << shift);
    state.next_retry_ms = now_ms > std::numeric_limits<int64_t>::max() - delay
        ? std::numeric_limits<int64_t>::max()
        : now_ms + delay;
}

static bool server_disk_cache_regular_file(const std::filesystem::path & path, uint64_t & size) {
    std::error_code ec;
    const auto symlink_status = std::filesystem::symlink_status(path, ec);
    if (ec || std::filesystem::is_symlink(symlink_status) || !std::filesystem::is_regular_file(symlink_status)) {
        return false;
    }
    const auto value = std::filesystem::file_size(path, ec);
    if (ec) {
        return false;
    }
    size = value;
    return true;
}

static std::string server_disk_cache_owned_basename(const std::string & name) {
    if (server_disk_cache::valid_entry_filename(name)) {
        return name;
    }
    static const char * suffixes[] = { ".ckpt.tmp.tmp", ".dft.tmp", ".ckpt.tmp", ".dft", ".ckpt", ".tmp" };
    for (const char * suffix : suffixes) {
        const size_t suffix_size = std::char_traits<char>::length(suffix);
        if (name.size() > suffix_size && name.compare(name.size() - suffix_size, suffix_size, suffix) == 0) {
            const std::string base = name.substr(0, name.size() - suffix_size);
            if (server_disk_cache::valid_entry_filename(base)) {
                return base;
            }
        }
    }
    return {};
}

server_disk_cache::server_disk_cache(
        const std::string & root,
        uint64_t limit_bytes_,
        const std::string & identity_,
        const std::string & namespace_key) : limit_bytes(limit_bytes_) {
    std::ostringstream hashed;
    hashed << std::hex << std::setfill('0') << std::setw(16) << identity_hash64(identity_);
    identity = hashed.str();

    std::ostringstream namespace_hashed;
    namespace_hashed << std::hex << std::setfill('0') << std::setw(16)
                     << identity_hash64(namespace_key.empty() ? identity_ : namespace_key);

    std::filesystem::path root_path(root);
    std::filesystem::path cache_path = root_path / ("model_" + namespace_hashed.str());
    std::error_code ec;
    std::filesystem::create_directories(cache_path, ec);
    if (ec || !std::filesystem::is_directory(cache_path, ec)) {
        SRV_WRN("disk cache directory is unavailable: %s\n", cache_path.string().c_str());
        return;
    }

    dir = cache_path.string();
    if (!dir.empty() && dir.back() != std::filesystem::path::preferred_separator) {
        dir.push_back(std::filesystem::path::preferred_separator);
    }
    usable = limit_bytes > 0;
}

server_disk_cache::~server_disk_cache() {
    save_index(true);
}

std::vector<uint64_t> server_disk_cache::chain_hashes(const llama_tokens & tokens) {
    std::vector<uint64_t> out;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < tokens.size(); ++i) {
        h ^= (uint64_t) (uint32_t) tokens[i];
        h *= 0x100000001b3ull;
        if ((i + 1) % BLOCK == 0) {
            out.push_back(h);
        }
    }
    return out;
}

uint64_t server_disk_cache::content_hash(const llama_tokens & tokens) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const llama_token token : tokens) {
        h ^= (uint64_t) (uint32_t) token;
        h *= 0x100000001b3ull;
    }
    h ^= (uint64_t) tokens.size();
    h *= 0x100000001b3ull;
    return h;
}

uint64_t server_disk_cache::cache_key_hash(const llama_tokens & tokens, uint64_t variant) {
    uint64_t hash = content_hash(tokens);
    if (variant == 0) {
        return hash; // preserve base-model filenames from the original format
    }
    hash ^= variant;
    hash *= 0x100000001b3ull;
    hash ^= variant >> 32;
    hash *= 0x100000001b3ull;
    return hash;
}

bool server_disk_cache::valid_entry_filename(const std::string & name) {
    if (name.size() != 23 || name.compare(0, 3, "kv_") != 0 || name.compare(19, 4, ".bin") != 0) {
        return false;
    }
    return std::all_of(name.begin() + 3, name.begin() + 19, [](unsigned char c) {
        return std::isdigit(c) || (c >= 'a' && c <= 'f');
    });
}

std::string server_disk_cache::index_path() const {
    return dir + "index.json";
}

std::string server_disk_cache::state_path(const std::string & name) const {
    return valid_entry_filename(name) ? dir + name : std::string();
}

std::string server_disk_cache::draft_path(const std::string & name) const {
    const std::string state = state_path(name);
    return state.empty() ? std::string() : state + ".dft";
}

std::string server_disk_cache::temp_path(const std::string & name) const {
    const std::string final_path = state_path(name);
    return final_path.empty() ? std::string() : final_path + ".tmp";
}

bool server_disk_cache::publish_temp(const std::string & temporary, const std::string & final_path) const {
    if (temporary.empty() || final_path.empty()) {
        return false;
    }
#if defined(_WIN32)
    return MoveFileExW(
        std::filesystem::path(temporary).c_str(),
        std::filesystem::path(final_path).c_str(),
        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(temporary, final_path, ec);
    return !ec;
#endif
}

void server_disk_cache::remove_file(const std::string & path) const {
    if (path.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void server_disk_cache::load_index() {
    entries.clear();
    if (!usable) {
        return;
    }

    std::error_code ec;
    const uint64_t index_bytes = std::filesystem::file_size(index_path(), ec);
    if (ec) {
        reconcile_files();
        return;
    }
    if (index_bytes > MAX_INDEX_BYTES) {
        SRV_WRN("disk cache index exceeds the %llu MiB safety limit; starting empty\n",
                (unsigned long long) (MAX_INDEX_BYTES / (1024 * 1024)));
        stats.rejected_entries++;
        remove_file(index_path());
        reconcile_files();
        return;
    }

    std::ifstream in(index_path(), std::ios::binary);
    try {
        // Upstream replaced nlohmann::json with common_json, whose parse() takes
        // a string rather than a stream, so read the index in first. The size is
        // already bounded by the MAX_INDEX_BYTES check above.
        const std::string index_text((std::istreambuf_iterator<char>(in)),
                                      std::istreambuf_iterator<char>());
        const json document = json::parse(index_text);
        in.close(); // Windows cannot atomically replace an index that is still open
        const json * data = &document;
        if (document.is_object()) {
            if (document.value("schema", "") != "rupayan_llama_disk_cache.v2" ||
                document.value("identity", "") != identity ||
                !document.contains("entries")) {
                SRV_WRN("%s", "disk cache index schema or model identity mismatch; starting empty\n");
                in.close();
                remove_file(index_path());
                reconcile_files();
                return;
            }
            data = &document.at("entries");
        }
        if (!data->is_array()) {
            throw std::runtime_error("entries must be an array");
        }

        std::set<std::string> seen;
        for (const auto & item : *data) {
            try {
                entry cur;
                cur.file      = item.at("file").get<std::string>();
                cur.n_tokens  = item.at("n_tokens").get<int64_t>();
                cur.last_used = item.at("last_used").get<int64_t>();
                cur.chain     = item.at("chain").get<std::vector<uint64_t>>();
                cur.has_draft = item.value("has_draft", false);
                const bool has_checkpoint_metadata = item.contains("has_checkpoint");
                cur.has_checkpoint = item.value("has_checkpoint", false);
                cur.variant = item.value("variant", (uint64_t) 0);

                if (!valid_entry_filename(cur.file) ||
                    cur.n_tokens < (int64_t) BLOCK ||
                    cur.last_used < 0 ||
                    cur.chain.size() != (size_t) cur.n_tokens / BLOCK ||
                    !seen.insert(cur.file).second) {
                    throw std::runtime_error("invalid metadata");
                }

                uint64_t state_bytes = 0;
                if (!server_disk_cache_regular_file(state_path(cur.file), state_bytes)) {
                    throw std::runtime_error("state file missing or unsafe");
                }
                cur.bytes = state_bytes;

                if (cur.has_draft) {
                    uint64_t draft_bytes = 0;
                    if (!server_disk_cache_regular_file(draft_path(cur.file), draft_bytes) ||
                        draft_bytes > std::numeric_limits<uint64_t>::max() - cur.bytes) {
                        throw std::runtime_error("draft state file missing or unsafe");
                    }
                    cur.bytes += draft_bytes;
                }

                uint64_t checkpoint_bytes = 0;
                const std::string checkpoint = state_path(cur.file) + ".ckpt";
                if (std::filesystem::exists(checkpoint, ec)) {
                    if (!server_disk_cache_regular_file(checkpoint, checkpoint_bytes) ||
                        checkpoint_bytes > std::numeric_limits<uint64_t>::max() - cur.bytes) {
                        throw std::runtime_error("checkpoint file unsafe");
                    }
                    cur.bytes += checkpoint_bytes;
                    if (!has_checkpoint_metadata) {
                        cur.has_checkpoint = true; // migrate pre-field v2 entries
                        dirty = true;
                    }
                } else if (cur.has_checkpoint) {
                    throw std::runtime_error("required checkpoint file missing");
                }
                entries.push_back(std::move(cur));
            } catch (const std::exception & e) {
                stats.rejected_entries++;
                dirty = true;
                SRV_WRN("disk cache rejected index entry: %s\n", e.what());
            }
        }
    } catch (const std::exception & e) {
        SRV_WRN("disk cache index unreadable, starting empty: %s\n", e.what());
        entries.clear();
        in.close();
        remove_file(index_path());
        reconcile_files();
        return;
    }

    evict_to_fit(0);
    if (dirty) {
        save_index(true);
    }
    reconcile_files();
}

bool server_disk_cache::save_index(bool force) {
    if (!usable || !dirty) {
        return true;
    }
    const int64_t now_ms = server_disk_cache_now_ms();
    if (!force && last_index_save_ms != 0 && now_ms - last_index_save_ms < 5000) {
        return true;
    }

    json data = json::array();
    for (const auto & cur : entries) {
        data.push_back({
            {"file",      cur.file},
            {"n_tokens",  cur.n_tokens},
            {"bytes",     cur.bytes},
            {"last_used", cur.last_used},
            {"chain",     cur.chain},
            {"has_draft", cur.has_draft},
            {"has_checkpoint", cur.has_checkpoint},
            {"variant", cur.variant},
        });
    }
    const json document = {
        {"schema", "rupayan_llama_disk_cache.v2"},
        {"identity", identity},
        {"entries", std::move(data)},
    };

    const std::string temporary = index_path() + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out.good()) {
            SRV_WRN("%s", "disk cache could not open temporary index\n");
            return false;
        }
        out << document.dump();
        out.flush();
        if (!out.good()) {
            SRV_WRN("%s", "disk cache could not write temporary index\n");
            return false;
        }
    }
    if (!publish_temp(temporary, index_path())) {
        SRV_WRN("%s", "disk cache could not atomically publish index\n");
        remove_file(temporary);
        return false;
    }

    dirty = false;
    last_index_save_ms = now_ms;
    stats.index_writes++;
    return true;
}

server_disk_cache::entry * server_disk_cache::find_best(
        const std::vector<uint64_t> & chain_task,
        uint64_t variant,
        size_t & matched_tokens) {
    entry * best = nullptr;
    size_t best_blocks = 0;
    for (auto & cur : entries) {
        if (cur.variant != variant) {
            continue;
        }
        size_t blocks = 0;
        const size_t lim = std::min(cur.chain.size(), chain_task.size());
        while (blocks < lim && cur.chain[blocks] == chain_task[blocks]) {
            ++blocks;
        }
        if (blocks == 0) {
            continue;
        }
        const bool lower_cost_tie = best && blocks == best_blocks &&
            (cur.n_tokens < best->n_tokens ||
             (cur.n_tokens == best->n_tokens &&
              (cur.bytes < best->bytes ||
               (cur.bytes == best->bytes &&
                (cur.last_used > best->last_used ||
                 (cur.last_used == best->last_used && cur.file < best->file))))));
        if (!best || blocks > best_blocks || lower_cost_tie) {
            best_blocks = blocks;
            best = &cur;
        }
    }
    matched_tokens = best_blocks * BLOCK;
    return best;
}

void server_disk_cache::mark_hit(entry & cur, size_t matched_tokens_) {
    stats.hits++;
    stats.restored_bytes += cur.bytes;
    stats.restored_tokens += (uint64_t) cur.n_tokens;
    stats.matched_tokens += std::min<uint64_t>((uint64_t) cur.n_tokens, matched_tokens_);
    if ((uint64_t) cur.n_tokens > matched_tokens_) {
        stats.rollback_tokens += (uint64_t) cur.n_tokens - matched_tokens_;
    }
    cur.last_used = (int64_t) std::time(nullptr);
    dirty = true;
    save_index(false);
}

void server_disk_cache::remove_entry_files(const entry & cur) const {
    const std::string path = state_path(cur.file);
    remove_file(path);
    remove_file(draft_path(cur.file));
    remove_file(path + ".ckpt");
}

void server_disk_cache::reconcile_files() {
    if (!usable || dir.empty()) {
        return;
    }

    std::set<std::string> keep;
    for (const auto & cur : entries) {
        keep.insert(cur.file);
        if (cur.has_checkpoint) {
            keep.insert(cur.file + ".ckpt");
        }
        if (cur.has_draft) {
            keep.insert(cur.file + ".dft");
        }
    }

    uint64_t files_removed = 0;
    uint64_t bytes_removed = 0;
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, std::filesystem::directory_options::skip_permission_denied, ec);
    const std::filesystem::directory_iterator end;
    while (!ec && it != end) {
        const std::filesystem::path path = it->path();
        const std::string name = path.filename().string();
        const std::string base = server_disk_cache_owned_basename(name);
        const bool temporary = name == "index.json.tmp" ||
                               (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0);
        const bool remove = name == "index.json.tmp" ||
                            (!base.empty() && (temporary || keep.find(name) == keep.end()));
        if (remove) {
            uint64_t bytes = 0;
            server_disk_cache_regular_file(path, bytes);
            std::error_code remove_ec;
            if (std::filesystem::remove(path, remove_ec) && !remove_ec) {
                files_removed++;
                if (bytes > std::numeric_limits<uint64_t>::max() - bytes_removed) {
                    bytes_removed = std::numeric_limits<uint64_t>::max();
                } else {
                    bytes_removed += bytes;
                }
            }
        }
        it.increment(ec);
    }
    if (ec) {
        SRV_WRN("disk cache reconciliation stopped early: %s\n", ec.message().c_str());
    }
    if (files_removed > 0) {
        stats.orphan_files_removed += files_removed;
        if (bytes_removed > std::numeric_limits<uint64_t>::max() - stats.orphan_bytes_removed) {
            stats.orphan_bytes_removed = std::numeric_limits<uint64_t>::max();
        } else {
            stats.orphan_bytes_removed += bytes_removed;
        }
        SRV_INF("disk cache removed %llu orphan/temporary file(s), reclaiming %.1f MiB\n",
                (unsigned long long) files_removed, bytes_removed / (1024.0 * 1024.0));
    }
}

bool server_disk_cache::erase(entry * cur) {
    if (!cur || entries.empty()) {
        return false;
    }
    const auto offset = cur - entries.data();
    if (offset < 0 || (size_t) offset >= entries.size()) {
        return false;
    }
    remove_entry_files(entries[(size_t) offset]);
    entries.erase(entries.begin() + offset);
    dirty = true;
    return save_index(true);
}

uint64_t server_disk_cache::total_bytes() const {
    uint64_t sum = 0;
    for (const auto & cur : entries) {
        if (cur.bytes > std::numeric_limits<uint64_t>::max() - sum) {
            return std::numeric_limits<uint64_t>::max();
        }
        sum += cur.bytes;
    }
    return sum;
}

uint64_t server_disk_cache::draft_entries() const {
    return std::count_if(entries.begin(), entries.end(), [](const entry & cur) {
        return cur.has_draft;
    });
}

uint64_t server_disk_cache::checkpoint_entries() const {
    return std::count_if(entries.begin(), entries.end(), [](const entry & cur) {
        return cur.has_checkpoint;
    });
}

uint64_t server_disk_cache::variant_entries() const {
    return std::count_if(entries.begin(), entries.end(), [](const entry & cur) {
        return cur.variant != 0;
    });
}

bool server_disk_cache::evict_to_fit(uint64_t incoming, const std::string & replacing) {
    if (incoming > limit_bytes) {
        return false;
    }

    uint64_t used = total_bytes();
    auto same = std::find_if(entries.begin(), entries.end(), [&](const entry & cur) {
        return cur.file == replacing;
    });
    if (same != entries.end()) {
        used -= std::min(used, same->bytes);
    }

    while (!entries.empty() && (used > limit_bytes - incoming)) {
        auto it = std::min_element(entries.begin(), entries.end(), [&](const entry & a, const entry & b) {
            if (a.file == replacing) return false;
            if (b.file == replacing) return true;
            return a.last_used < b.last_used;
        });
        if (it == entries.end() || it->file == replacing) {
            return false;
        }
        SRV_INF("disk cache evicting %s (%.1f MiB)\n", it->file.c_str(), it->bytes / (1024.0 * 1024.0));
        used -= std::min(used, it->bytes);
        remove_entry_files(*it);
        entries.erase(it);
        stats.evictions++;
        dirty = true;
    }
    return used <= limit_bytes - incoming;
}

void server_disk_cache::upsert(entry cur) {
    auto it = std::find_if(entries.begin(), entries.end(), [&](const entry & old) {
        return old.file == cur.file;
    });
    if (it == entries.end()) {
        entries.push_back(std::move(cur));
    } else {
        *it = std::move(cur);
    }
    dirty = true;
}
