#include "server-disk-cache.h"
#include "server-task.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

// json comes from server-task.h -> server-common.h, which now declares
// `using json = common_json`. Declaring nlohmann::ordered_json here as well is
// a redefinition with a different type.

// /metrics is prometheus text now, so assertions read a line out of it:
//   llamacpp:disk_cache_hits_total 11
static bool metric_equals(const std::string & text, const std::string & name, double expected) {
    const std::string key = "llamacpp:" + name + " ";
    size_t pos = text.find("\n" + key);
    if (pos == std::string::npos) {
        if (text.compare(0, key.size(), key) != 0) {
            return false;
        }
        pos = 0;
    } else {
        pos += 1;
    }
    const size_t vstart = pos + key.size();
    const size_t vend   = text.find('\n', vstart);
    const std::string value = text.substr(vstart, vend == std::string::npos ? vend : vend - vstart);
    try {
        return std::stod(value) == expected;
    } catch (...) {
        return false;
    }
}

static void require(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "test-server-disk-cache: " << message << '\n';
        std::exit(1);
    }
}

static void write_bytes(const std::string & path, size_t count, char value = 'x') {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(out.good(), "could not open test file");
    const std::string data(count, value);
    out.write(data.data(), data.size());
    require(out.good(), "could not write test file");
}

static std::string read_all(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "could not read test file");
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int main() {
    namespace fs = std::filesystem;
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() / ("rupayan-llama-disk-cache-test-" + std::to_string(unique));
    fs::create_directories(root);

    require(server_disk_cache::valid_entry_filename("kv_0123456789abcdef.bin"), "valid name rejected");
    require(!server_disk_cache::valid_entry_filename("../kv_0123456789abcdef.bin"), "traversal name accepted");
    require(!server_disk_cache::valid_entry_filename("kv_0123456789ABCDEF.bin"), "non-canonical name accepted");
    require(!server_disk_cache::valid_entry_filename("index.json"), "unrelated name accepted");

    const std::string identity_file = (root / "identity-model.gguf").string();
    write_bytes(identity_file, 3, 'm');
    const auto make_identity = [&](int spec_type) {
        server_disk_cache_identity_builder identity;
        identity.add("build", "509|with=delimiters");
        identity.add_file("model", identity_file);
        identity.add_i64("n_ctx", 4096);
        identity.add_bool("kv_unified", true);
        identity.add_float("rope_scale", 1.0f);
        identity.add_i64("spec.type.0", spec_type);
        return identity.str();
    };
    const std::string identity_a = make_identity(3);
    require(identity_a == make_identity(3), "identical cache identity inputs were unstable");
    require(identity_a != make_identity(4), "speculative type did not change cache identity");
    write_bytes(identity_file, 4, 'n');
    require(identity_a != make_identity(3), "model file metadata did not change cache identity");

    server_disk_cache_identity_builder float_positive_zero;
    server_disk_cache_identity_builder float_negative_zero;
    float_positive_zero.add_float("value", 0.0f);
    float_negative_zero.add_float("value", -0.0f);
    require(float_positive_zero.str() != float_negative_zero.str(),
            "float identity did not preserve exact configuration bits");

    const std::string rotation_file = "kv_000000000000000b.bin";
    std::string stable_namespace_directory;
    {
        server_disk_cache cache(root.string(), 4096, "config-a", "stable-target-model");
        stable_namespace_directory = cache.directory();
        write_bytes(cache.state_path(rotation_file), 13);
        server_disk_cache::entry cur;
        cur.file = rotation_file;
        cur.n_tokens = server_disk_cache::BLOCK;
        cur.bytes = 13;
        cur.last_used = 1;
        cur.chain = {1};
        cache.upsert(std::move(cur));
        require(cache.save_index(), "stable namespace fixture save failed");
    }
    {
        server_disk_cache cache(root.string(), 4096, "config-b", "stable-target-model");
        require(cache.directory() == stable_namespace_directory,
                "configuration change created another target-model directory");
        require(cache.identity_hash() != server_disk_cache(root.string(), 4096, "config-a", "stable-target-model").identity_hash(),
                "full compatibility identity did not change");
        cache.load_index();
        require(cache.entries.empty(), "incompatible configuration state was loaded");
        require(!fs::exists(cache.state_path(rotation_file)),
                "incompatible configuration state was not reconciled in place");
    }
    {
        server_disk_cache cache(root.string(), 4096, "config-b", "another-target-model");
        require(cache.directory() != stable_namespace_directory,
                "different target models shared a cache directory");
    }

    {
        server_disk_cache_save_policy policy;
        require(policy.should_attempt(1, 10, 1000), "new content was not eligible for save");
        policy.mark_failure(1, 10, true, 1000);
        require(!policy.should_attempt(1, 10, 5999), "retry ran before base backoff elapsed");
        require(policy.should_attempt(1, 10, 6000), "retry did not run after base backoff");
        policy.mark_failure(1, 10, true, 6000);
        require(!policy.should_attempt(1, 10, 15999), "second retry ran before exponential backoff elapsed");
        require(policy.should_attempt(1, 10, 16000), "second retry did not run after exponential backoff");
        policy.mark_success(1, 10);
        require(!policy.should_attempt(1, 10, 1000000), "successful unchanged content was retried");
        require(policy.should_attempt(1, 11, 1000000), "changed content did not reset save policy");
        policy.mark_failure(1, 11, false, 1000000);
        require(!policy.should_attempt(1, 11, std::numeric_limits<int64_t>::max()),
                "permanent failure retried unchanged content");
        require(policy.should_attempt(1, 12, 1000001), "new content did not clear permanent suppression");
    }

    llama_tokens tokens(2 * server_disk_cache::BLOCK);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = (llama_token) i;
    }
    const auto chain = server_disk_cache::chain_hashes(tokens);
    require(chain.size() == 2, "unexpected chain length");
    tokens.back()++;
    const auto changed = server_disk_cache::chain_hashes(tokens);
    require(changed[0] == chain[0], "stable prefix hash changed");
    require(changed[1] != chain[1], "changed suffix hash was not detected");

    llama_tokens partial(server_disk_cache::BLOCK + 10, 7);
    llama_tokens partial_changed = partial;
    partial_changed.back() = 8;
    require(server_disk_cache::chain_hashes(partial) == server_disk_cache::chain_hashes(partial_changed),
            "partial tail unexpectedly changed block-prefix hashes");
    require(server_disk_cache::content_hash(partial) != server_disk_cache::content_hash(partial_changed),
            "partial tail collision was not prevented");
    require(server_disk_cache::cache_key_hash(partial, 0) == server_disk_cache::content_hash(partial),
            "base-model cache filename compatibility changed");
    require(server_disk_cache::cache_key_hash(partial, 1) != server_disk_cache::cache_key_hash(partial, 2),
            "adapter variants collided in cache filename hashing");

    {
        server_disk_cache cache(root.string(), 4096, "model-variants");
        server_disk_cache::entry first;
        first.file = "kv_0000000000000009.bin";
        first.n_tokens = 2 * server_disk_cache::BLOCK;
        first.chain = chain;
        first.variant = 101;
        server_disk_cache::entry second = first;
        second.file = "kv_000000000000000a.bin";
        second.variant = 202;
        cache.upsert(std::move(first));
        cache.upsert(std::move(second));

        size_t matched = 0;
        auto * found = cache.find_best(chain, 202, matched);
        require(found && found->variant == 202, "prefix lookup crossed adapter variants");
        require(matched == 2 * server_disk_cache::BLOCK, "variant prefix length changed");
        found = cache.find_best(chain, 303, matched);
        require(found == nullptr && matched == 0, "unknown adapter variant reused cached KV");
    }

    {
        server_disk_cache cache(root.string(), 4096, "model-restore-cost");
        server_disk_cache::entry expensive;
        expensive.file = "kv_000000000000000c.bin";
        expensive.n_tokens = 2 * server_disk_cache::BLOCK;
        expensive.bytes = 2000;
        expensive.last_used = 10;
        expensive.chain = {chain[0], changed[1]}; // only first block matches task
        server_disk_cache::entry cheap;
        cheap.file = "kv_000000000000000d.bin";
        cheap.n_tokens = server_disk_cache::BLOCK;
        cheap.bytes = 500;
        cheap.last_used = 1;
        cheap.chain = {chain[0]};
        cache.upsert(std::move(expensive)); // expensive entry deliberately first
        cache.upsert(std::move(cheap));

        size_t matched = 0;
        auto * found = cache.find_best(chain, 0, matched);
        require(found && found->file == "kv_000000000000000d.bin",
                "prefix tie did not choose the lowest-rollback state");
        require(matched == server_disk_cache::BLOCK, "cost-ranked prefix length changed");
        std::reverse(cache.entries.begin(), cache.entries.end());
        found = cache.find_best(chain, 0, matched);
        require(found && found->file == "kv_000000000000000d.bin",
                "prefix tie result depended on index order");
    }

    const std::string file_a = "kv_0000000000000001.bin";
    {
        server_disk_cache cache(root.string(), 4096, "model-a");
        require(cache.is_usable(), "cache directory unavailable");
        require(cache.directory().find("model_") != std::string::npos, "model namespace missing");
        require(cache.state_path("../outside").empty(), "unsafe state path accepted");

        write_bytes(cache.state_path(file_a), 700);
        server_disk_cache::entry cur;
        cur.file = file_a;
        cur.n_tokens = server_disk_cache::BLOCK;
        cur.bytes = 9999; // load_index must replace this untrusted value
        cur.last_used = 1;
        cur.chain = {chain[0]};
        cache.upsert(std::move(cur));
        require(cache.save_index(), "index save failed");
        require(cache.stats.index_writes == 1, "index write counter incorrect");

        const json index = json::parse(read_all(cache.directory() + "index.json"));
        require(index.at("schema") == "rupayan_llama_disk_cache.v2", "index schema incorrect");
        require(index.at("entries").size() == 1, "index entry count incorrect");
        require(!fs::exists(cache.directory() + "index.json.tmp"), "index temporary was not published");

        const std::string final_path = cache.state_path("kv_0000000000000002.bin");
        const std::string temporary = cache.temp_path("kv_0000000000000002.bin");
        write_bytes(final_path, 3, 'a');
        write_bytes(temporary, 4, 'b');
        require(cache.publish_temp(temporary, final_path), "atomic replacement failed");
        require(read_all(final_path) == "bbbb", "atomic replacement content incorrect");
        require(!fs::exists(temporary), "published temporary still exists");
    }

    {
        server_disk_cache cache(root.string(), 4096, "model-a");
        cache.load_index();
        require(cache.entries.size() == 1, "saved entry did not reload");
        require(cache.entries[0].bytes == 700, "stored byte count was trusted");

        const uint64_t writes_before_hits = cache.stats.index_writes;
        cache.mark_hit(cache.entries[0]);
        const uint64_t writes_after_first_hit = cache.stats.index_writes;
        require(writes_after_first_hit == writes_before_hits + 1, "first hit was not persisted");
        for (int i = 0; i < 1000; ++i) {
            cache.mark_hit(cache.entries[0]);
        }
        require(cache.stats.index_writes == writes_after_first_hit, "hit writes were not throttled");
        require(cache.stats.hits == 1001, "hit counter incorrect");
    }

    const std::string draft_file = "kv_0000000000000004.bin";
    {
        server_disk_cache cache(root.string(), 4096, "model-draft");
        write_bytes(cache.state_path(draft_file), 600, 't');
        write_bytes(cache.draft_path(draft_file), 300, 'd');
        write_bytes(cache.state_path(draft_file) + ".ckpt", 100, 'c');
        server_disk_cache::entry cur;
        cur.file = draft_file;
        cur.n_tokens = server_disk_cache::BLOCK;
        cur.bytes = 1; // reload must account for all three files itself
        cur.last_used = 1;
        cur.chain = {1};
        cur.has_draft = true;
        cur.has_checkpoint = true;
        cur.variant = 42;
        cache.upsert(std::move(cur));
        require(cache.save_index(), "paired draft index save failed");
    }

    {
        server_disk_cache cache(root.string(), 4096, "model-draft");
        cache.load_index();
        require(cache.entries.size() == 1, "paired draft entry did not reload");
        require(cache.entries[0].has_draft, "paired draft marker was lost");
        require(cache.entries[0].has_checkpoint, "required checkpoint marker was lost");
        require(cache.entries[0].variant == 42, "adapter variant marker was lost");
        require(cache.entries[0].bytes == 1000, "paired target/draft/checkpoint bytes were not recomputed");
        require(cache.draft_entries() == 1, "paired draft entry metric incorrect");
        require(cache.checkpoint_entries() == 1, "required checkpoint entry metric incorrect");
        require(cache.variant_entries() == 1, "adapter variant entry metric incorrect");
    }

    fs::remove(server_disk_cache(root.string(), 4096, "model-draft").draft_path(draft_file));
    {
        server_disk_cache cache(root.string(), 4096, "model-draft");
        cache.load_index();
        require(cache.entries.empty(), "entry with a missing paired draft was loaded");
        require(cache.stats.rejected_entries == 1, "missing paired draft rejection was not counted");
    }

    const std::string live_file = "kv_0000000000000005.bin";
    const std::string orphan_file = "kv_0000000000000006.bin";
    {
        server_disk_cache cache(root.string(), 4096, "model-reconcile");
        write_bytes(cache.state_path(live_file), 100, 'l');
        server_disk_cache::entry cur;
        cur.file = live_file;
        cur.n_tokens = server_disk_cache::BLOCK;
        cur.bytes = 100;
        cur.last_used = 1;
        cur.chain = {1};
        cache.upsert(std::move(cur));
        require(cache.save_index(), "reconciliation fixture index save failed");
    }
    {
        server_disk_cache cache(root.string(), 4096, "model-reconcile");
        write_bytes(cache.state_path(orphan_file), 50);
        write_bytes(cache.draft_path(orphan_file), 20);
        write_bytes(cache.state_path(orphan_file) + ".ckpt", 10);
        write_bytes(cache.temp_path(orphan_file), 5);
        write_bytes(cache.draft_path(orphan_file) + ".tmp", 6);
        write_bytes(cache.state_path(orphan_file) + ".ckpt.tmp", 7);
        write_bytes(cache.state_path(orphan_file) + ".ckpt.tmp.tmp", 4);
        write_bytes(cache.draft_path(live_file), 8); // not owned by target-only live entry
        write_bytes(cache.directory() + "index.json.tmp", 3);
        write_bytes(cache.directory() + "unrelated.keep", 9);

        cache.load_index();
        require(cache.entries.size() == 1, "live entry was lost during reconciliation");
        require(fs::exists(cache.state_path(live_file)), "live state was removed during reconciliation");
        require(!fs::exists(cache.draft_path(live_file)), "unindexed draft beside live target was retained");
        require(!fs::exists(cache.state_path(orphan_file)), "orphan target state was retained");
        require(!fs::exists(cache.draft_path(orphan_file)), "orphan draft state was retained");
        require(!fs::exists(cache.state_path(orphan_file) + ".ckpt"), "orphan checkpoint was retained");
        require(!fs::exists(cache.temp_path(orphan_file)), "target temporary was retained");
        require(!fs::exists(cache.draft_path(orphan_file) + ".tmp"), "draft temporary was retained");
        require(!fs::exists(cache.state_path(orphan_file) + ".ckpt.tmp"), "checkpoint temporary was retained");
        require(!fs::exists(cache.state_path(orphan_file) + ".ckpt.tmp.tmp"),
                "nested checkpoint temporary was retained");
        require(!fs::exists(cache.directory() + "index.json.tmp"), "index temporary was retained");
        require(fs::exists(cache.directory() + "unrelated.keep"), "unrelated file was removed");
        require(cache.stats.orphan_files_removed == 9, "reconciled file counter incorrect");
        require(cache.stats.orphan_bytes_removed == 113, "reclaimed byte counter incorrect");
    }

    {
        server_disk_cache cache(root.string(), 4096, "model-no-index");
        const std::string no_index_file = "kv_0000000000000007.bin";
        write_bytes(cache.state_path(no_index_file), 11);
        cache.load_index();
        require(!fs::exists(cache.state_path(no_index_file)), "orphan state survived without an index");
        require(cache.stats.orphan_files_removed == 1, "no-index cleanup was not counted");
        require(cache.stats.orphan_bytes_removed == 11, "no-index reclaimed bytes incorrect");
    }

    {
        const std::string missing_checkpoint_file = "kv_0000000000000008.bin";
        {
            server_disk_cache cache(root.string(), 4096, "model-missing-checkpoint");
            write_bytes(cache.state_path(missing_checkpoint_file), 12);
            server_disk_cache::entry cur;
            cur.file = missing_checkpoint_file;
            cur.n_tokens = server_disk_cache::BLOCK;
            cur.bytes = 12;
            cur.last_used = 1;
            cur.chain = {1};
            cur.has_checkpoint = true;
            cache.upsert(std::move(cur));
            require(cache.save_index(), "missing-checkpoint fixture index save failed");
        }
        server_disk_cache cache(root.string(), 4096, "model-missing-checkpoint");
        cache.load_index();
        require(cache.entries.empty(), "entry missing its required checkpoint was loaded");
        require(cache.stats.rejected_entries == 1, "missing required checkpoint rejection was not counted");
        require(!fs::exists(cache.state_path(missing_checkpoint_file)),
                "state rejected for missing checkpoint was not reconciled");
    }

    {
        server_disk_cache cache(root.string(), 4096, "model-a");
        const json unsafe = json::array({{
            {"file", "../victim.bin"},
            {"n_tokens", server_disk_cache::BLOCK},
            {"bytes", 1},
            {"last_used", 1},
            {"chain", json::array({1})},
        }});
        std::ofstream out(cache.directory() + "index.json", std::ios::trunc);
        out << unsafe.dump();
        out.close();
        cache.load_index();
        require(cache.entries.empty(), "unsafe index entry was loaded");
        require(cache.stats.rejected_entries == 1, "rejected entry counter incorrect");
        require(cache.stats.index_writes == 1, "sanitized index was not atomically rewritten");
    }

    {
        server_disk_cache cache(root.string(), 1500, "model-b");
        const std::string old_file = "kv_0000000000000003.bin";
        write_bytes(cache.state_path(old_file), 800);
        server_disk_cache::entry old;
        old.file = old_file;
        old.n_tokens = server_disk_cache::BLOCK;
        old.bytes = 800;
        old.last_used = 1;
        old.chain = {1};
        old.has_draft = true;
        write_bytes(cache.draft_path(old_file), 200);
        write_bytes(cache.state_path(old_file) + ".ckpt", 100);
        old.bytes += 300;
        cache.upsert(std::move(old));

        require(cache.evict_to_fit(500), "bounded paired eviction failed");
        require(cache.entries.empty(), "evicted metadata remains");
        require(cache.stats.evictions == 1, "eviction counter incorrect");
        require(!fs::exists(cache.state_path(old_file)), "evicted state file remains");
        require(!fs::exists(cache.draft_path(old_file)), "evicted draft state file remains");
        require(!fs::exists(cache.state_path(old_file) + ".ckpt"), "evicted checkpoint file remains");
        require(!cache.evict_to_fit(1501), "oversized entry was accepted");
    }

    {
        server_task_result_metrics metrics;
        server_metrics & snapshot = metrics.metrics;
        snapshot.disk_cache_enabled          = true;
        snapshot.disk_cache_entries          = 3;
        snapshot.disk_cache_draft_entries    = 2;
        snapshot.disk_cache_checkpoint_entries = 1;
        snapshot.disk_cache_variant_entries    = 1;
        snapshot.disk_cache_bytes            = 4096;
        snapshot.disk_cache_limit_bytes      = 8192;
        snapshot.disk_cache_hits_total       = 11;
        snapshot.disk_cache_misses_total     = 12;
        snapshot.disk_cache_restore_failures = 13;
        snapshot.disk_cache_saves_total      = 14;
        snapshot.disk_cache_evictions_total  = 15;
        snapshot.disk_cache_rejected_entries = 16;
        snapshot.disk_cache_index_writes     = 17;
        snapshot.disk_cache_orphan_files_removed = 18;
        snapshot.disk_cache_orphan_bytes_removed = 19;
        snapshot.disk_cache_save_failures_total = 20;
        snapshot.disk_cache_save_retries_scheduled = 21;
        snapshot.disk_cache_save_permanent_skips = 22;
        snapshot.disk_cache_restored_bytes_total = 23;
        snapshot.disk_cache_restored_tokens_total = 24;
        snapshot.disk_cache_matched_tokens_total = 25;
        snapshot.disk_cache_rollback_tokens_total = 26;
        // upstream moved prompt timing into server_metrics::bucket:
        //   n_prompt_tokens_processed -> metrics.prompt.count
        //   t_prompt_processing       -> metrics.prompt.time (microseconds)
        // zero elapsed time must still render a zero rate, never infinity
        snapshot.prompt.count = 1;
        snapshot.prompt.steps = 1;
        snapshot.prompt.time  = 0;
        require(snapshot.prompt.n_per_second() == 0.0,
                "zero elapsed prompt time must render a zero rate, not infinity");

        // to_json() is a stub upstream ("not used, /metrics renders prometheus
        // text via to_metrics()") and returns {} -- asserting against it threw
        // and crashed the test. to_metrics() is the renderer that ships.
        const json stub = metrics.to_json();
        require(stub.empty(), "to_json is expected to be an empty stub; if it "
                              "grew a body, re-point these assertions at it");

        const std::string text = metrics.to_metrics();
        require(metric_equals(text, "disk_cache_enabled", 1), "disk-cache enabled gauge missing");
        require(metric_equals(text, "disk_cache_entries", 3), "disk-cache entries gauge missing");
        require(metric_equals(text, "disk_cache_hits_total", 11), "disk-cache counter incorrect");
        require(metric_equals(text, "disk_cache_misses_total", 12), "disk-cache miss counter missing");
        require(metric_equals(text, "disk_cache_draft_entries", 2), "paired draft metric missing");
        require(metric_equals(text, "disk_cache_checkpoint_entries", 1),
                "required-checkpoint metric missing");
        require(metric_equals(text, "disk_cache_variant_entries", 1),
                "adapter-variant metric missing");
        require(metric_equals(text, "disk_cache_bytes", 4096), "disk-cache size gauge incorrect");
        require(metric_equals(text, "disk_cache_limit_bytes", 8192), "disk-cache limit incorrect");
        require(metric_equals(text, "disk_cache_restore_failures_total", 13),
                "restore-failure counter missing");
        require(metric_equals(text, "disk_cache_saves_total", 14), "save counter missing");
        require(metric_equals(text, "disk_cache_evictions_total", 15), "eviction counter missing");
        require(metric_equals(text, "disk_cache_rejected_entries_total", 16),
                "rejected-entry counter missing");
        require(metric_equals(text, "disk_cache_index_writes_total", 17),
                "index-write counter missing");
        require(metric_equals(text, "disk_cache_orphan_files_removed_total", 18),
                "reconciled-file counter missing");
        require(metric_equals(text, "disk_cache_orphan_bytes_removed_total", 19),
                "reclaimed-byte counter missing");
        require(metric_equals(text, "disk_cache_save_failures_total", 20),
                "save-failure counter missing");
        require(metric_equals(text, "disk_cache_save_retries_scheduled_total", 21),
                "retry counter missing");
        require(metric_equals(text, "disk_cache_save_permanent_skips_total", 22),
                "permanent-skip counter missing");
        require(metric_equals(text, "disk_cache_restored_bytes_total", 23),
                "restored-byte counter missing");
        require(metric_equals(text, "disk_cache_restored_tokens_total", 24),
                "restored-token counter missing");
        require(metric_equals(text, "disk_cache_matched_tokens_total", 25),
                "matched-token counter missing");
        require(metric_equals(text, "disk_cache_rollback_tokens_total", 26),
                "rollback-token counter missing");

    }

    std::error_code ec;
    fs::remove_all(root, ec);
    require(!ec, "temporary test directory cleanup failed");
    return 0;
}
