#include "server-checkpoint-io.h"

#include <memory>
#include <vector>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

constexpr uint32_t CHECKPOINT_MAGIC = 0x524b5643; // "RKVC"
constexpr uint32_t CHECKPOINT_VERSION_V1 = 1;
constexpr uint32_t CHECKPOINT_VERSION_V2 = 2;
constexpr uint32_t CHECKPOINT_MAX_COUNT = 64;
constexpr uint64_t CHECKSUM_SEED = 0x9e3779b185ebca87ull;
constexpr uint64_t CHECKSUM_PRIME = 0xc2b2ae3d27d4eb4full;
constexpr size_t IO_CHUNK = 16 * 1024 * 1024;

server_checkpoint_io_result failure(const std::string & error) {
    return {false, error, 0, 0};
}

void hash_bytes(uint64_t & hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    hash ^= (uint64_t) size + CHECKSUM_SEED;
    hash = (hash << 27) | (hash >> (64 - 27));
    hash *= CHECKSUM_PRIME;

    while (size >= sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, bytes, sizeof(word));
        hash ^= word;
        hash = (hash << 31) | (hash >> (64 - 31));
        hash *= CHECKSUM_PRIME;
        bytes += sizeof(word);
        size -= sizeof(word);
    }
    if (size > 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes, size);
        hash ^= tail;
        hash = (hash << 23) | (hash >> (64 - 23));
        hash *= CHECKSUM_PRIME;
    }
}

bool write_bytes(std::ofstream & out, const void * data, uint64_t size, uint64_t * hash = nullptr) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint64_t offset = 0;
    while (offset < size) {
        const size_t chunk = (size_t) std::min<uint64_t>(size - offset, IO_CHUNK);
        out.write(reinterpret_cast<const char *>(bytes + offset), (std::streamsize) chunk);
        if (!out.good()) {
            return false;
        }
        if (hash) {
            hash_bytes(*hash, bytes + offset, chunk);
        }
        offset += chunk;
    }
    return true;
}

bool read_bytes(
        std::ifstream & in,
        void * data,
        uint64_t size,
        uint64_t & remaining,
        uint64_t * hash = nullptr) {
    if (size > remaining) {
        return false;
    }
    auto * bytes = static_cast<uint8_t *>(data);
    uint64_t offset = 0;
    while (offset < size) {
        const size_t chunk = (size_t) std::min<uint64_t>(size - offset, IO_CHUNK);
        in.read(reinterpret_cast<char *>(bytes + offset), (std::streamsize) chunk);
        if (!in.good()) {
            return false;
        }
        if (hash) {
            hash_bytes(*hash, bytes + offset, chunk);
        }
        offset += chunk;
        remaining -= chunk;
    }
    return true;
}

bool atomic_replace(const std::string & temporary, const std::string & final_path) {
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

bool add_size(uint64_t & total, uint64_t value) {
    if (value > std::numeric_limits<uint64_t>::max() - total) {
        return false;
    }
    total += value;
    return true;
}

// the two list shapes (by value, and upstream's shared_ptr entries) are written through one pointer view
typedef std::vector<const common_prompt_checkpoint *> checkpoint_view;

template <typename T>
const common_prompt_checkpoint * checkpoint_ptr(const T & entry) { return &entry; }
const common_prompt_checkpoint * checkpoint_ptr(const std::shared_ptr<const common_prompt_checkpoint> & entry) { return entry.get(); }

template <typename List>
bool make_view(const List & checkpoints, checkpoint_view & view) {
    view.reserve(checkpoints.size());
    for (const auto & entry : checkpoints) {
        const common_prompt_checkpoint * ptr = checkpoint_ptr(entry);
        if (ptr == nullptr) {
            return false;
        }
        view.push_back(ptr);
    }
    return true;
}

server_checkpoint_io_result estimate_size_view(const checkpoint_view & checkpoints) {
    if (checkpoints.size() > CHECKPOINT_MAX_COUNT) {
        return failure("checkpoint count exceeds safety limit");
    }
    uint64_t bytes = 3 * sizeof(uint32_t) + sizeof(uint64_t); // header + v2 checksum
    for (const common_prompt_checkpoint * cur_ptr : checkpoints) {
        const common_prompt_checkpoint & cur = *cur_ptr;
        if (cur.n_tokens < 0 || cur.pos_min < 0 || cur.pos_max < cur.pos_min || cur.data_tgt.empty()) {
            return failure("checkpoint metadata is invalid");
        }
        if (!add_size(bytes, sizeof(cur.n_tokens)) ||
            !add_size(bytes, sizeof(cur.pos_min)) ||
            !add_size(bytes, sizeof(cur.pos_max)) ||
            !add_size(bytes, 3 * sizeof(uint64_t)) ||
            !add_size(bytes, cur.data_tgt.size()) ||
            !add_size(bytes, cur.data_dft.size()) ||
            !add_size(bytes, cur.data_spec.size())) {
            return failure("checkpoint size overflows 64-bit accounting");
        }
    }
    return {true, {}, bytes, (uint32_t) checkpoints.size()};
}

server_checkpoint_io_result save_file_view(
        const std::string & filepath,
        const checkpoint_view & checkpoints) {
    if (filepath.empty()) {
        return failure("checkpoint path is empty");
    }
    const auto estimate = estimate_size_view(checkpoints);
    if (!estimate) {
        return estimate;
    }

    const std::string temporary = filepath + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
        return failure("could not open temporary checkpoint sidecar");
    }
    const auto fail_save = [&](const std::string & error) {
        out.close();
        std::error_code remove_ec;
        std::filesystem::remove(temporary, remove_ec);
        return failure(error);
    };

    const uint32_t version = CHECKPOINT_VERSION_V2;
    const uint32_t count = (uint32_t) checkpoints.size();
    if (!write_bytes(out, &CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC)) ||
        !write_bytes(out, &version, sizeof(version)) ||
        !write_bytes(out, &count, sizeof(count))) {
        return fail_save("could not write checkpoint header");
    }

    uint64_t checksum = CHECKSUM_SEED;
    hash_bytes(checksum, &count, sizeof(count));
    for (const common_prompt_checkpoint * cur_ptr : checkpoints) {
        const common_prompt_checkpoint & cur = *cur_ptr;
        const uint64_t sizes[3] = {
            (uint64_t) cur.data_tgt.size(),
            (uint64_t) cur.data_dft.size(),
            (uint64_t) cur.data_spec.size(),
        };
        if (!write_bytes(out, &cur.n_tokens, sizeof(cur.n_tokens), &checksum) ||
            !write_bytes(out, &cur.pos_min, sizeof(cur.pos_min), &checksum) ||
            !write_bytes(out, &cur.pos_max, sizeof(cur.pos_max), &checksum) ||
            !write_bytes(out, sizes, sizeof(sizes), &checksum) ||
            !write_bytes(out, cur.data_tgt.data(), sizes[0], &checksum) ||
            !write_bytes(out, cur.data_dft.data(), sizes[1], &checksum) ||
            !write_bytes(out, cur.data_spec.data(), sizes[2], &checksum)) {
            return fail_save("could not write checkpoint payload");
        }
    }
    if (!write_bytes(out, &checksum, sizeof(checksum))) {
        return fail_save("could not write checkpoint checksum");
    }
    out.flush();
    if (!out.good()) {
        return fail_save("could not flush checkpoint sidecar");
    }
    out.close();

    if (!atomic_replace(temporary, filepath)) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        return failure("could not atomically publish checkpoint sidecar");
    }

    std::error_code ec;
    const uint64_t bytes = std::filesystem::file_size(filepath, ec);
    return {true, {}, ec ? 0 : bytes, count};
}

} // namespace

server_checkpoint_io_result server_checkpoints_estimate_size(
        const std::list<common_prompt_checkpoint> & checkpoints) {
    checkpoint_view view;
    make_view(checkpoints, view);
    return estimate_size_view(view);
}

server_checkpoint_io_result server_checkpoints_estimate_size(
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    checkpoint_view view;
    if (!make_view(checkpoints, view)) {
        return failure("checkpoint entry is null");
    }
    return estimate_size_view(view);
}

server_checkpoint_io_result server_checkpoints_save_file(
        const std::string & filepath,
        const std::list<common_prompt_checkpoint> & checkpoints) {
    checkpoint_view view;
    make_view(checkpoints, view);
    return save_file_view(filepath, view);
}

server_checkpoint_io_result server_checkpoints_save_file(
        const std::string & filepath,
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    checkpoint_view view;
    if (!make_view(checkpoints, view)) {
        return failure("checkpoint entry is null");
    }
    return save_file_view(filepath, view);
}

server_checkpoint_io_result server_checkpoints_load_file(
        const std::string & filepath,
        std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    std::list<common_prompt_checkpoint> loaded;
    const auto result = server_checkpoints_load_file(filepath, loaded);
    if (!result) {
        return result;
    }
    std::list<std::shared_ptr<const common_prompt_checkpoint>> shared;
    for (auto & cur : loaded) {
        shared.push_back(std::make_shared<common_prompt_checkpoint>(std::move(cur)));
    }
    checkpoints = std::move(shared);
    return result;
}

server_checkpoint_io_result server_checkpoints_load_file(
        const std::string & filepath,
        std::list<common_prompt_checkpoint> & checkpoints) {
    if (filepath.empty()) {
        return failure("checkpoint path is empty");
    }
    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(filepath, ec);
    if (ec || file_size < 3 * sizeof(uint32_t)) {
        return failure("checkpoint sidecar is missing or too small");
    }

    std::ifstream in(filepath, std::ios::binary);
    if (!in.good()) {
        return failure("could not open checkpoint sidecar");
    }

    uint64_t remaining = file_size;
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t count = 0;
    if (!read_bytes(in, &magic, sizeof(magic), remaining) ||
        !read_bytes(in, &version, sizeof(version), remaining) ||
        !read_bytes(in, &count, sizeof(count), remaining) ||
        magic != CHECKPOINT_MAGIC ||
        (version != CHECKPOINT_VERSION_V1 && version != CHECKPOINT_VERSION_V2) ||
        count > CHECKPOINT_MAX_COUNT) {
        return failure("checkpoint header is invalid");
    }

    const uint64_t checksum_bytes = version == CHECKPOINT_VERSION_V2 ? sizeof(uint64_t) : 0;
    if (remaining < checksum_bytes) {
        return failure("checkpoint checksum is truncated");
    }

    uint64_t checksum = CHECKSUM_SEED;
    if (version == CHECKPOINT_VERSION_V2) {
        hash_bytes(checksum, &count, sizeof(count));
    }

    std::list<common_prompt_checkpoint> loaded;
    try {
        for (uint32_t i = 0; i < count; ++i) {
            common_prompt_checkpoint cur;
            uint64_t sizes[3] = {0, 0, 0};
            uint64_t * checksum_ptr = version == CHECKPOINT_VERSION_V2 ? &checksum : nullptr;
            if (!read_bytes(in, &cur.n_tokens, sizeof(cur.n_tokens), remaining, checksum_ptr) ||
                !read_bytes(in, &cur.pos_min, sizeof(cur.pos_min), remaining, checksum_ptr) ||
                !read_bytes(in, &cur.pos_max, sizeof(cur.pos_max), remaining, checksum_ptr) ||
                !read_bytes(in, sizes, sizeof(sizes), remaining, checksum_ptr)) {
                return failure("checkpoint metadata is truncated");
            }
            if (remaining < checksum_bytes) {
                return failure("checkpoint checksum is truncated");
            }

            uint64_t payload_size = 0;
            if (cur.n_tokens < 0 || cur.pos_min < 0 || cur.pos_max < cur.pos_min || sizes[0] == 0 ||
                !add_size(payload_size, sizes[0]) ||
                !add_size(payload_size, sizes[1]) ||
                !add_size(payload_size, sizes[2]) ||
                payload_size > remaining - checksum_bytes ||
                sizes[0] > std::numeric_limits<size_t>::max() ||
                sizes[1] > std::numeric_limits<size_t>::max() ||
                sizes[2] > std::numeric_limits<size_t>::max()) {
                return failure("checkpoint payload sizes are invalid");
            }

            cur.data_tgt.resize((size_t) sizes[0]);
            cur.data_dft.resize((size_t) sizes[1]);
            cur.data_spec.resize((size_t) sizes[2]);
            if (!read_bytes(in, cur.data_tgt.data(), sizes[0], remaining, checksum_ptr) ||
                !read_bytes(in, cur.data_dft.data(), sizes[1], remaining, checksum_ptr) ||
                !read_bytes(in, cur.data_spec.data(), sizes[2], remaining, checksum_ptr)) {
                return failure("checkpoint payload is truncated");
            }
            loaded.push_back(std::move(cur));
        }
    } catch (const std::bad_alloc &) {
        return failure("checkpoint payload allocation failed");
    } catch (const std::length_error &) {
        return failure("checkpoint payload exceeds platform limits");
    }

    if (version == CHECKPOINT_VERSION_V2) {
        uint64_t stored_checksum = 0;
        if (!read_bytes(in, &stored_checksum, sizeof(stored_checksum), remaining) || stored_checksum != checksum) {
            return failure("checkpoint checksum mismatch");
        }
    }
    if (remaining != 0) {
        return failure("checkpoint sidecar has trailing data");
    }

    checkpoints = std::move(loaded);
    return {true, {}, file_size, count};
}
