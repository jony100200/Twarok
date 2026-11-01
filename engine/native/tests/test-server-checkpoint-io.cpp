#include "server-checkpoint-io.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <string>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "test-server-checkpoint-io: " << message << '\n';
        std::exit(1);
    }
}

template <typename T>
static void write_raw(std::ofstream & out, const T & value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
    require(out.good(), "raw test write failed");
}

static common_prompt_checkpoint make_checkpoint(int64_t n_tokens, uint8_t seed) {
    common_prompt_checkpoint checkpoint;
    checkpoint.n_tokens = n_tokens;
    checkpoint.pos_min = (llama_pos) (n_tokens - 10);
    checkpoint.pos_max = (llama_pos) n_tokens;
    checkpoint.data_tgt = {seed, (uint8_t) (seed + 1), (uint8_t) (seed + 2)};
    checkpoint.data_dft = {(uint8_t) (seed + 3)};
    checkpoint.data_spec = {(uint8_t) (seed + 4), (uint8_t) (seed + 5)};
    return checkpoint;
}

int main() {
    namespace fs = std::filesystem;
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() / ("rupayan-checkpoint-io-test-" + std::to_string(unique));
    fs::create_directories(root);

    const std::string v2_path = (root / "valid-v2.ckpt").string();
    std::list<common_prompt_checkpoint> expected = {
        make_checkpoint(1024, 1),
        make_checkpoint(2048, 20),
    };
    const auto estimate = server_checkpoints_estimate_size(expected);
    require(estimate.ok, "v2 checkpoint size estimate failed");
    require(estimate.count == 2, "v2 checkpoint estimate count incorrect");
    const auto save = server_checkpoints_save_file(v2_path, expected);
    require(save.ok, "v2 checkpoint save failed");
    require(save.count == 2, "v2 checkpoint save count incorrect");
    require(save.bytes == fs::file_size(v2_path), "v2 checkpoint byte count incorrect");
    require(estimate.bytes == save.bytes, "v2 checkpoint estimate differs from published size");
    require(!fs::exists(v2_path + ".tmp"), "atomic save temporary remains");

    std::list<common_prompt_checkpoint> loaded;
    const auto load = server_checkpoints_load_file(v2_path, loaded);
    require(load.ok, "v2 checkpoint load failed");
    require(loaded.size() == expected.size(), "v2 checkpoint count changed");
    auto expected_it = expected.begin();
    auto loaded_it = loaded.begin();
    for (; expected_it != expected.end(); ++expected_it, ++loaded_it) {
        require(loaded_it->n_tokens == expected_it->n_tokens, "v2 token count changed");
        require(loaded_it->pos_min == expected_it->pos_min, "v2 minimum position changed");
        require(loaded_it->pos_max == expected_it->pos_max, "v2 maximum position changed");
        require(loaded_it->data_tgt == expected_it->data_tgt, "v2 target state changed");
        require(loaded_it->data_dft == expected_it->data_dft, "v2 draft state changed");
        require(loaded_it->data_spec == expected_it->data_spec, "v2 speculative state changed");
    }

    // Checksum failures must be loud and transactional: preserve the caller's
    // prior list instead of returning a partially decoded replacement.
    {
        std::fstream corrupt(v2_path, std::ios::binary | std::ios::in | std::ios::out);
        require(corrupt.good(), "could not open v2 file for corruption test");
        corrupt.seekg(-1, std::ios::end);
        char byte = 0;
        corrupt.read(&byte, 1);
        byte ^= 0x5a;
        corrupt.seekp(-1, std::ios::end);
        corrupt.write(&byte, 1);
        corrupt.close();
    }
    std::list<common_prompt_checkpoint> sentinel = {make_checkpoint(77, 40)};
    const auto corrupt_load = server_checkpoints_load_file(v2_path, sentinel);
    require(!corrupt_load.ok, "corrupt v2 checksum was accepted");
    require(sentinel.size() == 1 && sentinel.front().n_tokens == 77,
            "failed v2 load modified caller state");

    // Original v1 sidecars remain readable.
    const std::string v1_path = (root / "valid-v1.ckpt").string();
    {
        std::ofstream out(v1_path, std::ios::binary | std::ios::trunc);
        const uint32_t magic = 0x524b5643;
        const uint32_t version = 1;
        const uint32_t count = 1;
        const auto checkpoint = make_checkpoint(4096, 60);
        const uint64_t sizes[3] = {
            checkpoint.data_tgt.size(),
            checkpoint.data_dft.size(),
            checkpoint.data_spec.size(),
        };
        write_raw(out, magic);
        write_raw(out, version);
        write_raw(out, count);
        write_raw(out, checkpoint.n_tokens);
        write_raw(out, checkpoint.pos_min);
        write_raw(out, checkpoint.pos_max);
        out.write(reinterpret_cast<const char *>(sizes), sizeof(sizes));
        out.write(reinterpret_cast<const char *>(checkpoint.data_tgt.data()), (std::streamsize) sizes[0]);
        out.write(reinterpret_cast<const char *>(checkpoint.data_dft.data()), (std::streamsize) sizes[1]);
        out.write(reinterpret_cast<const char *>(checkpoint.data_spec.data()), (std::streamsize) sizes[2]);
        require(out.good(), "v1 test file write failed");
    }
    loaded.clear();
    const auto v1_load = server_checkpoints_load_file(v1_path, loaded);
    require(v1_load.ok, "valid v1 checkpoint was rejected");
    require(loaded.size() == 1 && loaded.front().n_tokens == 4096, "v1 checkpoint content changed");

    // A malicious size field used to resize before checking the remaining file.
    const std::string malicious_path = (root / "malicious-v1.ckpt").string();
    {
        std::ofstream out(malicious_path, std::ios::binary | std::ios::trunc);
        const uint32_t magic = 0x524b5643;
        const uint32_t version = 1;
        const uint32_t count = 1;
        const int64_t n_tokens = 1024;
        const llama_pos pos_min = 1;
        const llama_pos pos_max = 2;
        const uint64_t sizes[3] = {std::numeric_limits<uint64_t>::max(), 0, 0};
        write_raw(out, magic);
        write_raw(out, version);
        write_raw(out, count);
        write_raw(out, n_tokens);
        write_raw(out, pos_min);
        write_raw(out, pos_max);
        out.write(reinterpret_cast<const char *>(sizes), sizeof(sizes));
    }
    sentinel = {make_checkpoint(88, 80)};
    const auto malicious_load = server_checkpoints_load_file(malicious_path, sentinel);
    require(!malicious_load.ok, "malicious checkpoint size was accepted");
    require(sentinel.size() == 1 && sentinel.front().n_tokens == 88,
            "malicious load modified caller state");

    std::error_code ec;
    fs::remove_all(root, ec);
    require(!ec, "temporary test directory cleanup failed");
    return 0;
}
