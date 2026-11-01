#pragma once

#include "common.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Collision-resistant, length-delimited input for the on-disk namespace hash.
// Every state-affecting setting is named so new fields can be appended without
// relying on fragile positional `|` concatenation.
struct server_disk_cache_identity_builder {
    server_disk_cache_identity_builder();

    void add(const std::string & key, const std::string & value);
    void add_i64(const std::string & key, int64_t value);
    void add_u64(const std::string & key, uint64_t value);
    void add_bool(const std::string & key, bool value);
    void add_float(const std::string & key, float value);
    void add_file(const std::string & key, const std::string & path);

    const std::string & str() const { return data; }

private:
    std::string data;
};

// Per-slot save state with deterministic, bounded retry timing. Keeping this
// independent of model/file I/O makes failure policy directly testable.
struct server_disk_cache_save_policy {
    static constexpr int64_t RETRY_BASE_MS = 5000;
    static constexpr int64_t RETRY_MAX_MS = 5 * 60 * 1000;

    bool should_attempt(int slot_id, uint64_t content_hash, int64_t now_ms);
    void mark_success(int slot_id, uint64_t content_hash);
    void mark_failure(int slot_id, uint64_t content_hash, bool retryable, int64_t now_ms);

private:
    struct slot_state {
        uint64_t content_hash = 0;
        uint32_t failures = 0;
        int64_t next_retry_ms = 0;
        bool complete = false;
        bool permanent = false;
    };
    std::map<int, slot_state> slots;
};

// Rupayan's content-addressed level-2 prompt cache.  This class owns only the
// metadata and filesystem transaction boundary; llama state serialization
// remains in server_context_impl.
struct server_disk_cache {
    static constexpr size_t BLOCK = 1024;

    struct entry {
        std::string file;                 // validated basename inside dir
        int64_t n_tokens = 0;
        uint64_t bytes = 0;               // target + optional draft/checkpoint files
        int64_t last_used = 0;            // unix seconds
        std::vector<uint64_t> chain;      // cumulative hash at each BLOCK boundary
        bool has_draft = false;            // paired external draft-model state
        bool has_checkpoint = false;       // required context-checkpoint sidecar
        uint64_t variant = 0;               // effective adapter/config variant; 0 = base model
    };

    struct counters {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t restore_failures = 0;
        uint64_t saves = 0;
        uint64_t evictions = 0;
        uint64_t rejected_entries = 0;
        uint64_t index_writes = 0;
        uint64_t orphan_files_removed = 0;
        uint64_t orphan_bytes_removed = 0;
        uint64_t save_failures = 0;
        uint64_t save_retries_scheduled = 0;
        uint64_t save_permanent_skips = 0;
        uint64_t restored_bytes = 0;
        uint64_t restored_tokens = 0;
        uint64_t matched_tokens = 0;
        uint64_t rollback_tokens = 0;
    };

    server_disk_cache(
        const std::string & root,
        uint64_t limit_bytes,
        const std::string & identity,
        const std::string & namespace_key = {});
    ~server_disk_cache();

    server_disk_cache(const server_disk_cache &) = delete;
    server_disk_cache & operator=(const server_disk_cache &) = delete;

    static std::vector<uint64_t> chain_hashes(const llama_tokens & tokens);
    static uint64_t content_hash(const llama_tokens & tokens);
    static uint64_t cache_key_hash(const llama_tokens & tokens, uint64_t variant);
    static uint64_t identity_hash64(const std::string & text);
    static bool valid_entry_filename(const std::string & name);

    bool is_usable() const { return usable; }
    const std::string & directory() const { return dir; }
    const std::string & identity_hash() const { return identity; }

    std::string state_path(const std::string & name) const;
    std::string draft_path(const std::string & name) const;
    std::string temp_path(const std::string & name) const;
    bool publish_temp(const std::string & temporary, const std::string & final_path) const;
    void remove_file(const std::string & path) const;

    void load_index();
    bool save_index(bool force = true);

    entry * find_best(const std::vector<uint64_t> & chain_task, uint64_t variant, size_t & matched_tokens);
    void mark_hit(entry & cur, size_t matched_tokens = 0);
    void mark_miss() { stats.misses++; }
    void mark_restore_failure() { stats.restore_failures++; }
    void mark_saved() { stats.saves++; }
    void mark_save_failure(bool retryable) {
        stats.save_failures++;
        retryable ? stats.save_retries_scheduled++ : stats.save_permanent_skips++;
    }

    bool erase(entry * cur);
    bool evict_to_fit(uint64_t incoming, const std::string & replacing = {});
    void upsert(entry cur);
    uint64_t total_bytes() const;
    uint64_t draft_entries() const;
    uint64_t checkpoint_entries() const;
    uint64_t variant_entries() const;

    uint64_t limit_bytes = 0;
    std::vector<entry> entries;
    counters stats;

private:
    static constexpr uint64_t MAX_INDEX_BYTES = 16ull * 1024ull * 1024ull;

    std::string dir;
    std::string identity;
    bool usable = false;
    bool dirty = false;
    int64_t last_index_save_ms = 0;

    std::string index_path() const;
    void remove_entry_files(const entry & cur) const;
    void reconcile_files();
};
