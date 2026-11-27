#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t ram_size = 0, const char * heat_file = nullptr, int32_t prefetch_k = 0, int32_t cache_route_j = 0, int32_t cache_route_m = 0);
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const;

    // opt-in cache-aware routing: returns M (> n_expert_used) if active for layer il and n_tokens, else 0
    int32_t route_cand_count(int32_t il, int64_t n_tokens, int32_t n_expert_used, int32_t n_expert) const;
    ggml_tensor * get_route_probe(int32_t il) const;
    ggml_tensor * get_route_chosen(int32_t il) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: upload missing experts via Tier-2 RAM and Tier-3 parallel pread instead of mmap page faults
    bool upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t first, int64_t count, size_t tail_padding);

    // KS-CUDA host fetch (LLAMA_MOE_GPU_FETCH=1): decode graphs of up to a few tokens read a device slot map, misses in place
    bool fetch_graph(int64_t n_tokens) const;
    // the graph builder reports the selected experts of layer il when slot_map is a fetch map (the tensor is kept as an output)
    void fetch_note(int32_t il, const ggml_tensor * slot_map, ggml_tensor * selected);
    // around each ubatch: begin admits the previous ubatch's misses and uploads the maps, end reads the selections back
    void fetch_begin(int64_t n_tokens);
    void fetch_end(int64_t n_tokens);

    // KS-CUDA VRAM prefetch (LLAMA_MOE_VRAM_PREFETCH=1): predicted next-layer experts are copied into VRAM early
    bool prefetch_graph(int64_t n_tokens) const;
    void prefetch_note(int32_t il, ggml_tensor * pred);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // KS: cumulative hit/miss/upload counters, readable while serving
    void get_stats(struct llama_moe_cache_stats & out) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
