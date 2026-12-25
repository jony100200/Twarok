#pragma once

#include "llama-memory.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llama_cparams;

//
// llama_kv_tier: the K/V rows of block-sparse attention layers (qwen4exp QSA) on the device, in RAM and on an SSD
//
// The cells stay in llama_kv_cache, only the row data lives here. Per layer the device holds
//   - a ring with the newest frames (FRAME cells each), the same slots in every layer
//   - a cache of older pages (PAGE cells each) that the indexer picked, least recently used out first
//   - one pooled indexer key per block, and the raw indexer keys of the ring
// RAM holds a write-behind buffer of the newest frames. Everything older is in one temporary file.
//
// LLAMA_KV_TIER=<folder> turns it on, for contexts whose rows do not fit LLAMA_KV_TIER_MIB per layer (default 96).
// LLAMA_KV_TIER_RAM_MIB is the size of the write-behind buffer (default 192).

class llama_kv_tier {
public:
    using layer_filter_cb = llama_memory_i::layer_filter_cb;

    static constexpr uint32_t PAGE    = 4;
    static constexpr uint32_t FRAME   = 16;
    static constexpr uint32_t N_GROUP = 8; // tokens per row list of a prompt, see llm_graph_input_kpool::sel_group
    static constexpr uint32_t NONE    = UINT32_MAX;

    // nullptr if the tier is off, not needed or not supported for this context
    static std::unique_ptr<llama_kv_tier> make(
            const llama_model & model, const llama_memory_params & params, const llama_cparams & cparams, const layer_filter_cb & filter);

    ~llama_kv_tier();

    //
    // before the graph of a ubatch, the device must be idle
    //

    void begin(const std::vector<uint32_t> & cells, uint32_t n_kv); // the cells the ubatch writes
    void commit();                                   // the ubatch is done, its pooled keys are valid

    // the pooled key of a block, kept while none of its cells is written again
    bool     block_valid(const uint32_t * cells) const;
    void     block_new  (const uint32_t * cells); // allocates the key and brings the cells to the ring
    uint32_t block_slot (uint32_t cell) const;    // of the block that holds the cell
    uint32_t block_slot_pad(uint32_t i) const;    // distinct rows for padded entries

    uint32_t ring_row(uint32_t cell) const;

    // all cells below n_kv are in the ring: the device then lists the rows by itself, the graph never waits for the host
    bool     resident() const { return is_resident; }
    uint32_t n_nodes()  const; // of a graph with the smallest rounds
    uint32_t n_rows()   const { return (n_ring*FRAME + n_cache*PAGE); }

    void clear();
    void set_n_kv(uint32_t n_kv) { this->n_kv = n_kv; }

    //
    // graph
    //

    uint32_t n_new_max() const { return n_pad; }
    uint32_t round_size() const { return n_round; } // tokens whose picks fit the device cache together, a multiple of N_GROUP

    ggml_tensor * get_raw   (int32_t il) const;
    ggml_tensor * get_pooled(int32_t il) const;
    ggml_tensor * get_k     (int32_t il) const;
    ggml_tensor * get_v     (int32_t il) const;

    // the row lists of one round of tokens (I32 [n_res, n_groups]); running it brings the picked pages to the device
    // news: the K, V and raw indexer rows of this ubatch, for the first round. dep: the attention of the round before
    ggml_tensor * build_rows(ggml_context * ctx, int32_t il, uint32_t round, ggml_tensor * top_k, ggml_tensor * top_score,
            ggml_tensor * blocks, ggml_tensor * tail, const std::array<ggml_tensor *, 3> & news, ggml_tensor * dep,
            int64_t n_res, int64_t n_group);
    // resident: the rows of this ubatch of all layers, [K | V | raw, n_tokens, n_layer], to the RAM buffer
    ggml_tensor * build_store(ggml_context * ctx, ggml_tensor * news);
    ggml_tensor * build_mask(ggml_context * ctx, int32_t il, uint32_t round, ggml_tensor * rows, int64_t n_group, ggml_type type);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct layer;
    struct round_ref;
    struct file_io;

    llama_kv_tier();

    void init(const llama_model & model, const llama_memory_params & params, const std::vector<int32_t> & ils, uint32_t n_cells,
              uint32_t n_ubatch, uint32_t n_seq_max, size_t budget, size_t ram, const std::string & dir);

    void frame_touch(uint32_t frame, bool write);
    uint32_t frame_to_ram(uint32_t frame);
    void flush(size_t n_frames, bool wait);
    void block_release(uint32_t slot);

    void op_rows(ggml_tensor * dst, layer & l);
    void op_mask(ggml_tensor * dst, const layer & l, int ith, int nth);
    void store_news(layer & l, const std::function<const float * (uint32_t part, size_t i)> & row);
    void fetch(layer & l);
    uint32_t page_row(layer & l, uint32_t page);
    uint32_t cache_slot(layer & l);
    void log_stats(bool force);

    static void cb_rows(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void cb_store(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void cb_mask(ggml_tensor * dst, int ith, int nth, void * userdata);

    uint32_t n_cells  = 0;
    uint32_t n_kv     = 0;
    uint32_t n_ring   = 0; // frames
    uint32_t n_ram    = 0; // frames
    uint32_t n_cache  = 0; // pages per layer
    uint32_t n_blocks = 0;
    uint32_t n_pad    = 0;
    uint32_t n_round  = 0; // tokens per round, follows the demand
    uint32_t demand   = 0; // most cache pages that a round of the last ubatch used

    size_t row_k   = 0;
    size_t row_v   = 0;
    size_t row_raw = 0;

    bool is_resident = false;

    uint64_t clock = 0; // ubatches, for the ring and the RAM buffer

    std::vector<layer> layers;
    std::map<int32_t, uint32_t> map_il;
    std::vector<std::vector<round_ref>> refs;

    // frames
    std::vector<uint32_t> ring_of;    // per frame: its ring slot
    std::vector<uint32_t> ram_of;     // per frame: its RAM slot
    std::vector<uint8_t>  on_file;    // per frame: the file has its rows
    std::vector<uint32_t> ring_frame; // per slot
    std::vector<uint64_t> ring_stamp;
    std::vector<uint32_t> ram_frame;
    std::vector<uint64_t> ram_stamp;
    std::vector<uint8_t>  ram_dirty;
    std::vector<uint32_t> cells_cur;  // of the current ubatch

    // blocks
    std::vector<uint32_t> block_of; // per cell
    std::vector<std::array<uint32_t, PAGE>> block_cells;
    std::vector<uint32_t> block_free;
    std::vector<uint32_t> block_pending;

    std::unique_ptr<file_io> io;
    std::unique_ptr<llama_memory_bufs> bufs;

    struct {
        uint64_t picks = 0, ring = 0, cache = 0, ram = 0, file = 0, dropped = 0;
        uint64_t bytes_read = 0, bytes_written = 0;
        int64_t  us_read = 0, us_upload = 0, us_rows = 0;
        int64_t  t_log = 0;
        uint64_t n_ubatch = 0;
    } st;
};
