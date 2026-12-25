#include "llama-kv-tier.h"
#include "llama-kv-tier-io.h"

#include "llama-impl.h"
#include "llama-cparams.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>

struct llama_kv_tier::layer {
    int32_t  il;
    uint32_t idx;

    ggml_tensor * k      = nullptr; // [n_embd_k, ring + cache cells]
    ggml_tensor * v      = nullptr;
    ggml_tensor * raw    = nullptr; // [indexer_head_size, ring cells]
    ggml_tensor * pooled = nullptr; // [indexer_head_size, blocks + padding]

    // RAM slots, each a record as in the file: FRAME/PAGE pages of K then V rows, then the raw keys
    std::unique_ptr<aligned_buf> ram;

    // the cache of older pages
    std::vector<uint32_t> slot_of;   // per page
    std::vector<uint32_t> slot_page; // per slot
    std::vector<uint32_t> slot_tick;
    std::vector<uint8_t>  slot_freq;
    uint32_t hand = 0;
    uint32_t tick = 0; // rounds
    uint32_t n_used = 0; // pages of the round at hand

    struct miss { uint32_t page; uint32_t slot; };
    std::vector<miss> misses;

    std::vector<uint8_t> block_see; // per block: the tokens of the group at hand that picked it, all 0 between groups

    // of the current round, for the mask
    std::vector<uint8_t> vis; // per entry of the row lists: the tokens of the group that see it
};

struct llama_kv_tier::round_ref {
    llama_kv_tier * tier;
    uint32_t idx;
    uint32_t round;
};

// sizes of the RAM and file records
struct rec_size {
    size_t page; // K and V rows of a page
    size_t rec;

    rec_size(size_t row_k, size_t row_v, size_t row_raw) :
        page(GGML_PAD(llama_kv_tier::PAGE*(row_k + row_v), IO_ALIGN)),
        rec(llama_kv_tier::FRAME/llama_kv_tier::PAGE*page + GGML_PAD(llama_kv_tier::FRAME*row_raw, IO_ALIGN)) {}
};

llama_kv_tier::llama_kv_tier() = default;

llama_kv_tier::~llama_kv_tier() {
    log_stats(true);
}

static size_t env_mib(const char * name, size_t def) {
    const char * s = getenv(name);
    return (s ? (size_t) std::max(1, atoi(s)) : def)*1024*1024;
}

std::unique_ptr<llama_kv_tier> llama_kv_tier::make(
        const llama_model & model, const llama_memory_params & params, const llama_cparams & cparams, const layer_filter_cb & filter) {
    const char * dir = getenv("LLAMA_KV_TIER");
    if (dir == nullptr || dir[0] == 0 || !filter) {
        return nullptr;
    }

    const auto & hp = model.hparams;

    std::vector<int32_t> ils;
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if (hp.has_kv(il) && filter(il)) {
            ils.push_back(il);
        }
    }
    if (ils.empty()) {
        return nullptr;
    }

    const uint32_t n_cells = cparams.n_ctx_seq;
    const size_t   row     = ggml_row_size(params.type_k, hp.n_embd_k_gqa(ils[0]) + 2*hp.indexer_head_size) + ggml_row_size(params.type_v, hp.n_embd_v_gqa(ils[0]));
    const size_t   budget  = env_mib("LLAMA_KV_TIER_MIB", 96);
    if (row*n_cells <= budget) {
        LLAMA_LOG_INFO("%s: %u cells fit the device budget, the tier stays off\n", __func__, n_cells);
        return nullptr;
    }

    const char * why =
        hp.indexer_kpool != PAGE || !hp.indexer_kpool_by_order               ? "it needs an indexer over blocks of 4 cells" :
        params.type_k != GGML_TYPE_F16 || params.type_v != GGML_TYPE_F16     ? "it needs f16 K and V" :
        !cparams.flash_attn || !cparams.offload_kqv                          ? "it needs flash attention and an offloaded KV cache" :
        !cparams.kv_unified && cparams.n_seq_max > 1                         ? "several sequences need --kv-unified" : nullptr;
    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: the tier stays off: %s\n", __func__, why);
        return nullptr;
    }

    std::unique_ptr<llama_kv_tier> res(new llama_kv_tier());
    res->init(model, params, ils, n_cells, cparams.n_ubatch, cparams.n_seq_max, budget, env_mib("LLAMA_KV_TIER_RAM_MIB", 192), dir);
    return res;
}

void llama_kv_tier::init(const llama_model & model, const llama_memory_params & params, const std::vector<int32_t> & ils, uint32_t n_cells_,
        uint32_t n_ubatch, uint32_t n_seq_max, size_t budget, size_t ram, const std::string & dir) {
    const auto & hp = model.hparams;

    const int64_t n_k   = hp.n_embd_k_gqa(ils[0]);
    const int64_t n_v   = hp.n_embd_v_gqa(ils[0]);
    const int64_t n_idx = hp.indexer_head_size;

    n_cells = GGML_PAD(n_cells_, FRAME);
    row_k   = ggml_row_size(params.type_k, n_k);
    row_v   = ggml_row_size(params.type_v, n_v);
    row_raw = ggml_row_size(params.type_k, n_idx);

    const rec_size rs(row_k, row_v, row_raw);

    // frames that one ubatch can touch: its own cells, scattered over the sequences, and the tails they complete
    const uint32_t n_touch = n_ubatch/FRAME + 4*n_seq_max + 4;

    n_blocks = n_cells/PAGE;
    n_pad    = n_ubatch/PAGE + n_seq_max;
    n_ram    = std::max((uint32_t) std::min<size_t>(ram/(rs.rec*ils.size()), n_cells/FRAME), 4*n_touch);

    // chats of up to 1024 frames stay whole in the ring, if the pooled keys leave room for that and as much cache
    const size_t size_pooled = (n_blocks + n_pad)*row_raw;
    const size_t size_frame  = FRAME*(row_k + row_v + row_raw);
    n_ring = std::max<uint32_t>(2*n_touch, std::min<size_t>(1024, budget > size_pooled ? (budget - size_pooled)/2/size_frame : 0));

    const size_t size_fixed = size_pooled + n_ring*size_frame;
    const size_t size_page  = PAGE*(row_k + row_v);
    // at least what the smallest round can pick, so that nothing has to be left out
    n_cache = std::max<uint32_t>(N_GROUP*(hp.indexer_top_k/PAGE + 2), budget > size_fixed ? (budget - size_fixed)/size_page : 0);

    ggml_init_params ip = { 4*ils.size()*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(model.dev_layer(ils[0]));

    const int64_t n_rows = (int64_t) n_ring*FRAME + (int64_t) n_cache*PAGE;
    for (const int32_t il : ils) {
        GGML_ASSERT(hp.n_embd_k_gqa(il) == n_k && hp.n_embd_v_gqa(il) == n_v);
        GGML_ASSERT(model.dev_layer(il) == model.dev_layer(ils[0]) && "kv tier: all attention layers must be on one device");
        layer l;
        l.il     = il;
        l.idx    = (uint32_t) layers.size();
        l.k      = ggml_new_tensor_2d(ctx.get(), params.type_k, n_k,   n_rows);
        l.v      = ggml_new_tensor_2d(ctx.get(), params.type_v, n_v,   n_rows);
        l.raw    = ggml_new_tensor_2d(ctx.get(), params.type_k, n_idx, (int64_t) n_ring*FRAME);
        l.pooled = ggml_new_tensor_2d(ctx.get(), params.type_k, n_idx, n_blocks + n_pad);
        ggml_format_name(l.k,      "tier_k_l%d",      il);
        ggml_format_name(l.v,      "tier_v_l%d",      il);
        ggml_format_name(l.raw,    "tier_raw_l%d",    il);
        ggml_format_name(l.pooled, "tier_pooled_l%d", il);
        l.ram = std::make_unique<aligned_buf>();
        map_il[il] = l.idx;
        layers.push_back(std::move(l));
    }

    bufs = std::make_unique<llama_memory_bufs>(params.no_alloc);
    ggml_backend_buffer_t buf = bufs->emplace(std::move(ctx), buft, "kv tier");

    const uint64_t size_file = (uint64_t) rs.rec*(n_cells/FRAME)*layers.size();
    if (!params.no_alloc) {
        io = std::make_unique<file_io>(dir, size_file);
        for (auto & l : layers) {
            l.ram->grow(rs.rec*n_ram);
        }
    }

    refs.resize(layers.size());
    for (uint32_t i = 0; i < layers.size(); ++i) {
        for (uint32_t r = 0; r <= n_ubatch/N_GROUP; ++r) {
            refs[i].push_back({ this, i, r });
        }
    }

    clear();

    const double mib = 1024.0*1024.0;
    LLAMA_LOG_INFO("%s: %u cells, %zu layers: device %.0f MiB (%u ring cells, %u cache cells per layer), RAM %.0f MiB, file up to %.0f MiB in %s\n",
            __func__, n_cells, layers.size(), ggml_backend_buffer_get_size(buf)/mib, n_ring*FRAME, n_cache*PAGE,
            rs.rec*n_ram*layers.size()/mib, size_file/mib, dir.c_str());
}

void llama_kv_tier::clear() {
    flush(0, true);

    const uint32_t n_frames = n_cells/FRAME;
    ring_of.assign(n_frames, NONE);
    ram_of .assign(n_frames, NONE);
    on_file.assign(n_frames, 0);
    ring_frame.assign(n_ring, NONE);
    ring_stamp.assign(n_ring, 0);
    ram_frame.assign(n_ram, NONE);
    ram_stamp.assign(n_ram, 0);
    ram_dirty.assign(n_ram, 0);

    for (auto & l : layers) {
        l.slot_of  .assign(n_cells/PAGE, NONE);
        l.slot_page.assign(n_cache, NONE);
        l.slot_tick.assign(n_cache, 0);
        l.slot_freq.assign(n_cache, 0);
        l.hand = 0;
        l.tick = 0;
    }

    block_of.assign(n_cells, NONE);
    block_cells.resize(n_blocks);
    block_free.resize(n_blocks);
    for (uint32_t i = 0; i < n_blocks; ++i) {
        block_free[i] = n_blocks - 1 - i;
    }
    block_pending.clear();
    cells_cur.clear();
    clock   = 0;
    demand  = 0;
    n_round = 2*N_GROUP;
}

//
// frames
//

// writes the oldest frames of the RAM buffer to the file. a frame keeps its RAM slot until another one needs it
void llama_kv_tier::flush(size_t n_frames, bool wait) {
    if (!io) {
        return;
    }
    if (io->flushing) {
        if (!io->is_done(*io->flushing, wait)) {
            return;
        }
        for (const uint32_t s : io->flushing->frames) {
            ram_dirty[s] = 0;
            on_file[ram_frame[s]] = 1;
        }
        io->flushing.reset();
    }

    std::vector<uint32_t> old;
    if (n_frames > 0) {
        for (uint32_t s = 0; s < n_ram; ++s) {
            if (ram_dirty[s] && ram_stamp[s] < clock) {
                old.push_back(s);
            }
        }
    }
    if (old.empty()) {
        return;
    }
    n_frames = std::min(n_frames, old.size());
    std::partial_sort(old.begin(), old.begin() + n_frames, old.end(), [&](uint32_t a, uint32_t b) { return ram_stamp[a] < ram_stamp[b]; });
    old.resize(n_frames);

    const rec_size rs(row_k, row_v, row_raw);
    auto b = std::make_shared<file_io::batch>();
    for (const auto & l : layers) {
        for (const uint32_t s : old) {
            b->ops.push_back({ rs.rec*((uint64_t) l.idx*(n_cells/FRAME) + ram_frame[s]), l.ram->data + rs.rec*s, rs.rec, true });
        }
    }
    st.bytes_written += rs.rec*b->ops.size();
    b->frames = std::move(old);
    io->flushing = b;
    io->submit(b, false);
}

uint32_t llama_kv_tier::frame_to_ram(uint32_t frame) {
    uint32_t s = ram_of[frame];
    if (s != NONE) {
        // a frame on its way to the file must not change
        if (io->flushing && ram_dirty[s] && std::find(io->flushing->frames.begin(), io->flushing->frames.end(), s) != io->flushing->frames.end()) {
            flush(0, true);
        }
        return s;
    }

    auto oldest_clean = [&]() {
        uint32_t res = NONE;
        for (uint32_t i = 0; i < n_ram; ++i) {
            if (!ram_dirty[i] && (ram_frame[i] == NONE || ram_stamp[i] < clock) && (res == NONE || ram_stamp[i] < ram_stamp[res])) {
                res = i;
            }
        }
        return res;
    };

    flush(0, false);
    s = oldest_clean();
    if (s == NONE) {
        flush(0, true);
        flush(n_ram/4, false);
        flush(0, true);
        s = oldest_clean();
    }
    GGML_ASSERT(s != NONE && "kv tier: the RAM buffer is too small for a ubatch");

    if (ram_frame[s] != NONE) {
        ram_of[ram_frame[s]] = NONE;
    }
    ram_frame[s]  = frame;
    ram_of[frame] = s;

    if (on_file[frame]) {
        const rec_size rs(row_k, row_v, row_raw);
        std::vector<file_io::op> ops;
        for (const auto & l : layers) {
            ops.push_back({ rs.rec*((uint64_t) l.idx*(n_cells/FRAME) + frame), l.ram->data + rs.rec*s, rs.rec, false });
        }
        st.bytes_read += rs.rec*ops.size();
        io->run_all(std::move(ops));
    }
    return s;
}

// brings a frame to the ring, for its raw keys or for new rows
void llama_kv_tier::frame_touch(uint32_t frame, bool write) {
    if (ring_of[frame] != NONE && !write) {
        ring_stamp[ring_of[frame]] = clock;
        return;
    }

    const bool has_rows = ram_of[frame] != NONE || on_file[frame];
    const uint32_t s = frame_to_ram(frame);
    ram_stamp[s] = clock;
    if (write) {
        ram_dirty[s] = 1;
    }

    if (ring_of[frame] != NONE) {
        ring_stamp[ring_of[frame]] = clock;
        return;
    }

    uint32_t r = 0;
    for (uint32_t i = 1; i < n_ring; ++i) {
        if (ring_stamp[i] < ring_stamp[r]) {
            r = i;
        }
    }
    GGML_ASSERT((ring_frame[r] == NONE || ring_stamp[r] < clock) && "kv tier: the ring is too small for a ubatch");
    if (ring_frame[r] != NONE) {
        ring_of[ring_frame[r]] = NONE;
    }
    ring_frame[r]  = frame;
    ring_stamp[r]  = clock;
    ring_of[frame] = r;

    // from here on the pages are read from the ring, and new rows go only there
    const uint32_t page0 = frame*(FRAME/PAGE);
    for (auto & l : layers) {
        for (uint32_t p = page0; p < page0 + FRAME/PAGE; ++p) {
            if (l.slot_of[p] != NONE) {
                l.slot_page[l.slot_of[p]] = NONE;
                l.slot_freq[l.slot_of[p]] = 0;
                l.slot_of[p] = NONE;
            }
        }
    }

    if (!has_rows) {
        return;
    }
    const rec_size rs(row_k, row_v, row_raw);
    for (auto & l : layers) {
        const uint8_t * rec = l.ram->data + rs.rec*s;
        for (uint32_t p = 0; p < FRAME/PAGE; ++p) {
            const size_t row = (size_t) r*FRAME + p*PAGE;
            ggml_backend_tensor_set(l.k, rec + p*rs.page,              row*row_k, PAGE*row_k);
            ggml_backend_tensor_set(l.v, rec + p*rs.page + PAGE*row_k, row*row_v, PAGE*row_v);
        }
        ggml_backend_tensor_set(l.raw, rec + FRAME/PAGE*rs.page, (size_t) r*FRAME*row_raw, FRAME*row_raw);
    }
}

void llama_kv_tier::begin(const std::vector<uint32_t> & cells, uint32_t n_kv) {
    ++clock;
    ++st.n_ubatch;

    // the tokens of a prompt share most of their picks, how much depends on the text. a round grows while its picks take
    // little of the cache, and shrinks long before they fill it. a new prompt starts small
    if (cells_cur.size() < 8*N_GROUP) {
        n_round = 2*N_GROUP;
    } else if (demand > n_cache/2) {
        n_round = std::max(n_round/2, N_GROUP);
    } else if (demand < n_cache/5) {
        n_round = std::min(n_round*2, 8*N_GROUP);
    }
    demand = 0;

    // of a ubatch that failed
    for (const uint32_t b : std::vector<uint32_t>(block_pending)) {
        block_release(b);
    }
    block_pending.clear();

    cells_cur = cells;
    for (const uint32_t c : cells) {
        if (block_of[c] != NONE) {
            block_release(block_of[c]);
        }
        const uint32_t f = c/FRAME;
        // once per ubatch and frame
        if (ring_of[f] == NONE || ram_of[f] == NONE || ram_stamp[ram_of[f]] != clock || !ram_dirty[ram_of[f]]) {
            frame_touch(f, true);
        }
    }

    static const bool no_resident = getenv("LLAMA_KV_TIER_NO_RESIDENT") != nullptr; // for tests: both ways must give the same bits
    is_resident = !no_resident && n_kv <= n_ring*FRAME;
    for (uint32_t f = 0; is_resident && f < (n_kv + FRAME - 1)/FRAME; ++f) {
        // a frame without rows was never written, nothing reads it
        is_resident = ring_of[f] != NONE || (ram_of[f] == NONE && !on_file[f]);
    }

    const uint32_t n_dirty = (uint32_t) std::count_if(ram_dirty.begin(), ram_dirty.end(), [](uint8_t d) { return d != 0; });
    if (n_dirty > n_ram/2) {
        flush(n_ram/4, false);
    }
    log_stats(false);
}

void llama_kv_tier::commit() {
    block_pending.clear();
}

uint32_t llama_kv_tier::n_nodes() const {
    // a round has about 25 nodes: its lists, mask and queries, the attention, and the joining of the results
    return (uint32_t) (32*layers.size()*refs[0].size());
}

uint32_t llama_kv_tier::ring_row(uint32_t cell) const {
    const uint32_t r = ring_of[cell/FRAME];
    GGML_ASSERT(r != NONE);
    return r*FRAME + cell%FRAME;
}

//
// blocks
//

void llama_kv_tier::block_release(uint32_t slot) {
    bool used = false;
    for (const uint32_t c : block_cells[slot]) {
        if (block_of[c] == slot) {
            block_of[c] = NONE;
            used = true;
        }
    }
    if (used) {
        block_free.push_back(slot);
    }
}

bool llama_kv_tier::block_valid(const uint32_t * cells) const {
    const uint32_t b = block_of[cells[0]];
    return b != NONE && std::equal(cells, cells + PAGE, block_cells[b].begin());
}

void llama_kv_tier::block_new(const uint32_t * cells) {
    for (uint32_t i = 0; i < PAGE; ++i) {
        if (block_of[cells[i]] != NONE) {
            block_release(block_of[cells[i]]);
        }
        frame_touch(cells[i]/FRAME, false);
    }
    // each cell is in at most one block, so there is always a free one
    GGML_ASSERT(!block_free.empty());
    const uint32_t b = block_free.back();
    block_free.pop_back();
    for (uint32_t i = 0; i < PAGE; ++i) {
        block_of[cells[i]] = b;
        block_cells[b][i]  = cells[i];
    }
    block_pending.push_back(b);
}

uint32_t llama_kv_tier::block_slot(uint32_t cell) const {
    GGML_ASSERT(block_of[cell] != NONE);
    return block_of[cell];
}

uint32_t llama_kv_tier::block_slot_pad(uint32_t i) const {
    GGML_ASSERT(i < n_pad);
    return n_blocks + i;
}

//
// graph
//

ggml_tensor * llama_kv_tier::get_raw   (int32_t il) const { return layers[map_il.at(il)].raw; }
ggml_tensor * llama_kv_tier::get_pooled(int32_t il) const { return layers[map_il.at(il)].pooled; }
ggml_tensor * llama_kv_tier::get_k     (int32_t il) const { return layers[map_il.at(il)].k; }
ggml_tensor * llama_kv_tier::get_v     (int32_t il) const { return layers[map_il.at(il)].v; }

ggml_tensor * llama_kv_tier::build_rows(ggml_context * ctx, int32_t il, uint32_t round, ggml_tensor * top_k, ggml_tensor * top_score,
        ggml_tensor * blocks, ggml_tensor * tail, const std::array<ggml_tensor *, 3> & news, ggml_tensor * dep,
        int64_t n_res, int64_t n_group) {
    std::vector<ggml_tensor *> args = { top_k, top_score, blocks, tail };
    if (round == 0) {
        args.insert(args.end(), news.begin(), news.end());
    } else {
        args.push_back(dep);
    }
    const int64_t n_groups = (top_k->ne[1] + n_group - 1)/n_group;
    return ggml_custom_4d(ctx, GGML_TYPE_I32, n_res, n_groups, 1, 1, args.data(), (int) args.size(), cb_rows, 1, &refs[map_il.at(il)].at(round));
}

ggml_tensor * llama_kv_tier::build_mask(ggml_context * ctx, int32_t il, uint32_t round, ggml_tensor * rows, int64_t n_group, ggml_type type) {
    return ggml_custom_4d(ctx, type, rows->ne[0], n_group, 1, rows->ne[1], &rows, 1, cb_mask, GGML_N_TASKS_MAX, &refs[map_il.at(il)].at(round));
}

void llama_kv_tier::cb_rows(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith == 0) {
        const auto & ref = *(const round_ref *) userdata;
        layer & l = ref.tier->layers[ref.idx];
        if (ref.round == 0) {
            GGML_ASSERT(dst->src[4]->ne[1] == (int64_t) ref.tier->cells_cur.size());
            ref.tier->store_news(l, [dst](uint32_t part, size_t i) {
                return (const float *) ((const char *) dst->src[4 + part]->data + i*dst->src[4 + part]->nb[1]);
            });
        }
        ref.tier->op_rows(dst, l);
    }
}

void llama_kv_tier::cb_mask(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & ref = *(const round_ref *) userdata;
    ref.tier->op_mask(dst, ref.tier->layers[ref.idx], ith, nth);
}

// the new rows go to the RAM buffer. they were read back from the device tensors, so these are the same bits
void llama_kv_tier::store_news(layer & l, const std::function<const float * (uint32_t part, size_t i)> & row) {
    const rec_size rs(row_k, row_v, row_raw);
    for (size_t i = 0; i < cells_cur.size(); ++i) {
        const uint32_t c = cells_cur[i];
        uint8_t * rec  = l.ram->data + rs.rec*ram_of[c/FRAME];
        uint8_t * page = rec + c%FRAME/PAGE*rs.page;
        ggml_fp32_to_fp16_row(row(0, i), (ggml_fp16_t *) (page + c%PAGE*row_k),                          l.k->ne[0]);
        ggml_fp32_to_fp16_row(row(1, i), (ggml_fp16_t *) (page + PAGE*row_k + c%PAGE*row_v),             l.v->ne[0]);
        ggml_fp32_to_fp16_row(row(2, i), (ggml_fp16_t *) (rec + FRAME/PAGE*rs.page + c%FRAME*row_raw), l.raw->ne[0]);
    }
}

ggml_tensor * llama_kv_tier::build_store(ggml_context * ctx, ggml_tensor * news) {
    return ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, &news, 1, cb_store, GGML_N_TASKS_MAX, this);
}

void llama_kv_tier::cb_store(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto & tier = *(llama_kv_tier *) userdata;
    GGML_ASSERT(dst->src[0]->ne[1] == (int64_t) tier.cells_cur.size());
    for (size_t i = ith; i < tier.layers.size(); i += nth) {
        layer & l = tier.layers[i];
        const ggml_tensor * t = dst->src[0];
        const int64_t part_offs[3] = { 0, l.k->ne[0], l.k->ne[0] + l.v->ne[0] };
        tier.store_news(l, [&](uint32_t part, size_t j) {
            return (const float *) ((const char *) t->data + i*t->nb[2] + j*t->nb[1]) + part_offs[part];
        });
    }
}

// a clock sweep: a page that was picked often is passed over a few times
uint32_t llama_kv_tier::cache_slot(layer & l) {
    for (uint32_t i = 0; i < 5*n_cache; ++i) {
        const uint32_t s = l.hand;
        l.hand = l.hand + 1 == n_cache ? 0 : l.hand + 1;
        if (l.slot_page[s] == NONE) {
            return s;
        }
        if (l.slot_tick[s] == l.tick) {
            continue; // this round reads it
        }
        if (l.slot_freq[s] > 0) {
            --l.slot_freq[s];
            continue;
        }
        l.slot_of[l.slot_page[s]] = NONE;
        return s;
    }
    return NONE;
}

// the device row of the first cell of a page. a page that is not there gets a slot and is read by fetch()
uint32_t llama_kv_tier::page_row(layer & l, uint32_t page) {
    const uint32_t r = ring_of[page/(FRAME/PAGE)];
    if (r != NONE) {
        ++st.ring;
        return r*FRAME + page%(FRAME/PAGE)*PAGE;
    }
    uint32_t s = l.slot_of[page];
    if (s == NONE) {
        s = cache_slot(l);
        if (s == NONE) {
            if (st.dropped++ == 0) {
                LLAMA_LOG_WARN("%s: the picks of %u tokens do not fit the device cache, raise LLAMA_KV_TIER_MIB: answers can differ\n", __func__, n_round);
            }
            return NONE;
        }
        l.slot_of[page] = s;
        l.slot_page[s]  = page;
        l.slot_freq[s]  = 0;
        l.misses.push_back({ page, s });
    } else if (l.slot_tick[s] != l.tick) {
        ++st.cache;
        l.slot_freq[s] = std::min(l.slot_freq[s] + 1, 3);
    }
    if (l.slot_tick[s] != l.tick) {
        l.slot_tick[s] = l.tick;
        ++l.n_used;
    }
    return n_ring*FRAME + s*PAGE;
}

void llama_kv_tier::fetch(layer & l) {
    if (l.misses.empty()) {
        return;
    }
    const rec_size rs(row_k, row_v, row_raw);
    static thread_local aligned_buf stage;
    stage.grow(l.misses.size()*rs.page);

    std::sort(l.misses.begin(), l.misses.end(), [](const layer::miss & a, const layer::miss & b) { return a.page < b.page; });

    const int64_t t0 = ggml_time_us();
    std::vector<file_io::op> ops;
    for (size_t i = 0; i < l.misses.size(); ++i) {
        const uint32_t page  = l.misses[i].page;
        const uint32_t frame = page/(FRAME/PAGE);
        const size_t   offs  = page%(FRAME/PAGE)*rs.page;
        uint8_t * dst = stage.data + i*rs.page;
        if (ram_of[frame] != NONE) {
            memcpy(dst, l.ram->data + rs.rec*ram_of[frame] + offs, rs.page);
            ++st.ram;
            continue;
        }
        GGML_ASSERT(on_file[frame]);
        ++st.file;
        const uint64_t at = rs.rec*((uint64_t) l.idx*(n_cells/FRAME) + frame) + offs;
        if (!ops.empty() && ops.back().offs + ops.back().size == at && ops.back().buf + ops.back().size == dst) {
            ops.back().size += rs.page;
        } else {
            ops.push_back({ at, dst, rs.page, false });
        }
        st.bytes_read += rs.page;
    }
    io->run_all(std::move(ops));

    const int64_t t1 = ggml_time_us();
    for (size_t i = 0; i < l.misses.size(); ++i) {
        const size_t row = (size_t) n_ring*FRAME + (size_t) l.misses[i].slot*PAGE;
        ggml_backend_tensor_set(l.k, stage.data + i*rs.page,              row*row_k, PAGE*row_k);
        ggml_backend_tensor_set(l.v, stage.data + i*rs.page + PAGE*row_k, row*row_v, PAGE*row_v);
    }
    l.misses.clear();
    st.us_read   += t1 - t0;
    st.us_upload += ggml_time_us() - t1;
}

// lists the device rows of the picked blocks and of the tails, once per group, blocks in order
void llama_kv_tier::op_rows(ggml_tensor * dst, layer & l) {
    const int64_t t0 = ggml_time_us();
    const int64_t t_io = st.us_read + st.us_upload;

    const ggml_tensor * top_k  = dst->src[0]; // [n_top, n_tokens]
    const ggml_tensor * score  = dst->src[1]; // [n_top, n_tokens], -inf for a pick that is not visible
    const ggml_tensor * blocks = dst->src[2]; // [PAGE, n_pool]
    const ggml_tensor * tail   = dst->src[3]; // [PAGE - 1, n_tokens]

    const int64_t n_res    = dst->ne[0];
    const int64_t n_groups = dst->ne[1];
    const int64_t n_tokens = top_k->ne[1];
    // a round holds whole groups, a decode step has one token per group
    const int64_t n_group  = n_groups == n_tokens ? 1 : N_GROUP;

    ++l.tick;
    l.n_used = 0;
    l.vis.assign(n_res*n_groups, 0);

    std::vector<uint8_t> & see = l.block_see;
    see.resize(std::max(see.size(), (size_t) blocks->ne[1]), 0);
    std::vector<uint32_t> picks;
    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t i0 = g*n_group;
        const int64_t i1 = std::min(n_tokens, i0 + n_group);

        picks.clear();
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t * p = (const int32_t *) ((const char *) top_k->data + i*top_k->nb[1]);
            const float   * s = (const float   *) ((const char *) score->data + i*score->nb[1]);
            for (int64_t j = 0; j < top_k->ne[0]; ++j) {
                if (s[j] > -INFINITY) {
                    if (see[p[j]] == 0) {
                        picks.push_back((uint32_t) p[j]);
                    }
                    see[p[j]] |= (uint8_t) (1u << (i - i0));
                }
            }
        }

        int32_t * rows = (int32_t *) ((char *) dst->data + g*dst->nb[1]);
        uint8_t * vis  = l.vis.data() + g*n_res;
        int64_t e = 0;
        uint32_t page_last = NONE;
        uint32_t row_last  = NONE;
        auto emit = [&](int32_t cell, uint8_t tokens) {
            const bool     real = cell >= 0 && (uint32_t) cell < n_kv;
            const uint32_t page = real ? cell/PAGE : NONE;
            if (page != page_last) {
                page_last = page;
                row_last  = real ? page_row(l, page) : NONE;
            }
            rows[e] = row_last == NONE ? -1 : (int32_t) (row_last + cell%PAGE);
            vis[e]  = row_last == NONE ?  0 : tokens;
            ++e;
        };
        // the order of the lists without a tier, so the sums over them round alike
        std::sort(picks.begin(), picks.end());
        GGML_ASSERT((int64_t) picks.size()*PAGE + (i1 - i0)*tail->ne[0] <= n_res);
        for (const uint32_t b : picks) {
            const int32_t * c = (const int32_t *) ((const char *) blocks->data + b*blocks->nb[1]);
            for (uint32_t k = 0; k < PAGE; ++k) {
                emit(c[k], see[b]);
            }
            see[b] = 0;
        }
        st.picks += picks.size();
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t * c = (const int32_t *) ((const char *) tail->data + i*tail->nb[1]);
            for (int64_t k = 0; k < tail->ne[0]; ++k) {
                emit(c[k], (uint8_t) (1u << (i - i0)));
            }
        }
        std::fill(rows + e, rows + n_res, -1);
    }

    demand = std::max(demand, l.n_used);
    fetch(l);
    st.us_rows += ggml_time_us() - t0 - (st.us_read + st.us_upload - t_io);
}

void llama_kv_tier::op_mask(ggml_tensor * dst, const layer & l, int ith, int nth) {
    GGML_ASSERT(dst->type == GGML_TYPE_F16);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_group = dst->ne[1];
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
    GGML_ASSERT((int64_t) l.vis.size() == n_res*dst->ne[3]);
    for (int64_t g = ith; g < dst->ne[3]; g += nth) {
        const uint8_t * vis = l.vis.data() + g*n_res;
        for (int64_t j = 0; j < n_group; ++j) {
            ggml_fp16_t * out = (ggml_fp16_t *) ((char *) dst->data + j*dst->nb[1] + g*dst->nb[3]);
            for (int64_t e = 0; e < n_res; ++e) {
                out[e] = (vis[e] >> j) & 1 ? keep : drop;
            }
        }
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_tier::memory_breakdown() const {
    return bufs->memory_breakdown();
}

void llama_kv_tier::log_stats(bool force) {
    const int64_t now = ggml_time_us();
    if (st.n_ubatch == 0 || (!force && now - st.t_log < 5000000)) {
        return;
    }
    const double mib = 1024.0*1024.0;
    if (st.t_log != 0) {
        const uint64_t n = std::max<uint64_t>(1, st.cache + st.ram + st.file);
        const double   u = 1000.0*st.n_ubatch;
        LLAMA_LOG_INFO("kv_tier: %zu layers, %llu steps in %.1f s: old pages %.2f%% on device, %.2f%% RAM, %.2f%% file | read %.1f MiB, written %.1f MiB | per step: pick %.2f ms, read %.2f ms, upload %.2f ms | dropped %llu\n",
                layers.size(), (unsigned long long) st.n_ubatch, (now - st.t_log)/1e6, 100.0*st.cache/n, 100.0*st.ram/n, 100.0*st.file/n,
                st.bytes_read/mib, st.bytes_written/mib, st.us_rows/u, st.us_read/u, st.us_upload/u, (unsigned long long) st.dropped);
    }
    st = {};
    st.t_log = now;
}
