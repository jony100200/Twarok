#pragma once

// llama-blobpager.h — E7b hybrid hit/miss execution module (BlobPager + Strata MoE offloading).
//
// MIT License. Adapted for KS llama.cpp with fused gate_up support and auto-pins.
//
// Env-gated: active only when BLOBPAGER_PINS=<pins file|auto:N> is set at model load.
// At the end of llama_model::load_tensors, allocates per-serving-layer GPU
// pools (pinned experts + 1 zero dummy slot) filled from the
// CPU-resident expert tensors, a per-layer GPU slot-remap table SLOTS[n_expert]
// (expert -> slot, miss -> dummy), and per-layer GPU correction tensors
// [n_embd, BLOBPAGER_MAXT] F32.
//
// During decode (ubatch n_tokens <= maxt), llm_graph_context::build_moe_ffn
// routes gate/up/down through the pools via a get_rows remap (misses land on
// the zero dummy, contributing exact 0), and adds the correction tensor to the
// MoE output. The eval-callback wrapper intercepts each ffn_moe_topk-<il>
// node, computes the miss experts on the CPU from the same quantized expert
// bytes with the same gating weights, and writes the correction into the GPU tensor.
//
// With BLOBPAGER_PINS unset every hook is a no-op and the model runs
// byte-identical to unpatched llama.cpp.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

struct llama_model;

// true once setup succeeded (BLOBPAGER_PINS set, pools allocated and filled)
LLAMA_API bool          llama_blobpager_active();
LLAMA_API void          llama_blobpager_selftest(const struct llama_model & model);

// called once at the end of load_tensors; reads BLOBPAGER_PINS / BLOBPAGER_MAXT
LLAMA_API void          llama_blobpager_setup(struct llama_model & model);

// install before/instead of the raw cparams.cb_eval on the sched; the wrapper
// chains to this user callback (accounting) and adds the CPU miss pass
LLAMA_API void          llama_blobpager_set_user_cb(ggml_backend_sched_eval_callback cb, void * user_data);

// the sched eval callback (wraps the user's)
LLAMA_API bool          llama_blobpager_cb_eval(struct ggml_tensor * t, bool ask, void * user_data);

// graph-builder hooks, called from llm_graph_context::build_moe_ffn
LLAMA_API bool          llama_blobpager_hybrid(int il, int64_t n_tokens, bool norm_w, float w_scale);
LLAMA_API bool          llama_blobpager_is_fused(int il);
LLAMA_API ggml_tensor * llama_blobpager_remap(struct ggml_context * ctx, struct ggml_tensor * selected_experts, int il);
LLAMA_API ggml_tensor * llama_blobpager_pool(int il, int which);   // fused: 0=gate_up, 1=down; separate: 0=up, 1=gate, 2=down
LLAMA_API ggml_tensor * llama_blobpager_correction_view(struct ggml_context * ctx, int il, int64_t n_tokens);
