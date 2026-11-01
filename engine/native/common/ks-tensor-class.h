#pragma once

// Model-data classification -- goal doc Phase 4: "do not treat every model
// byte as identical." Pure taxonomy + a default placement-policy mapping,
// no allocator changes. Rewriting ggml's actual allocator to be class-aware
// is real, large, sensitive work (touches the memory-safety-critical core
// every backend depends on) -- deliberately NOT attempted here. What IS
// buildable and useful now: the vocabulary itself, and a default policy a
// caller can consult or override, so future allocator work has a stable
// classification to build against instead of inventing one ad hoc.

#include "ks-planner.h"

#include <cstdint>

namespace ks {

enum class tensor_class : int {
    dense_compute,        // regular weight matrices, always-active
    routed_expert,        // MoE expert weights, sparsely active
    lookup_table,         // large non-neural lookup (n-gram/phrase tables)
    kv_cache,              // attention K/V state
    recurrent_state,       // Gated DeltaNet / Kimi Delta Attention style state
    vision_encoder,        // multimodal vision tower weights
    multimodal_projector,  // vision-to-text projector
    text_encoder,           // diffusion/media text conditioning encoder
    diffusion_block,        // DiT/UNet weights
    vae,                     // image/video VAE
    video_decoder,           // video-specific decode path
    audio_component,         // TTS/ASR/audio codec weights
    temp_workspace,          // scratch/intermediate compute buffers
};

const char * tensor_class_name(tensor_class c);

// Fastest-first tier preference for a class under NO memory pressure --
// tier::vram everywhere except lookup_table (Phase 5: large sparse tables
// are meant to stay disk/mmap-resident, not fought for VRAM space) and
// temp_workspace (transient, cheapest tier that's fast enough is fine).
// This is a STARTING default, not a verdict: real placement still goes
// through plan_execution()'s tier walk under actual measured pressure --
// this only says which class should be evicted FIRST when something has to
// give, via eviction_priority() below.
tier default_preferred_tier(tensor_class c);

// Higher number = evict LATER (more expensive to lose). Ties are broken by
// class order, callers should not rely on exact values, only relative order.
// Rationale baked in per class:
//   temp_workspace   0  -- cheapest to regenerate, evict first, always
//   lookup_table     1  -- meant to live on disk anyway, cheap to re-mmap
//   routed_expert    2  -- sparse by design, a cache miss just means a
//                          slower fetch next use, not a correctness problem
//   vision_encoder,
//   multimodal_projector,
//   text_encoder,
//   video_decoder,
//   audio_component  3  -- phase-scoped (Phase 9/10/16): only needed during
//                          their own phase, safe to evict between phases
//   vae              4  -- Phase 16/AGENTS.md rule: "VAE never below FP16",
//                          evict late, never degrade its precision to save
//                          space
//   diffusion_block,
//   dense_compute    5  -- the model actually being run right now
//   kv_cache         6  -- Phase 14: exact_tiered keeps this authoritative;
//                          losing it changes correctness, not just speed
//   recurrent_state  7  -- Phase 13: MORE sensitive than normal weights,
//                          never the first thing sacrificed
int eviction_priority(tensor_class c);

} // namespace ks
