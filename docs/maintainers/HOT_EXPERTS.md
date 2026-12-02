# Hot Expert Offload (gpu-moe-hot)

An explainer for the `gpu-moe-hot` memory profile. Written for an engineer who has never used Twarok.

## The problem

Sparse Mixture-of-Experts (MoE) models are large because most of their bytes are expert weights, not dense layers. Ornith-1.5-35B-A3B Q4_K_M is a 21.7 GB file with 41 layers, 256 experts per layer and 8 active experts per token. 19.1 GB of that file is expert weights; the remaining 1.6 GB is everything else (embeddings, dense layers, output, attention projections). A single consumer GPU cannot hold all of it.

## What llama.cpp already offers

- `--n-cpu-moe N` keeps the expert tensors of the first N layers in host RAM. The CPU computes those experts for every token.
- `--moe-cache-mib C` puts a GPU cache (segmented LRU) in front of those CPU-resident experts, so repeatedly used experts are computed on the GPU instead of the CPU.

## What Twarok adds

Twarok plans the offload from GGUF tensor headers only. It never loads weights. The relevant functions are in `src/memory_profile.rs`:

- `plan_hot_experts` picks the fewest leading layers for the CPU such that the remaining weights plus a GPU expert cache plus an f16 KV estimate plus a 2 GiB reserve fit the GPU's reported free VRAM.
- `kv_estimate_mib` estimates the f16 KV cache from attention geometry: `layers × context × kv_heads × (key + value) × 2 bytes`. Hybrid or sliding-window models need less; this over-estimates on purpose.
- `prepare_hot` assembles the preflight receipt and the launch arguments.
- `src/gguf.rs` `TensorSummary` sums expert bytes per layer from tensor headers and counts the distinct layers that carry routed-expert tensors (`blk.N.ffn_{up,down,gate}_exps`).

The planner works from a few constants, all in `src/memory_profile.rs`:

- `HOT_GPU_RESERVE_MIB` = 2048. Room for compute buffers, the driver and allocator fragmentation beyond weights, KV and cache.
- `HOT_CACHE_FRACTION_PERCENT` = 80. The GPU cache is sized at 80 % of the host-resident expert bytes.
- `HOT_CACHE_STEP_MIB` = 256. The cache size is rounded down to this step.
- `HOT_CACHE_MIN_MIB` = 256. A cache smaller than this is not worth having.
- `HOT_KV_FALLBACK_MIB` = 2048. Used when the GGUF lacks attention geometry.

**Why the fewest layers, and why all spare VRAM becomes cache.** Decode speed on this path tracks how many expert bytes are resident in VRAM, whether as static layers or as cache. Measured on an Arc Pro B60 (doc 18, TW-BIG-013b/c/d): 6 host layers with a 1 GiB cache keep 17.3 GB of experts resident and decode at 57 tok/s; 8 host layers with a 3 GiB cache keep 18.5 GB resident and decode at 67; a 3.5 GiB cache is no faster than 3 GiB. So the planner takes the fewest host layers that fit, gives the cache every spare MiB, and caps the cache at 80 % of the host-resident expert bytes (beyond which the measurement shows no gain). If the cap would leave VRAM unused, one more layer stays resident instead.

## Worked example

Ornith-1.5-35B-A3B Q4_K_M on an Arc Pro B60 at 8k context. KV estimate:

```
41 layers × 8192 tokens × 2 kv_heads × (256 + 256) × 2 bytes = 656 MiB
```

Expert bytes per layer: 19,098 MiB / 41 = 466 MiB.

| Scenario | Free VRAM | N (CPU layers) | C (cache MiB) | GPU weights | KV | Reserve | Total | Fits? |
|---|---|---|---|---|---|---|---|---|
| 24 GB GPU | 23,613 MiB | 0 | 0 | 20,697 MiB | 656 MiB | 2,048 MiB | 23,401 MiB | Yes (≤ 23,613) |
| 20 GB GPU | 19,894 MiB | 9 | 512 MiB | 16,503 MiB | 656 MiB | 2,048 MiB | 19,719 MiB | Yes (≤ 19,894) |

For the 24 GB case the planner tries N = 0 first: 20,697 + 656 + 2,048 = 23,401 ≤ 23,613, so it fits and no layers move to the CPU. The cache is 0 because there are no CPU-resident experts to cache.

For the 20 GB case N = 0 does not fit (23,401 > 19,894). The planner increases N one layer at a time. At N = 9 the GPU weights drop to 20,697 − 9 × 466 = 16,503 MiB, leaving 19,894 − 16,503 − 656 − 2,048 = 687 MiB spare; 80 % of the 4,194 MiB of host experts would be 3,355 MiB, so the cap does not bind and the cache takes the spare, rounded down to 512 MiB. At N = 8 the spare would be 221 MiB, below the 256 MiB minimum, so 9 is the fewest. Resident expert bytes: 32 static layers (14,912 MiB) + 512 MiB cache = 15.4 GB of the 19.1 GB. (Arithmetic from header sizes; the 20 GB case has not been run.)

The planner also refuses when even all expert layers on the CPU do not fit. On a 4 GB GPU it returns no plan at all.

## Measured so far

On an Arc Pro B60 (24 GB) with the model loaded from a fast drive using direct I/O, Ornith-1.5-35B-A3B fits entirely: **85 tok/s** decode on our engine and **84.7 tok/s** on stock llama.cpp with `--fit` (doc 18, TW-BIG-013 and window 2). When the model fits, there is nothing to cache and we equal stock, as expected. The planner computed N = 0 for this card before the run, and the run agreed.

With 8 layers forced to the CPU (the case of a smaller card), `--n-cpu-moe 8 --moe-cache-mib 3072 --flash-attn on -b 2048 -ub 2048` gave 63–67 tok/s versus 52.5 for the best stock configuration at the same placement, with greedy output byte-identical to the cache-off run. A 3.5 GiB cache gave the same speed as 3 GiB; 6 layers with a 1 GiB cache gave 57. Runs on 16, 8 and 4 GB-class placements are in doc 18 as they complete.

## Preflight receipt

`prepare_hot` emits a JSON receipt with these fields (among others): `planned_cpu_expert_layers`, `planned_host_expert_mib`, `native_moe_cache_budget_mib`, `planned_gpu_weight_mib`, `planned_gpu_total_mib`, `kv_estimate_mib`, `kv_estimate_source`, `expert_layer_mib`, `expert_layers`, `expert_mib_from_headers`, `weight_mib_from_headers`, `gpu_reported_free_mib`, `context_size`, `moe_expert_count`, `moe_experts_per_token`, `gpu_reserve_mib`, `cache_fraction_percent`, `physical_available_mib_before_launch`, `commit_headroom_mib_before_launch`.

**Not attested:** the native engine owns allocation, replacement and execution. Cache hit rate, speed and correctness are measured separately. `gpu_allocations_attested` is `false`.

## Limits

- Direct-I/O loading commits the whole file as private memory while streaming to the GPU (measured ~29 GB private for the 21.7 GB file).
- mmap loading uses page cache instead but thrashed on a busy desktop loading from a slow drive.