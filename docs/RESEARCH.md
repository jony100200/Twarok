# Research notes: what the papers say, what we measured, what Twarok does

Last updated 24 November 2026. Written for someone deciding what to build next in Twarok or its engine.

Every outside number here is the authors' own unless it says "measured here". Measured-here numbers come from
one machine: RTX 4060 Ti 16 GB, 46 GB RAM, Intel i5-6600K (4 cores), models on an NVMe mounted through ntfs-3g.
A model download ran during some 24 November runs and slowed CPU-bound settings up to five times; figures
here are from quiet-machine runs unless marked. Speeds are decode tokens per second over 40 short questions with one checkable answer each, not three repeated
prompts, which read 2 to 4 times faster.

## 1. Where Twarok stands, by model size

| Model against the machine | Example | Measured here | What decides the speed |
|---|---|---|---|
| A little larger than the card, experts fit in RAM | Ornith 1.5 35B-A3B IQ4_XS, 19.7 GB | 56 to 62 tok/s, 0.24 s to first token | Size of the GPU expert cache |
| Larger than card plus RAM | Ornith 1.5 122B IQ4_XS, 71 GB | 1.25 exact, 2.38 with cache-aware routing | Disk reads for cold experts |
| Larger than card plus RAM, many small experts | Qwen3.8-Flash-Next IQ4_XS, 94 GB | 1.97 exact, 4.86 with routing | Disk reads and cache hit rate |
| For comparison: Edge0 120B in its own engine and format | 86 GB on disk, 28 GB of experts | 24 tok/s (our earlier run) | Whole expert pool fits in RAM |

The first row is where choosing the layout matters most. The GPU expert cache itself is in upstream llama.cpp
(PR #29887, merged 2026-10-07); what Twarok adds is picking the layout and cache size from the file and the
machine. A llama.cpp launch left on automatic fit, on the same hardware and the same file, gave 30.9 tok/s; all expert
layers in RAM with a 10 GB expert cache gave 56.2 (1.8 times, and 2 GB less of the card).
`twarok run --auto-tune` chooses that layout by itself on a CUDA card (about 61 tok/s through Twarok on the same questions).

## 2. Ideas from the literature, and their status here

### Adopted

- **GPU expert cache in front of host-resident experts.** llama.cpp PR #29887 (merged 2026-10-07) serves batches
  of 32 tokens or fewer from the cache. Measured here: the cache is the whole difference on the 35B (5.8 without,
  45 to 62 with) and about 4 times on Flash-Next (0.85 to 3.4 on three prompts).
- **Cache-aware routing.** Cache-Prior, arXiv 2412.00099 (TMLR 2025): keep the top J experts exact and fill the
  rest from experts already loaded, within the top M. The paper reports the miss rate halved for a perplexity
  rise of 0.1 to 2.9% on models with 8 to 64 experts. Measured here on disk-paged models: 1.9 times on the 122B
  (one answer in 40 changed from right to wrong) and 2.5 times on Flash-Next (no answer changed). On the 35B,
  where the cache already holds most experts, it gave nothing. `twarok run --speed exact|balanced|fast` exposes
  it and the plan output states the cost.
- **Measure the device, not the process.** Not from a paper. Reads through a userspace filesystem do not appear
  in the engine process's counters, which made an earlier "0 GB warm disk reads" claim false. `twarok eval` and
  `twarok batch` now count the block device.

### Tested here and not adopted

- **Draft tokens from the model's MTP head.** Avalon reports 1.4 to 1.5 times; Edge0 documents 1.6 to 1.8 times
  with a three-token verify window. Measured here it was slower every time: 35B 34.9 against 44.5 tok/s at 83%
  acceptance; 122B 1.10 against 1.92 with routing and 0.64 against 1.25 exact. Auto-tune no longer selects it. Why it pays for Edge0 and not here is open; see section 4.
- **Static n-gram drafting.** Cascade, arXiv 2506.20675, finds it ranges from +39% to -54% depending on workload.
  Measured here: no change on the 35B (44.8 against 45.1).
- **A bounded RAM tier between the card and the disk.** Slower than the operating system's file cache on both
  large models (122B: 1.56 against 2.38 routed, 0.67 against 1.25 exact, and twice the wait for the first token).
  On Linux Twarok now leaves it off; `TWAROK_RAM_TIER=arena` restores it.
- **Page-locked RAM for uploads.** No gain on Flash-Next. The engine also reported pageable memory as pinned
  when the driver refused the allocation; that report is fixed in the engine.
- **Computing missed experts on the CPU instead of uploading them.** Fiddler, arXiv 2402.07033, and Edge0 both
  do this. Measured here on the 122B with half the misses on the CPU: 1.31 against 2.08 tok/s, first token
  13.8 against 16.9 s. The time spent bringing experts to the card fell by two thirds, but four 2015 cores
  compute 5 MB experts more slowly than that saves. A smaller share, or prompt batches only, is untried.
- **Small prompt batches** (`-b 8 -ub 8`): first token 13.0 to 11.0 s and 30% less disk traffic on the 122B,
  decode 1.96 against 2.38. One run; not a default.

### Works, not yet a default

- **Cache-aware routing for prompt batches** (our own extension of Cache-Prior: batches of up to 32 tokens are
  routed too, and tokens in one batch share experts with each other). Measured here on the 122B: first token
  16.9 to 10.1 s, decode unchanged (2.08 and 2.16), 39/40 and 40/40 right, disk traffic 157 to 106 GB. Off by
  default (`LLAMA_MOE_ROUTE_BATCH=32`) until it is checked on a second model and on harder prompts.

### Not yet tried

- **Make the expert pool fit in RAM.** The clearest lesson from Edge0 (24 tok/s here): its experts are 1.16 MB
  each and 28 GB in total, so nothing is read from disk while generating. HOBBIT, arXiv 2411.01433, loads
  rarely used experts at lower precision for at most 1% accuracy loss. For existing GGUF models the equivalent
  is a quant whose experts fit RAM, or a mixed quant that keeps hot experts at higher precision. llama.cpp
  PR #30059 reports 5.4 to 13.7 tok/s on a 122B, but with a 2-bit quant that fits in 32 GB of RAM.
- **One-pass prompt reading with look-ahead upload.** FreeToken, arXiv 2608.16157: stream layer l+1's experts
  while the card computes layer l. Their numbers need the whole model in RAM.
- **Heat-weighted eviction and one cache across layers.** PR #30059 and FreeToken (16% decode misses against
  62% for a static split). Our replay of a Flash-Next trace (`twarok route-cache-curve`) puts the ceiling for
  any eviction policy at 80.2% hits against 71.8% for LRU at an 8 GB cache, so the headroom is small there.
- **Next-layer expert prediction.** HOBBIT (96% top-1) and DALI, arXiv 2602.03495 (93% on Qwen). Useful only
  if the predicted read can overlap with compute.
- **Reading straight into a registered buffer** (Avalon: O_DIRECT, no staging copy) and **one contiguous block
  per expert on disk** (SGLang SSD expert pack; Edge0's fixed-size expert records).
- **Tail skip.** Edge0 skips a missed expert that every token in the window ranks seventh or lower; its authors
  report KL 0.003 to 0.006. It changes output.

## 3. Other engines, for a user choosing one

- Strata, Edge0, Avalon and Basalt need their own model packs or one specific model; Edge0's weights restrict
  paid use. FreeToken needs the model to fit in RAM. Colibri runs disk-bound models at 1 to 2 tok/s.
- None of them takes an ordinary GGUF of any size. That, plus planning from the file and the machine with one
  command and stating the measured cost of each speed setting, is what Twarok offers today. It is not the
  fastest engine for models far larger than memory.

## 4. Open questions

1. Why the MTP draft is slower here at 83% acceptance. The likely cause is that each drafted token runs its own
   expert lookups; Edge0 shares experts across the tokens of a verify window. Not verified.
2. How the time to bring experts to the card splits between disk reads, page faults and the copy. The stage
   timers put almost all of prompt reading there (560 s of a 47-prompt run) and almost none in waiting or
   planning; about a quarter of the bytes come from disk.
3. How much the in-kernel NTFS driver or a native filesystem changes the disk-paged numbers.
4. Whether the 122B at a quant that fits RAM is faster overall than IQ4_XS with routing, and what it costs in
   answers.

## 5. Sources

Papers: arXiv 2412.00099 (Cache-Prior), 2608.16157 (FreeToken), 2411.01433 (HOBBIT), 2602.03495 (DALI),
2402.07033 (Fiddler), 2509.23638 (PreScope), 2506.20675 (Cascade), 2410.17954 (ExpertFlow), 2401.14361
(MoE-Infinity), 2308.14352 (EdgeMoE), 2410.22134 (ProMoE), 2610.34721 (Prefetch-Steered Routing).
Code and reports: llama.cpp PRs #29887 and #30059; Edge0-AI/Edge0 (docs/HOW_IT_WORKS.md, docs/DETAILS.md, its
paper); freriadoc/Avalon; the SGLang SSD expert pack post (lmsys.org, 2026-08-29).
Measurements: `CHANGELOG.md`, entries for 23 and 24 November 2026.
