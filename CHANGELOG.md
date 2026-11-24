# Twarok changelog

Twarok remains in **private development**. This is a concise record of verified code changes, not a list of released versions or a claim of benchmarked speedups. Detailed engineering receipts and unpublished blog drafts are maintained separately.

## Unreleased — 23 November 2026

### Measurement fixes, speed setting and cache-curve tool (branch `twarok/linux-dev`)

- **Correction to the entry below.** The "0.000 GB warm disk reads" figure (and the 22 November "0.02 GB") came from the engine process's own read counter. On a model stored on a userspace filesystem (FUSE, for example NTFS through ntfs-3g) the filesystem helper does the device reads, so that counter shows almost nothing. Counted on the block device, the same 122B settings read 3.9–14.6 GB per warm prompt in a recorded run (4.55 / 2.28 / 0.53 tok/s, +4.3 GB swap). The "direct pinned" allocation was also not pinned on that machine: the CUDA backend caps pinned host memory at 10 % of RAM and silently returns pageable memory above it. Treat the 3.40 tok/s figure as an ordinary run of the unpinned path.
- `twarok eval` and `twarok batch` now also count reads on the block device that holds the model (`/proc/diskstats`), report both counters in a `disk_reads` block, say when the process counter is unreliable, and use the device counter for `physical_disk_read_bytes_delta` in that case.
- New `twarok route-cache-curve`: replays an engine routing trace (`LLAMA_MOE_TRACE`) against a list of cache sizes for one cache shared by all layers. Reports the hit rate of LRU, of a fixed hottest set and of the best possible eviction policy, how concentrated expert use is, and miss bytes per token. CPU only, no model or GPU.
- New `twarok run --speed exact|balanced|fast`. `exact` follows the model's expert choices. `balanced` (top 4 exact, fill from loaded experts within the top 32) and `fast` (top 2 exact, within the top 16) use the engine's cache-aware routing. `--auto-tune` now picks `balanced` where it used to pick 2/16 without saying so, prints the choice, and `--moe-cache-route-j 0` now really turns routing off.
- Measured on Linux (RTX 4060 Ti 16 GB, 46 GB RAM, Qwen3.8-Flash-Next UD-IQ4_XS, 93.7 GB, 8 GB GPU expert cache, no RAM tier), 40 short questions with one checkable answer each: exact 39/40 at 1.97 tok/s overall; top-2/16 39/40 at 3.47 tok/s (38 of 40 answers identical to exact); top-4/32 39/40 at 4.86 tok/s (39 identical); top-6/32 39/40 at 3.67 tok/s. On three repeated warm prompts the same settings gave 2.5–4.5 tok/s exact and 6–16 tok/s with cache-aware routing. Every arm with a host RAM tier (8, 12 or 26 GB, pinned or not) was slower than the same arm without it on this machine.
- Verified: 195 Rust unit tests pass (`cargo test --lib`), including new tests for the device counter, the cache curve (hand-worked LRU and best-possible cases) and the speed setting. Not measured: quality on long or hard tasks under cache-aware routing; any machine other than this one.

### Native engine pin `996d6c3a6`: SenseNova Loop in the pinned engine (24 November)

- The SenseNova Loop branch is merged into `ks/tier2-ram-pread-store` (a fast-forward) and Twarok's engine source is locked to and imported from `996d6c3a6`. The imported tree grows from 3,744 to 3,750 files; the three tests that pin that count are updated. The "not done" line in the entry below about merging and re-pinning is now done.
- The measurements in the entry below were taken with exactly this commit built on the Linux box (SenseNova-Loop-9B 37/40 at 22.5 tok/s; Ornith 35B 37/40 at 58.7 tok/s). 204 unit tests pass. Image input checked with the same commit built with multimodal support and the model's mmproj file: three questions about a 1280-pixel-wide terminal screenshot (a number in a table, two memory values, a function name) were all answered correctly, 5 to 7 s each for about 920 prompt tokens, 8.4 GB of the card with the image encoder loaded. Still not done: a build of this commit on Windows; Twarok does not pass an mmproj file itself.

### SenseNova Loop support ported to the KS engine (24 November)

- KS_llama.cpp branch `ks/sensenova-loop` (commit `996d6c3a6`, on the fork, not merged into the pinned branch): the two OpenSenseNova commits that add the `sensenova_loop` architecture and its MTP head, plus the community fused-Sinkhorn commit. They applied with six hunks placed by hand.
- Measured with that build on the RTX 4060 Ti 16 GB, 40 questions: SenseNova-Loop-9B Q5_K_M 37/40 at 22.5 tok/s, 0.35 s to first token, 6.6 GB of the card, all 40 answers identical to the OpenSenseNova build with the same fix; Q4_K_M 36/40 at 25.3 tok/s, 5.9 GB. Regression check on the same build: Ornith 35B with a 12 GB expert cache 37/40 at 58.7 tok/s, as before.
- `twarok run --auto-tune --plan-only` with that engine plans the model as dense with every layer on the card.
- MTP draft on this model, which sits entirely on the card: 37/40 at 17.5 tok/s against 22.5 without it (83% acceptance on the last request). That is the fourth model on which the draft was slower, and the first that is neither a mixture of experts nor paged, so the default of not selecting it automatically stays as it is.
- Not done: merging the branch into `ks/tier2-ram-pread-store` and moving Twarok's engine pin to it; image input (the mmproj file is downloaded, the build had multimodal support switched off).

### SenseNova-Loop-9B measured, with and without the fused routing fix (24 November)

- SenseNova-Loop-9B Q5_K_M (official release, 6.7 GB) on the RTX 4060 Ti 16 GB in OpenSenseNova/llama.cpp at 24ea7bb7, 40 questions: 37/40 at 2.5 tok/s, 1.46 s to first token. With the community fused-Sinkhorn fix (yudhanjaya/llama.cpp `sensenova-mhc-fused`, reviewed line by line before building): 37/40 at 22.5 tok/s, 0.28 s, every answer identical. Keeping the router on the card as well: 22.8 tok/s, 39 of 40 answers identical.
- Twarok cannot plan this model yet: neither the pinned engine nor stock llama.cpp knows the `sensenova_loop` architecture. A port of the three commits onto a KS_llama.cpp branch (`ks/sensenova-loop`) applies with six hand-placed hunks and is being built; it is not pinned or measured.
- The dropped item: the faster NTFS driver for the model drive. The in-kernel driver rejected 13 file records on that volume on 23 November; the owner chose to leave the drive as it is.

### Native engine pin `51e461a04` (24 November)

- Engine source moved to KS_llama.cpp `51e461a04`, which adds the two switches used in the trials below: `--moe-heat-file` seeding the GPU expert cache without a Tier-2 RAM arena, and `LLAMA_MOE_KEEP_FILE` for pruning trials. Neither is used by Twarok's default plans. Source import only; the build that produced the measurements is the same commit built on the Linux box.

### Correction: the swap growth on models larger than memory was the server's prompt cache (24 November)

- Earlier entries say swap use grew by 6 to 9 GB in every run of a model larger than memory and that no setting avoided it. The cause was the engine server's in-RAM prompt cache (`--cache-ram`, 8 GB by default), which the hand-launched test runs left on. With `--cache-ram 0`, same machine and questions, routing top-4/32 with prompt routing: 122B IQ3_XXS 38/40 at 7.79 tok/s, 2.5 s to first token, 8.5 GB read from disk, swap +0.3 GB (with the cache on: 5.01 tok/s, 4.7 s, 24 GB, +5.9 GB); 122B IQ4_XS 40/40 at 3.31 tok/s, 6.1 s, 61 GB, swap +0.4 GB (with it on: 2.16 tok/s, 10.1 s, 106 GB, +6.2 GB).
- `twarok run` already passes `--cache-ram 0` when a model's experts exceed RAM, so runs through Twarok were not affected; this explains why its end-to-end run of the IQ3_XXS quant was faster than the hand-launched one. The hand-launched figures for the 122B and Flash-Next in the entries below are therefore lower than what Twarok delivers, though each comparison within them was made under the same condition.
- Re-measured with the prompt cache off: Flash-Next UD-IQ4_XS, routing top-4/32 with prompt routing, 39/40 at 4.84 tok/s, 3.6 s to first token, swap +1.0 GB (4.14 tok/s and 4.1 s with the cache on). The 20 GB Tier-2 RAM arena on the 122B IQ4_XS: 39/40 at 1.72 tok/s, 17.6 s to first token, 212 GB read from disk, against 40/40 at 3.31 tok/s, 6.1 s and 61 GB without the arena. So leaving the arena off on Linux holds under the corrected conditions.
- Not re-measured with the prompt cache off: the pruning trial and the MTP comparison on the 122B (the draft was also slower on a fully resident model, see the SenseNova entry above).

### Prompt routing confirmed on a second model; rank-weighted keep lists (24 November)

- Prompt-batch routing, which Twarok now switches on together with cache-aware routing, was measured on a second model family: Qwen3.8-Flash-Next UD-IQ4_XS (93.7 GB, 512 experts per layer), 8 GB GPU expert cache, routing top-4/32, same 40 questions. Without it 39/40 at 3.36 tok/s, 7.9 s to first token, 57.9 GB read from disk; with it 39/40 at 4.14 tok/s, 4.1 s, 26.9 GB. Prompt-batch cache misses fell from 115,568 to 30,393. With the two 122B quants that makes three measurements in the same direction, so the default stays.
- `twarok expert-keep --weigh-by-rank` scores an expert by its place in each token's routing order instead of counting uses. On the 122B at 50% kept it covers 90.1% of calibration uses against 87.7% and scored 38/40 at 4.07 tok/s, against 37/40 at 3.93 for the plain count and 40/40 at 2.16 with all experts. Better, still short of the unpruned model and of the IQ3_XXS quant (38/40 at 5.01).
- Verified: 204 unit tests pass (one file-lock test failed once under disk load and passed on three reruns; it predates this work). Each trial is one run on 40 easy questions.

### Expert pruning trial without rewriting the model: `twarok expert-keep` (24 November)

- New `twarok expert-keep --trace T --experts N --expert-used K --keep-fraction F --out FILE`: reads an engine routing trace and writes, per layer, the most used experts up to a fraction of the layer, with the share of trace uses the kept set covers and the size of the kept pool. Tests cover ranking, ties, the floor at experts-per-token and bad input.
- Engine (KS_llama.cpp branch `ks/tier2-ram-pread-store`, after the pin): `LLAMA_MOE_KEEP_FILE=FILE` makes cache-aware routing choose only from that list for batches of up to 32 tokens, so the other experts are never read. No model file changes; it exists to measure pruning before paying for a rewrite.
- Measured on Ornith-1.5-122B IQ4_XS (256 experts per layer, 8 per token, 53.6 GB of experts), keep lists from an exact-routing trace of 40 calibration prompts, scored on 40 different questions, routing top-4/32 with prompt routing: all experts 40/40 at 2.16 tok/s, 10.1 s to first token; most used 50% (kept set covers 87.7% of calibration uses) 37/40 at 3.93 tok/s, 7.9 s; most used 35% (78.1%) 35/40 at 5.46 tok/s, 6.9 s. The same model at IQ3_XXS with all experts: 38/40 at 5.01 tok/s, 4.7 s.
- Reading: choosing experts by use count alone loses answers quickly, including plain facts, and a smaller quant of the whole model did better on both speed and score here. A criterion that also weighs how strongly an expert fires (REAP, arXiv 2510.13999) is untested. With half the experts allowed the run still read 68 GB from the disk; why the kept pool did not stay in memory is not yet explained.
- Verified: 203 unit tests pass. The trial numbers are one run each on 40 easy questions.

### Cache seeding at start, and how the agents lay out their prompts (24 November)

- Engine (KS_llama.cpp branch `ks/tier2-ram-pread-store`, one commit after the pin): `--moe-heat-file` now also seeds the GPU expert cache when there is no Tier-2 RAM arena; before, the saved heat was only used with the arena on. Measured on the 54 GB 122B: it moves waiting from the first requests into loading (cold: 36 s load and 14.8 s first request against 23 s and 18.5 s; warm: about 15% sooner to first token) with little net gain, so Twarok does not pass a heat file by default. An earlier run that appeared to show a large gain was discarded: the seeding call had not executed, and run order explained the difference.
- The eviction policy recommended by the research sweep (ClassLRU, upstream PR #31233) is already in the pinned engine.
- Read-only check of the studio's two agents against the prompt-cache measurements: one builds its system message from fixed text and reuses its prefix across requests; the other adds per-task text after the first 150 to 900 characters, so it reuses the prefix only within a task. Neither pins a slot. Recorded for those projects; nothing changed here.

### Prompt-batch routing switched on with cache-aware routing; engine pin `09c9e5fe5` (24 November)

- Native engine source moved to KS_llama.cpp `09c9e5fe5`: Tier-2 RAM reports honestly when it is not page-locked, cache-aware routing can also cover prompt batches of up to 32 tokens (`LLAMA_MOE_ROUTE_BATCH`), and `LLAMA_MOE_TIMING=1` logs where cache lookups spend their time. The import is source only; the build used for the measurements below is the same commit built on the Linux box.
- When cache-aware routing is in effect (`--speed balanced|fast`, explicit route flags, or the auto-tune default for disk-paged models), Twarok now starts the engine with `LLAMA_MOE_ROUTE_BATCH=32`. A value already set in the environment wins; `LLAMA_MOE_ROUTE_BATCH=8` keeps prompt batches on exact routing. The plan output says so.
- Why: on the 122B, routing prompt batches cut the wait for the first token from 16.9 s to 10.1 s at IQ4_XS (40/40 against 39/40) and from 6.6 s to 4.7 s at IQ3_XXS (38/40 both ways), with decode speed unchanged or slightly higher.
- Verified: 200 unit tests pass; the engine process started by `twarok run --auto-tune` carries the variable; on the 54 GB quant that run planned 49 host layers, a 6.9 GB cache, mapped loading and routing by itself and answered three prompts at 7.3, 6.8 and 5.7 tok/s with 2.4 to 4.8 s to first token. Not measured: prompt routing on a second model family, or on prompts longer than 32 tokens (which bypass the cache and are unaffected).

### A smaller quant of a model larger than memory: measured (24 November)

- Ornith-1.5-122B at IQ3_XXS (54.3 GB in 31 files) against IQ4_XS (71.2 GB), same machine (RTX 4060 Ti 16 GB, 46 GB RAM), same 5.5 GB GPU expert cache, same 40 questions. IQ3_XXS: exact routing 38/40 at 2.73 tok/s, 6.9 s to first token; routing top-4/32 38/40 at 4.80 tok/s, 6.6 s; with prompt-batch routing as well 38/40 at 5.01 tok/s, 4.7 s. IQ4_XS: exact 39/40 at 1.25 tok/s, 14.0 s; routed 39/40 at 2.08 tok/s, 16.9 s; with prompt-batch routing 40/40 at 2.16 tok/s, 10.1 s.
- Disk traffic over the 40 questions fell from 106 to 157 GB to 24 to 37 GB. The smaller build is still not disk-free on this machine (system swap use grew by 6 to 9 GB in each run), because 54 GB does not fit beside everything else in 46 GB.
- So on this machine the smaller quant is about 2.2 times faster and reaches the first token about three times sooner, for one or two fewer right answers out of 40 on an easy set. Harder prompts were not measured, so the quality cost may be larger than this shows.
- No Twarok code changed. The plan output already names the largest quant that would keep decode off the disk; this is the first measurement of what following that advice buys.

### Agent traffic on a model with an expert cache: measured (24 November)

- Live agent service (Ornith-1.5-35B-A3B IQ4_XS, all expert layers in RAM, 10 GB GPU expert cache, 16k context, 2 slots, RTX 4060 Ti 16 GB). A 2,900-token system prompt followed by short questions: the first request waited 12.3 s for its first token; the next eight with the same system prompt waited 0.30 s on average (2,874 prompt tokens taken from the slot's cache, 33 evaluated). With a different first line in each system prompt, so the prefix could not be reused, each request waited 6.1 s.
- One client against two, both slots warmed, eight answers of about 90 tokens, run twice: one client 63.3 and 63.2 tok/s in total; two clients 90.3 and 89.8 tok/s in total (1.43 times), first token 0.22 s against 0.27 s. The expert cache hit rate over the session was 99.6% while generating, so two slots did not push each other's experts out on this model.
- Consequences for callers: keep anything that changes per request (time, session id, task) after the fixed part of the prompt, and send two requests at once when there is work for two. No Twarok code changed for this; it is recorded so the numbers can be quoted and rechecked.
- Not measured: more than two slots, long contexts near the 16k limit, or models that page from disk, where a second slot may compete for the expert cache.

### Gateway `/health`, mapped loading for the cache-first plan (24 November)

- The gateway now answers `/health` (200 only when the engine behind it answers), as clients written for llama.cpp-style servers expect; it returned 404 before. `/twarok/v1/ready` is unchanged.
- On Linux, when the plan keeps every expert layer in host RAM and they fit there, the model is memory-mapped instead of loaded with direct I/O. Measured through `twarok run` on the 19.7 GB model with the file cached: ready in 30 s against 58 to 140 s, same decode speed.
- `docs/RESEARCH.md` now states that the GPU expert cache itself is upstream llama.cpp (PR #29887); Twarok's part is choosing the layout and cache size.
- Verified: 199 unit tests pass; `/health` returned 200 and three prompts ran end to end. Not measured: mapped loading with a cold file cache, or on Windows (unchanged there).

### Prompt reading on disk-paged models: clean measurements (24 November)

- Ornith-1.5-122B IQ4_XS (71 GB), 5.5 GB GPU expert cache, routing top-4/32, same 40 questions, nothing else running, engine build with stage timers (`LLAMA_MOE_TIMING=1`). Baseline: 39/40, 2.08 tok/s, 16.9 s to first token, 157 GB read from the NVMe. Routing prompt batches of up to 32 tokens as well (`LLAMA_MOE_ROUTE_BATCH=32`, tokens of a batch also share experts with each other): 40/40, 2.16 tok/s, 10.1 s to first token, 106 GB. Half the misses computed on the CPU (`--moe-cache-cpu-share 0.5`): 38/40, 1.31 tok/s, 13.8 s.
- Where prompt reading spends its time, from the timers: bringing missed experts to the card (page faults, disk reads and the copy) took 560 s over the baseline run and 203 s with prompt routing; waiting for the card and choosing slots took under 1 s in total. Prompt misses fell from 125,418 to 67,515.
- The same baseline settings gave 2.38 tok/s and 13.0 s the day before, so one run of this model varies by 15 to 20%.
- These engine switches are in KS_llama.cpp after the pinned commit and are off by default; Twarok does not set them yet. The earlier versions of the prompt-routing and CPU-share runs were taken during a download and are withdrawn.

### Models a little larger than the card: GPU expert cache measurements (24 November)

- **Correction.** The first version of this entry gave 5.2 tok/s for the stock build and 5.4 for some other rows. A model download was writing to the same drive through ntfs-3g during those runs and took CPU time from them. Everything below was re-measured with nothing else running; the earlier figures are withdrawn.
- Ornith-1.5-35B-A3B Ojon IQ4_XS (19.7 GB) on the RTX 4060 Ti 16 GB, 46 GB RAM, same 40 questions, engine `ff704847a`. In the agent service's shape (16k context, 2 slots): stock llama.cpp build with automatic fit 38/40 at 30.9 tok/s, 0.45 s to first token, 14.8 GB of the card; KS engine with all expert layers in RAM (`--cpu-moe`) and a 10 GB GPU expert cache 37/40 at 56.2 tok/s, 0.24 s, 12.9 GB. That is 1.8 times. The agent service on this box now runs the second setting.
- Same engine, 8k context, 1 slot: 12 GB cache 37/40 at 61.7 tok/s; 18 host layers + 2 GB cache 44.5; 13 host layers + 512 MiB cache 37.1; 18 host layers with no cache 5.8. No disk reads after load, no swap.
- The MTP draft was slower on this model (34.9 against 44.5 tok/s at 83% acceptance). Measured during the download and not repeated: the n-gram draft changed nothing, and cache-aware routing gave no gain once the cache held most experts.
- Fix: the fit estimate counted experts that fit in free RAM as absent, so a 16 GB expert pool on a 46 GB machine was reported as streamed from disk. They now count as resident. Test added.
- `twarok run` on a CUDA device now plans cache-first: every expert layer in host RAM and all spare VRAM as expert cache (up to 80% of the experts). Engine-level comparison on a quiet machine: 61.7 tok/s (all layers, 12 GB cache) against 37.1 (the previous plan's 13 host layers and 512 MiB cache), both 37/40. Through `twarok run --auto-tune`, measured while the download was running: 60.9 against 38.6. Cost: the load took 58 to 140 s against 32 s. Other backends keep the previous plan, which is what was measured on them; `TWAROK_HOT_PLAN=static|cache-first` overrides.
- `--auto-tune` and `twarok calibrate` no longer pick the MTP draft head at all (slower in every measurement here, and its extra context did not fit beside the larger cache: the engine failed to start with it). `--spec-type draft-mtp` still turns it on.
- New `docs/RESEARCH.md`: the papers and engines studied, what was measured here against each idea, and which are adopted, rejected or untried.
- Verified: 199 unit tests pass. Not measured: the cache-first plan on Windows or on a second NVIDIA card.

### Planner defaults from the 122B and 94 GB measurements (branch `twarok/linux-dev`)

- Measured on Linux (RTX 4060 Ti 16 GB, 46 GB RAM, Ornith-1.5-122B IQ4_XS, 71 GB, 5.5 GB GPU expert cache), the same 40 questions: exact routing 39/40 at 1.25 tok/s, 14 s to first token; top-2/16 38/40 at 1.92; top-4/32 38/40 at 2.38, 13 s. With a 20 GB Tier-2 RAM arena: top-4/32 38/40 at 1.56 tok/s, 25 s to first token; exact 39/40 at 0.67. With the MTP draft head: top-2/16 1.10 tok/s (1.92 without), exact 0.64 (1.25 without).
- Cache-aware routing is not free on this model: one of 40 answers changed from right to wrong in every routed run. The plan line now says so; `--speed exact` turns routing off.
- On Linux, a model whose experts exceed RAM is now served from the OS file cache over the mapped file, without `--moe-ram-mib`; the arena was slower on both large models measured. `TWAROK_RAM_TIER=arena` restores the arena, `TWAROK_RAM_TIER=page-cache` selects the file cache on other systems, where the default is unchanged because it was not re-measured there. Cost seen with the file cache: system swap use grew by about 8 GB over a 47-prompt run; with the arena it grew by 0.3–2 GB.
- `--auto-tune` and `twarok calibrate` no longer pick the MTP draft head when experts page from disk (they keep `ngram-mod`), and `calibrate` recommends the same top-4/32 routing as `--speed balanced`.
- Prompt reading is the largest cost on these models: on the 122B run about 8% of expert lookups hit the GPU cache while reading prompts, against 49–74% while generating, and prompt reading uploaded more bytes than generation. A prompt batch of 8 (`-b 8 -ub 8`) cut time to first token from 13.0 s to 11.0 s and disk reads by 30%, with generation at 1.96 tok/s against 2.38; not adopted as a default from one run.
- Engine (KS_llama.cpp branch `ks/tier2-ram-pread-store`, not yet pinned here): Tier-2 RAM now checks that each buffer really is page-locked and logs "Tier-2 RAM was NOT pinned" and falls back when the backend refuses, instead of reporting pageable memory as pinned. Seen working on the 122B with `LLAMA_MOE_RAM_PIN=1` and the default pinned budget.
- Verified: 197 Rust unit tests pass; `twarok run --plan-only --auto-tune --memory-profile gpu-moe-hot` on the 122B prints the file-cache, no-MTP and routing lines. Not measured: the new plan end to end through `twarok run` (the arms were run on the engine directly with equivalent flags), Windows, long or hard prompts.

### Native engine pin `ff704847a`: Direct Pinned Tier-2 RAM DMA & Packed 64 MiB Staging

- Updated `engine/native` to KS `ff704847ab1dc296d9c7f455e5ecd9e60edaecf5`: added opt-in direct zero-copy pinned Tier-2 RAM allocation (`LLAMA_MOE_RAM_PIN=1`), 2 MiB Transparent HugePages (`MADV_HUGEPAGE`) fallback, and sub-allocated packing inside the 64 MiB pinned staging ring to eliminate per-tensor synchronization stalls.
- Verified on Linux (RTX 4060 Ti 16 GB, 46 GB RAM, 122B Q4 MoE 71.2 GB GGUF, `5.5 GB` Tier-1 VRAM + `26 GB` Tier-2 RAM + `CACHE_ROUTE J=2 M=16` + `draft-mtp`): **`3.40 tok/s`** peak / **`2.36–2.49 tok/s`** sustained decode (~3× original baseline), **`0.000 GB`** warm disk reads, valid JSON tool calls.

## Unreleased — 22 November 2026

### Pure-Rust CLI upgrades (`calibrate`, `connect`, `batch`, `--auto-tune`) & native engine pin `18ebb9ef7`

- Added pure-Rust subcommands: `twarok calibrate` (read-only storage speed probe, FUSE/NTFS penalty detector, VRAM+RAM fit estimator, safe flag advisor), `twarok connect` (local config generator for Claude Code, Codex, OpenCode, and Zed plus live `--check` chat + tool-call verification), and `twarok batch` (concurrent JSONL prompt coalescer with I/O accounting).
- Updated `engine/native` to KS `18ebb9ef7c33b119d0b83105f82bb1acd5d93574`: adaptive OS page-cache guard (`POSIX_FADV_DONTNEED` only under memory pressure, always on during prewarm), opt-in cache-aware expert routing (`--moe-cache-route-j` / `--moe-cache-route-m`, off by default for bit-exact upstream parity), MTP-compatible heat prewarming, and CPU-miss parallel prefetch.
- Verified on Linux (RTX 4060 Ti 16 GB, 46 GB RAM, 122B Q4 MoE 71.2 GB GGUF): baseline `0.96–1.23 tok/s` (`6.0–11.7 GB` disk read, `823 MiB` swap) -> `CACHE_ROUTE J=2 M=16` **`1.73–2.38 tok/s`** (**`0.02 GB`** disk read, **`0 MiB`** swap, valid JSON tool call); native `draft-mtp` achieved 71–86% draft acceptance.
- Verified: CUDA native engine built from `engine/native`, 187 Rust unit tests pass (`0` failed), and `twarok repository-privacy --history` passes.

## Unreleased — 18 November 2026

### Native engine: pin moved to KS `bcdb6f106` (upstream llama.cpp v1.0.0)

- `engine/native` now mirrors KS `bcdb6f1062c6dce6a85a717c10d86ffa0552b476`, the KS fork merged with upstream **v1.0.0** (b12359): 3,744 files, up from 3,517. The two privacy overrides are unchanged. Three inherited upstream fixture lines were reviewed and recorded for the import audit, and the pinned `tools/ui/.npmrc` hash follows upstream's new file (no registry URL or credentials).
- Upstream now ships its own Windows unbuffered model load and a CPU path for MoE cache misses. The KS direct I/O is replaced by upstream's, with the zero-filled tail on a read past EOF kept. The routing trace, batched prefetch, bank cap and blob pager are kept beside upstream's code.
- Verified: source digest and 1:1 inventory pass, 70 script tests and 206 Rust tests pass. A Vulkan build of the same fork commit passes the KS tests and `test-llama-archs` (kolibri1, flint, qwen3moe) on the Arc Pro B60; a SYCL check build without oneDNN passes `test-llama-archs` qwen3moe on the same card.
- Not measured: tokens/s, RAM or output quality against the previous pin, any real GGUF load, CUDA and CPU builds, and a SYCL build with oneDNN. The engine has not been built from `engine/native` itself.

## Previous unreleased work — 9 November 2026

### Default host RAM cap for hot plans on Windows

- On Windows, a `gpu-moe-hot` plan (expert layers kept in host RAM) now runs the engine under a working-set cap by default: 4096 MiB, or available host RAM minus the floor when that is smaller, never below the floor plus 1 GiB. When the host is too small even for that, the previous ssd-vram-tiered fallback still applies. `--host-ram-cap-mib N` overrides the value and `--host-ram-cap-mib 0` turns the cap off. The plan output records the chosen cap and why.
- Basis (receipts, B60, IQ4_XS, 12 host layers, 4 GiB GPU expert cache, 3x3 greedy): uncapped 50.8 tok/s at a 15.5 GB working set with 1.3 GB system RAM free; 4 GiB cap 51.7 tok/s with 13.3 GB free; 512 MiB cap 47.2 tok/s; under a 12 GB RAM hog a 2 GiB cap held 47.7 tok/s with the pages coming back from the SSD. Expert-cache hit rate 97 % in every arm. Measured on this desktop only.

### Opt-in host RAM cap for the owned engine process (`twarok run --host-ram-cap-mib`)

- `twarok run` accepts `--host-ram-cap-mib N`: after the engine child is placed in the existing kill-on-close Job Object, Twarok sets a hard working-set maximum on that process (`SetProcessWorkingSetSizeEx`, hard-max enabled, soft minimum one sixteenth of the cap, never under 16 MiB). Pages above the cap are trimmed and page back in from the model file on demand, so VRAM and the SSD carry the weights on a RAM-scarce desktop. Off unless requested; caps below the RAM floor plus 1 GiB are refused; a cap the OS refuses fails the launch instead of running uncapped. Windows only; other OSes record "not enforced" in the plan.
- Verified model-free: 204 tests pass, including a behavioural Windows test where a child touching 300 MB stays at or under 64 MiB resident while its uncapped twin sits above 200 MiB. Not measured: engine tokens/s under a cap (that sweep is the next receipt).

## Previous unreleased work — 7 November 2026

### Windows CPU public-alpha focus and user-facing serving acceptance (R3E19)

- Confirmed the exact SHA-256-pinned R3E16 app-local Windows CPU ZIP also runs through the user-facing `twarok run` command. It loaded the existing small Qwen GGUF on CPU, served `/v1/models`, and returned a nonempty `/v1/chat/completions` answer with `finish_reason=stop` (thinking disabled, 128-token cap); both temporary owned ports were released. `run --plan-only` and `doctor --json` passed on the extracted bundle without loading weights. This confirms a narrow developer-Windows model-to-API path, not clean-machine portability or speedups.
- Added a CPU-only quickstart and release limitations; corrected README language that suggested GPU/Linux packages and the repository's source were already publicly available. Existing historical GPU/MoE benchmarks are explicitly identified as research results, not release acceptance for the CPU archive. Clean Windows is a documented experimental-alpha risk, not a reason to conflate CPU and GPU release scopes.
- Public visibility, source integration into `main`, final tag-to-ZIP provenance, privacy review, and actual published asset readback remain separate release actions.

## Previous unreleased work — 6 November 2026

### Offline clean-Windows acceptance harness (R3E18)

- Added PowerShell 5.1 `windows_cpu_alpha_acceptance.ps1`: verify ZIP SHA-256 before extraction, target x64/AVX2 support, bundled release manifest and Windows PE runtime imports, then run model-free bootstrap or one explicitly opted-in CPU GGUF first-token check. Redacted JSON receipt and fail-closed behavior require no installed Rust/Python.
- Added `new_windows_sandbox_acceptance.ps1`: stage a verified ZIP and create an offline Windows Sandbox `.wsb` using read-only inputs and optional GGUF mapping, separate receipt mapping, disabled network/vGPU/clipboard, and bounded guest RAM. On the development machine, model-free acceptance and both negative safety tests passed; generated XML parsed. Sandbox feature was unavailable to launch without administrator setup, so **no clean-guest result is claimed**.

### App-local Windows CPU ZIP: real GGUF first token (R3E17)

- The exact R3E16 app-local Windows AVX2 CPU ZIP, including the four explicitly bundled MSVC/OpenMP runtime DLLs, passed `release-first-run --execute-model --backend cpu --gpu-layers 0` with an existing 1.27 GB GGUF. The strict receipt reported `first_token_verified: true`, correct/matching direct-and-gateway arithmetic outputs, and owned-process cleanup (10.968 seconds total). Archive SHA-256 and static PE imports were independently checked before launch; zero direct MSVC/OpenMP runtime imports remained external. The original Ornith service stayed healthy.
- This validates the current developer Windows machine, **not** a fresh Windows installation, older/non-AVX2 CPU, or complete transitive/delay-load Windows dependency compatibility. The archive remains an internal alpha candidate.

### Optional Windows app-local MSVC/OpenMP runtime packaging (R3E16)

- Extended the existing explicit `release-build --runtime-dir/--runtime-lib` allowlist for exactly four x64 Visual Studio CRT/OpenMP DLLs and no arbitrary binaries. These inputs remain opt-in, hashed, and manifest-inventoried. A regression verifies default exclusion and explicit inclusion. The resulting ZIP still requires external-machine runtime/ISA testing; bundling alone is not clean-Windows acceptance.

### Fresh pinned-source Windows CPU release-bundle inference (R3E15)

- The new R3E14 Windows AVX2 ZIP (native engine explicitly built from pinned source `ffa301955ea07820b6bb238b04ebe8b25f21d877`) passed a real 1.27 GB GGUF first-token acceptance test: CPU-only load, correct and matching native direct/gateway arithmetic outputs, owned process cleanup, and `first_token_verified: true`. A memory preflight initially held the load when free RAM fell below 6 GiB; the later admitted single test passed while the separately managed Ornith service remained healthy.
- The extracted ZIP's own Rust host also passed 2/2 non-streaming and 1/1 streaming correctness pairs through the already-running compatible model server. These checks do not prove clean-Windows dependencies, other CPUs or architectures, independent reproducibility, model quality or a throughput speedup.

### Fresh pinned-source Windows native build provenance (R3E14)

- Rebuilt the Windows AVX2 CPU native engine in an isolated CMake directory after strict source snapshot/parity acceptance, using an explicit commit identity from `engine/source-lock.json`. Confirmed the resulting server reports the pinned native commit rather than the older binary's mismatched version. The build recipe now requires `LLAMA_BUILD_TOOLS=ON` and a pinned native version override; local build receipts do not constitute independent reproducible-build proof.

### Bounded reachable-history content screening (R3E13)

- Add opt-in `twarok repository-privacy --history --secrets`: scan all reachable Git blobs through bounded `git cat-file --batch` with high-confidence credential patterns, redacted rule counts and an explicit HOLD on unresolved matches. A deleted synthetic credential fixture proves the content gate detects historical secrets. The repository scan passed after an exactly pinned upstream documentation placeholder was reviewed and narrowly exempted. This is not an exhaustive secrets guarantee or an unreachable-object scan.

### Static Windows runtime dependency inventory (R3E12)

- Added Rust `release-pe-imports` to inspect x86-64 PE DLL imports from a hash-verified release ZIP with no execution or new dependencies. The existing CPU bundle imports four external MSVC/OpenMP runtime DLLs, all observed on the development PC. This does not substitute for clean-machine or transitive dependency acceptance.

### Real Windows CPU release-bundle first-token acceptance (R3E11)

- An explicitly selected small GGUF was loaded and tested by the verified Windows AVX2 CPU ZIP's own native engine and Rust smoke runner. The strict first-token gate passed matching and correct direct/gateway arithmetic responses, confirmed owned process cleanup, and reported `first_token_verified: true`. The pre-existing model service stayed healthy.
- This is real inference on the development PC, not a clean-machine portability or native build provenance certificate. GPU, Linux, external runtime dependencies and final public-release approval remain separate gates.

### Historical private-file path gate (R3E10)

- Add opt-in `twarok repository-privacy --history` to check private filenames across reachable Git history, including deleted files, reusing the Rust path rules. A Git-backed regression proves deleted sensitive paths still fail. This is not a historical blob-content or credential scan; that separate release gate remains open.

### Existing-server live gateway acceptance (R3E9)

- The release-mode Rust gateway forwarded live requests through an already-loaded external llama.cpp-compatible server: three non-streaming and two streaming arithmetic pairs matched direct-server responses and passed the exact-answer check. No second model was loaded; the temporary gateway was stopped and the existing service stayed healthy.
- This verifies Rust gateway forwarding against a live engine, **not** a Twarok-packaged CPU first token, a different native engine, clean-machine portability, or a throughput improvement. Hardware and standalone release acceptance remain open.

### Setu-connected Linux checkout preflight (R3E8)

- Confirmed real Linux worker connectivity and read-only Git access. A Windows linked worktree was not Git-portable to Linux; a separate LF checkout with its own Git metadata passed clean status on both systems. Added the minimal reusable checkout procedure rather than another build wrapper.
- The Linux worker's trusted-command policy blocked Cargo build checks, so **no Linux binary or model-free startup has been verified**. Native Linux build, dependencies and first-token inference remain open.

### Strict first-token engine-variant binding (R3E7)

- Reject CPU first-token acceptance against a non-CPU release ZIP before executing any bundled program; the existing GPU mismatch rejection remains in place. A new Rust fake-program regression test verifies fail-closed status and model-path redaction. Real inference and clean-machine acceptance remain open.

### Windows CPU release portability fix (R3E6)

- Found the previous CPU candidate was compiled with `GGML_NATIVE=ON`, selecting host-specific AVX-512. Built a separate AVX2-targeted candidate with `GGML_NATIVE=OFF`, `GGML_AVX2=ON` and `GGML_AVX512=OFF`; kept the earlier ZIP unchanged.
- The replacement ten-file Windows CPU ZIP passed archive hash verification and bundled Rust/native executable startup (model-free). The documented build recipe now states the AVX2 minimum explicitly. MSVC/OpenMP runtime imports remain external, and real-GGUF CPU inference, non-AVX2 machines and fresh-machine dependency acceptance are still unverified.

### Isolated Windows CPU release-candidate bootstrap (R3E5B)

- Rebuilt the CPU-only native `llama-server` and release-mode Rust host from the same checked-out Twarok revision, rather than packaging an older prebuilt native executable. Native source snapshot and complete source parity passed; the server version reported the intended Git revision. The candidate's build disables the optional UI asset download.
- The ten-file Windows CPU ZIP passed Rust archive verification and real bundled host-help/native-version startup. This is **model-free development-machine** acceptance only; real-GGUF CPU first-token, fresh-machine dependencies, Linux and GPU hardware verification remain open. The candidate remains private and unmerged.

### Rust release model preflight and Windows artifact bootstrap (R3E5A)

- The opt-in first-token gate now reuses the bounded GGUF header inspector before launching bundled executables; invalid GGUF magic, missing architecture and zero-tensor files fail closed. Rust fake-host CLI tests cover all three refusals without loading model weights.
- Existing Windows Vulkan and SYCL ZIPs each passed Rust archive integrity and actual bundled host-help/engine-version startup on the development machine. This does **not** establish CPU first-token inference, GPU execution, build provenance or clean-machine compatibility.

### Rust opt-in bundled first-token release acceptance (R3E3)

- Added an explicit `release-first-run --model MODEL.GGUF --execute-model` gate that invokes the verified release archive's own existing `twarok smoke --execute`; the default two-step model-free bootstrap is unchanged. The first-token subprocess uses the existing bounded owned-process tree and scrubbed environment, and strict receipt validation emits only allowlisted fields.
- Added Rust mock-program black-box coverage for explicit model opt-in, relative model paths, GPU variant mismatch before launch, and output redaction. Local model-free verification: 169 Rust library tests and 7 first-run CLI tests passed, with locked all-target check, formatting and strict Clippy. Real model, fresh-machine Windows/Linux and GPU backend acceptance remain unverified.

### Rust release-process containment and strict smoke receipt checks (R3E1/R3E2)

- The model-free `release-first-run` runner now keeps each spawned executable and its descendants in an owned process tree. Windows uses a suspended-create Job Object (assignment before execution); Unix uses a new process group. Normal exit, failure and timeout terminate the whole owned group before joining captured stdout/stderr, preventing a grandchild from indefinitely holding inherited pipes open. No models or GPU jobs are started by these changes.
- Added a reusable Rust strict acceptance function for the *existing* `smoke --execute` JSON receipt: it rejects unexpected schema/backend/model size, invalid timing, unchecked process cleanup, differing or incorrect arithmetic answers, and GPU runs with neither positive native offload nor measured owned-GPU allocation. Only a path-free, whitelisted summary is returned. Actual opt-in model invocation from a bundled release remains a later gate; validating arbitrary JSON is not proof a model ran.
- Black-box release tests now exercise both normal exit and timeout with an inherited-pipe-holding grandchild; existing release bootstrap checks remain unchanged in purpose. Full native-model, remote Linux and GPU acceptance are still separate.

### Rust model-free release first-run bootstrap (R3D)

- Added explicit `twarok release-first-run ARCHIVE [--timeout-seconds N]` (1–120s). It reuses the already-written Rust ZIP verifier, then extracts only approved members to a private disposable directory with hash rechecks, launches bundled `twarok --help` and `llama-server --version` with a scrubbed process environment, bounded stdout/stderr and owned-child timeouts, and emits a fail-closed JSON receipt.
- Rust unit tests and black-box tests with Rust-compiled fake native programs cover happy path, platform mismatch, corrupt archive, empty output/nonzero exit, secret-environment scrubbing and timeouts. Legacy Python remains for opt-in model/GPU first-token acceptance; a verified ZIP or model-free launch is not executable provenance, first-token proof or GPU evidence.

### Rust offline release ZIP builder and verifier (R3C)

- Added Rust `twarok release-build` and `twarok release-verify` (pinned `zip` 9.3.0, avoiding the older versions covered by 2026 extraction advisories): offline deterministic ZIP creation from explicit compiled host/native files and allowlisted vendor runtime DLLs, with bounded inputs, streaming SHA-256, stable 1980 ZIP timestamps and permissions, deterministic member order, case/path/symlink rejection, and manifest/digest verification. Refuses an existing output or staged archive. No model, native engine or GPU is executed.
- Actual Windows CPU and SYCL Rust-generated release ZIPs matched the legacy Python packager on **every ZIP member's bytes, name, manifest, timestamp and permissions**, and each implementation verified the other's output. A Linux-format archive generated on Windows also matched Python's file/metadata semantics. Whole ZIP SHA-256 values may differ between compression implementations; Rust ZIP output is reproducible within its own writer.
- A larger bounded Rust entry stack preserves `twarok --help` and the full CLI in Windows debug builds after adding release commands; separate release workers isolate blocking archive I/O. Black-box Rust CLI tests cover build/verify, reproducibility, refusal to overwrite and dirty-source guards. The legacy Python package script remains for rollback and comparison; first-run native-model acceptance is a separate gate.

### Rust native import recovery (R3B.1)

- Added explicit `twarok native-recover --journal NAME [--restore]`: inspect and restore only Git-index-verified original native files/manifest after an interrupted import. Recovery quarantines partially installed content instead of overwriting it and leaves journal evidence for manual review. Repeated or tampered recovery, unexpected Git changes and unknown journal paths fail closed.
- Replaced the one-shot sentinel with a persistent Git-ignored lock file guarded by Rust's standard-library OS file lock; a valid unlocked marker can be reused after process termination, while concurrent Rust import/recovery is blocked. Unrecognised legacy markers still require manual inspection.
- Model-free Rust tests cover interrupted rename phases, resuming partial recovery, malicious or corrupted originals, stale locks, quarantine collisions and path traversal. Rename sequences remain **non-crash-atomic**; this adds a recovery path, not a claim of durable multi-file transaction atomicity.

## 5 November 2026

### Rust native-source staged apply (R3B)

- Added an explicit `twarok native-bundle --bundle DIR --apply` Rust import path. It requires a clean top-level Git checkout, validates the pinned transfer, stages all bytes on the same volume, rechecks hashes/permissions, and moves the previous source and manifest into a temporary backup before replacement. The final imported files must pass the existing Rust native snapshot verification; detected failures attempt to restore both prior files before returning an error.
- Regular Rust tests cover dirty and stale checkout refusal, replacement and failure-injected rollbacks. A separate opt-in 3,517-file test imports a generated transfer archive into a disposable Git repository and independently rechecks the complete pinned snapshot. The original Python importer and CI wiring remain available while cross-platform and real incoming-bundle acceptance are outstanding.
- Each filesystem rename is atomic on supported same-volume filesystems, but swapping a source directory and manifest is **not crash-atomic**. Interrupted backup directories are preserved and block subsequent attempts pending inspection; do not claim power-failure-safe recovery.


### Rust native-source transfer bundle validation (R3A)

- Added `twarok native-bundle --bundle DIR`: a read-only Rust validator for pinned gzip/tar native-source transfer bundles. It reuses Twarok's existing Git-blob/SHA-256 and source privacy verification, checks signed-off override identities, validates the complete manifest, and rejects archive traversal, links, duplicate/unpinned files, unsafe modes, wrong lengths and hashes before any extraction. The original Python import/apply path remains unchanged.
- The Rust report matched all 15 fields of the original Python dry-run report on a disposable reconstructed 3,517-file transfer bundle. Seven fast Rust tests and a separate full-size acceptance test cover permitted and rejected cases; no native engine source was replaced and no model was loaded. Remote CI and Python-to-Rust import/apply replacement remain pending.


### Rust-native pinned source verification

- Added `twarok native-snapshot` and `twarok native-parity --require-complete` with a checked Rust implementation of native source-lock validation, exact Git SHA-1 source blobs, SHA-256 aggregate manifest, approved privacy overrides, LF/CRLF checkout equivalence, full/partial inventories and fail-closed privacy review. The pinned C/C++ inference tree was not modified.
- Rust and legacy Python reports matched exactly across all 9 snapshot and 17 parity fields on the 3,517-file native source checkout. Six new Rust tests include malformed lock, altered source, partial manifest and Git-blob/hash fixtures. Local Cargo verification: 132 library and 14 CLI/integration tests passed, formatting/check/strict Clippy passed. No model or GPU benchmarks performed.
- Ordinary and native-transfer CI now invoke Rust source verification, while older Python scripts remain as rollback/reference and are still used by the native importer. Linux/Windows GitHub Actions acceptance is not yet verified.


### Rust-native repository privacy gate

- Added `twarok repository-privacy` and its dependency-free Rust checks for tracked private paths, pinned native `.npmrc` identity, and public-guide path/address patterns. The original Python gate is retained temporarily as comparison evidence; both ordinary source CI and native-source-transfer CI now run the Rust gate instead.
- Exact existing-checkout acceptance matches the Python baseline. Six original Rust tests plus one tracked-file Git fixture test passed; the complete model-free suite now has 126 library and 14 CLI/integration tests passing. No model was loaded and no inference or GPU performance was measured.
- The native-source importer remains Python-based pending a separately verified replacement. Snapshot and parity verification have subsequently moved to Rust (above). Rust CI on Linux remains a separate acceptance gate.


### Offline routing-consistency feasibility report

- Added `twarok route-trace --trace FILE --experts N --cache-entries K [--segment-callbacks 64]` and `src/routing_trace.rs`. It parses the existing native routing-trace format without loading models, deduplicates selected experts per callback and reports per-layer previous-callback recall and the best hindsight-fixed expert set within each bounded callback segment. Parameters are explicit; malformed traces and oversize files fail closed. This is an **offline upper bound**, not a live cache policy or a speedup claim.
- Model-free Rust verification: 119 library tests pass, including six new trace diagnostic tests; formatting, locked all-target compilation, and strict Clippy pass. Runtime performance has not changed. Real-trace findings and original-paper comparison are recorded in the private research ledger.


### Expert byte-range locator (the data contract for bounded expert reads)

- The header-only GGUF reader now keeps every routed-expert tensor header (`blk.N.ffn_{up,gate,down}_exps`: shape, ggml type, data offset) and the aligned start of the tensor-data section. `gguf::ExpertIndex::expert_range(layer, kind, expert)` returns the exact file bytes of one expert slice, `ne0 / block × type_size × ne1` bytes at `data_offset + tensor_offset + expert × that`, which is ggml's `nb[2]` layout. Ranges outside the file, experts beyond `n_expert`, rank-2 tensors, partial quantisation blocks and non-power-of-two alignment are refused.
- New `twarok expert-map MODEL.GGUF [--layer L --expert E [--kind up|gate|down]]` prints the index summary and, when selected, the three byte ranges of one expert. `twarok io-probe --file MODEL.GGUF --expert L:E ... --execute` reads exactly those bytes through the existing bounded reader instead of a manual offset. Nothing is read without `--execute`; no engine, server or GPU is involved.
- Checked against the 19.7 GB Ornith IQ4_XS/Q6_K file by headers alone: 41 layers, 123 expert tensors, 256 experts, 557,056 bytes per projection per expert; the per-layer and total expert bytes agree with the existing per-layer accounting. A buffered read of one expert (3 ranges, 1.6 MiB) and of eight experts of one layer (12.75 MiB, 4 workers) completed with matching byte counts; the latencies are OS-buffered reads of unknown cache state, not physical NVMe figures.
- Model-free Rust suite: 122 tests pass (3 added); formatting, locked check and strict Clippy pass. The index is not yet consumed by the native MoE cache; staging, prefetch scheduling, physical read counters and model speed/correctness remain open.

### Bounded model-free file I/O probe (preparation for expert streaming)

- Added `twarok io-probe --file FILE --read-mib 16 --chunk-kib 256 --workers 2 --budget-mib 1 --execute`. Parallel offset reads use fixed per-worker buffers and a total staging budget, with checked ranges, a diagnostic checksum, read-operation count, and p50/p95 read latency. No inference engine or GPU is involved.
- A Windows release build read a disposable 16 MiB file twice, 64 chunks per run, with 512 KiB total staging allocation. Both checksums matched; p95 reads were 51 and 49 microseconds. The 2,076 and 2,101 MiB/s effective buffered read rates may include OS-cache hits, **not proven physical NVMe transfers**.
- Model-free Rust suite: 119 tests passed; strict Clippy and formatting passed. This probe is not yet wired to the native MoE cache; asynchronous NVMe scheduling, exact physical read counters and model speed/correctness acceptance remain open.

### Exact GGUF expert-layer accounting for RAM/VRAM planning

- The header-only GGUF reader now records routed-expert bytes per layer. The `gpu-moe-hot` planner and the automatic fallback use the exact cumulative bytes of the leading CPU expert layers rather than assuming that all expert layers are equal-sized. This corrects VRAM allocation estimates, GPU-cache sizing and host-RAM admission for uneven MoE layers. Older header receipts without the layer map retain their previous estimated plan.
- Inconsistent or non-contiguous expert-layer metadata is rejected rather than silently substituted with an average. Synthetic nonuniform, missing-layer and size-mismatch cases are covered by model-free tests.
- Verified locally: Rust formatting, locked all-target check, strict Clippy and 116 model-free tests pass; native source integrity (3,517 files) and source parity pass. No live model or GPU benchmark was run. A bounded asynchronous NVMe expert store, measured miss latency and production-scale offload acceptance remain unfinished.

## Unreleased — 4 November 2026

### `doctor` and `run` plan from the OS's per-card VRAM figure, not the engine's

- Windows: the DirectX adapter registry (`AdapterLuid`, `Description`, `DedicatedVideoMemory`) is joined to the WDDM `GPU Adapter Memory` counter on the LUID, which stays inside the module, and each engine device is matched to its OS adapter by name. Where the engine's free figure exceeds the OS's by more than 256 MiB the plan uses the OS figure; the engine's number stays in the JSON as `engine_free_mb`. Integrated GPUs, unmatched names and twin cards are left alone.
- The launch preflight (`managed`, `smoke`, `run`) selects the device and runs its free-VRAM gate on the same corrected figure, so a card another process holds is not chosen by its stale engine number.
- Why: with the agent server holding 19.2 GB of the Arc Pro B60 the engine still listed 23,613 MiB free; `doctor` now prints `5183 MiB usable` for that card and `run` plans from it instead of discovering the shortfall at allocation. Verified on the live machine (two cards and the iGPU); 100 library tests, formatting and strict Clippy pass.

### First-token release gate from the bundle itself

- `scripts/first_run_acceptance.py --model PATH --execute-model [--backend vulkan --device Vulkan0]` follows the model-free bootstrap with the bundle's own `twarok smoke --execute`: one generation directly and one through the gateway, exact match required, GPU evidence required for a GPU backend, owned child stopped. The receipt gains `first_token_verified` and a `first_token` step with the smoke summary; model-free runs are unchanged.
- Why: the audit's last open item was that the release check only proved `--help` and `--version`. Verified live from the Vulkan bundle with a 0.8B model: PASS on the CPU (startup 7.7 s) and on the RTX 4060 Ti with measured GPU allocation (startup 1.8 s); receipts in `receipts/2026-11-04/`. 15 checker tests.

### The SYCL dense default now says what it trades

- When `run` picks SYCL for a dense model and a Vulkan device also exists, the plan prints that SYCL output was not bit-stable across 256-token repeats on the Arc (measured 2026-11-04) and that `--backend vulkan` is the reproducible path. The default is unchanged: SYCL won the dense speed rows. The divergence bisect stays open until a free Arc window.

### `run` falls back to the tiered profile by itself when the hot plan cannot fit

- After choosing `gpu-moe-hot`, `run` now checks the plan against the selected device and the host (the same arithmetic `doctor` prints, with the real context size and the measured available RAM). When the dense part does not fit the card, or the host cannot hold the expert layers the plan would keep in RAM, the profile becomes `ssd-vram-tiered` with the reason printed, instead of a refusal at launch. The 4 GB laptop therefore runs with plain `twarok run`; `--memory-profile` remains the explicit override. When the engine lacks `--fit` the reason is printed and the launch refuses as before.

### Quality gate made strict; model-generated code execution is an explicit opt-in; receipts published

- `quality_eval.py compare` is now a gate: both receipt files must cover the same prompts and runs with unique keys and the same prompt-set version, every row must pass unless `--allow-fail`, and `--require-hash` demands identical answers; any missing or extra row fails. It used to intersect the two files and return 0 whatever it printed, so it could not serve as a release gate. Ten tests.
- Code prompts execute model-generated Python. That subprocess runs with `python -I`, a scrubbed environment and a timeout, but it is not a sandbox: it can read the host's files and open connections, which an independent audit demonstrated. Execution now requires `--exec-untrusted`; without it code prompts are graded SKIPPED, and the documentation says plainly that it is unsafe outside an isolated machine.
- The day's receipts are in the repository under `receipts/2026-11-04/` (timings, hashes, memory, flags; local paths reduced to file names, generated text omitted). The README said receipts were published before they were.
- README facts corrected: the model file is 21.7 GB (20,697 MiB); three cards measured, not one; the laptop row says the OS pages experts in from the SSD and that disk reads were not measured.
- Findings from the independent audit of `fa388e7` (ChatGPT, read-only); the remaining items, automatic fallback from the hot plan to the tiered profile and adapter-specific VRAM evidence in `doctor`, follow.

### Engine counters reachable: `--metrics` on every owned launch, `/metrics` through the gateway

- Every owned engine launch (`run`, `managed`, `smoke`) now passes `--metrics`, and the gateway forwards `GET /metrics` read-only, so the expert-cache hit rate and token totals are visible from the client side with the same numbers the operator sees. Found by the laptop run, which had no hit rate to report.

### `run --memory-profile`: the operator can override the automatic profile

- On the 4 GB laptop the VRAM fix below made the plan valid, and host RAM became the limit: the hot-expert plan needs about 12 GB resident for the IQ2_S cut on a 15.8 GB laptop that has 8 to 9.5 GB free. `twarok run` now takes `--memory-profile`, so `ssd-vram-tiered` (memory-mapped weights, the engine's `--fit` placing layers, experts paged from the SSD on demand) can be chosen when the headers alone would pick a plan the host cannot hold. The decision line says the profile was requested.

### Planner: the GPU reserve scales with the card

- `gpu-moe-hot` kept a fixed 2 GiB of VRAM free for compute buffers and the driver, a figure measured on a 24 GB card. On a laptop RTX 3050 with 3,367 MiB free that reserve refused the 12.9 GB IQ2_S cut outright, although its dense part fits. The reserve is now one twelfth of the free memory, clamped between 512 MiB and the measured 2 GiB: 512 MiB on the 4 GB card, 1,991 MiB on the B60. Test with the laptop's numbers. First physical small-card result, reported by the laptop session; the rerun with this build is next.

### Code: `backend.rs` split into a module by concern

- The 1,805-line `src/backend.rs` is now `src/backend/`: `native_log` (what the engine prints: expert-cache traffic counters, failure classes, bounded output capture), `watchdog` (the owned-process RAM and commit floors, child memory statistics), `managed` (`twarok managed`), `smoke` (`twarok smoke`), `process` (job objects, port ownership, listener lookups) and `mod.rs` (the `Backend` launch type, preflight, the tests). A pure move: no logic changed, the public API is unchanged (`backend::managed`, `backend::smoke`, `SmokeOptions`, `plain_absolute`), and the full suite (96 library, 4 grant, 9 proxy tests), strict Clippy and fmt pass. Measured beforehand: no `unwrap`, `expect` or `panic!` outside tests anywhere in the crate, no TODO markers; 125 public items still lack doc comments, which is the next quality item for a public crate.

### Integrated GPUs no longer outrank the real card; `doctor --device`

- An integrated GPU reports shared system RAM as free VRAM: the desktop's Ryzen iGPU showed 16 GB, a laptop's 7.7 GB. Under automatic selection they outranked the discrete card whenever it was busier, so `doctor` on a laptop planned for the AMD iGPU instead of the RTX 3050, and on the desktop the iGPU would have beaten the 4060 Ti while the Arc was occupied. Devices whose engine name carries no model token (`AMD Radeon(TM) Graphics`, `Intel(R) Arc(TM) Graphics`, Iris, UHD) are now used only when no discrete device exists, and the decision line says so; an explicit `--device` is always honoured. `doctor` takes `--device` so its plan matches `run --device`. Found by the laptop session's dry run; tests use both machines' device lists. 96 library tests, strict Clippy, fmt.

### Native engine: expert-cache counters live, routing trace, pin moved to KS `ffa301955`

- `engine/native` now mirrors KS `ffa301955` (on the same upstream v0.8.0 base; 3,517 files, no inventory change). The GPU expert cache already counted hits, misses and uploaded bytes but only printed them at shutdown; the engine now exposes them through `llama_get_moe_cache_stats()` and the server reports them on `/metrics` as `llamacpp:moe_cache_{decode,prefill}_{hits,misses,upload_bytes}_total`. `LLAMA_MOE_TRACE=<file>` appends one line per cache lookup, `<layer> <n_ids> <ids...>`, so cache policies can be replayed offline against real routing.
- Measured on the B60 with the 35B-A3B, 8 expert layers in host RAM and a 3 GiB cache, over the 20-prompt quality set: decode hit rate 98.2 % (226,333 hits, 4,257 misses, 8.45 GB uploaded). The segmented LRU is near its ceiling at 80 % coverage on this traffic; the remaining gap to the all-GPU placement is the CPU compute of the resident layers, not misses.
- Also measured in the same window: with 32k context and two slots the model still fits the card whole; 83 to 84 tok/s single-stream and 115.8 tok/s across two streams, against 62 to 65 and 95.3 for the eight-layer cache placement. Cache on versus cache off gave the same answers on the quality set (16 of 20 identical hashes; the other four differed only by the server's random tool-call id, which the grader now ignores).
- Verified: snapshot and parity gates, 55 script tests, 94 library tests, the Vulkan engine rebuilt from the new tree with the new symbol present.

### `run`: residency before backend order; explicit devices reconciled; bundle bootstrap check

- A dense model under automatic selection goes to the first backend in SYCL > Vulkan > CUDA order that has a device holding the whole model with the 2 GiB reserve; only when no device holds it does the order alone decide and `--fit` place layers. Before, the first backend present won, so with the Arc occupied (3 GB free) and the NVIDIA card empty (14 GB free) a 2.5 GB model was sent to the Arc tiered. Found by an independent read-only review of `run.rs`; regression test with those numbers.
- An explicit `--device` now sets the backend under automatic selection, and an explicit `--backend` that contradicts the device is refused naming both. 94 library tests, strict Clippy and fmt.
- `scripts/first_run_acceptance.py` (contributed, cherry-picked): verifies a release archive against its manifest, extracts it to a disposable folder, and runs only `twarok --help` and `llama-server --version` with a scrubbed environment and the bundle directory as the sole library path. Ten tests. Both Windows bundles pass it. It is a bootstrap check, not the first-token acceptance test, which still needs a model and a fresh machine.

### Host RAM: a 2 GiB floor instead of an 8 GiB rule

- Three places used to demand 8 GiB of available RAM: the launch preflight (4 GiB reserve plus a 4 GiB page-cache staging allowance), the owned-process watchdog (which stopped its own model server when available RAM fell under 8 GiB, also during generation), and `doctor`'s host line. On a 32 GB desktop that is a quarter of the machine held back from the models. All three now use a 2 GiB floor, the amount that keeps the desktop responsive; mapped loads add a 2 GiB staging allowance, direct-I/O profiles add nothing (the all-GPU 35B-A3B measured a 990 MiB working set). The Windows commit-headroom rule, which is what actually prevents a crash, is unchanged at model size plus 3 GiB. `TWAROK_RAM_FLOOR_MIB` overrides the floor for every one of them (0 gives a model the whole machine). Tests updated with the real box numbers; 92 library tests, strict Clippy and fmt pass.

### G1 gate: the planner's placement runs from the bundle at the measured speed; `run` preflight corrected

- `twarok run` on the 35B-A3B from the Vulkan bundle decided Vulkan2, `gpu-moe-hot`, all weights on the GPU, then refused to launch: with 7,289 MiB of host RAM available the generic preflight demanded the 4 GiB reserve plus a 4 GiB staging buffer, while `doctor` had reported "host RAM needed 4096 MiB" and OK for the same plan. The two commands applied different rules. `validate_pressure_for_profile` now charges only the reserve for `gpu-moe-hot` (its host-resident experts are checked by the plan-aware rule, the figure `doctor` prints), and the hot launch passes its own profile instead of the tiered one. The Windows commit rule still charges the whole file: a direct-I/O load of this model committed 23.2 GB. Regression test with the exact box numbers; 92 library tests, strict Clippy and fmt pass.
- The placement itself, run through the bundle's engine with only `System32` on `PATH`: 84.3 to 84.7 tok/s decode over three greedy 256-token runs with identical output hashes, 0.17 s time to first token, 990 MB working set. That equals the hand-tuned number and stock llama.cpp's `--fit` on the same card, so the planner reproduces the measured optimum from the GGUF headers alone. First real inference from a release bundle.
- Per-op Vulkan profile of that run (`GGML_VK_PERF_LOGGER`): 13.1 ms per token in the graph; dense matvecs 44 %, expert matvecs 23 %, about a thousand sub-11-microsecond dispatches 33 %. The release note can say decode is at the graph's compute ceiling and that the remaining headroom is dispatch fusion, not the MoE kernel. Table and reading in the private core investigation note.

### SYCL bundle: speed holds, hash parity does not

- The 4B control model from the SYCL bundle, scrubbed `PATH`, SYCL0: 93.0 to 93.6 tok/s without speculation, 132.7 to 153.3 tok/s with `--spec-type draft-mtp`. One run in three produced a different 256-token output in **both** modes, with the same majority output across modes. So the SYCL backend is not repeat-stable at this length on this engine, and speculation adds speed without adding divergence. The SYCL story will be told with the quality set below, never as hash parity.

### G2 quality set (draft for owner approval)

- `docs/quality/prompt_set_v1.json`: 20 disjoint prompts, five each for code, reasoning, Bengali and tool use, every one graded without an LLM judge: generated functions run against fixed cases in a separate `python -I` process, exact final answers, Bengali-script and keyword checks, and tool-call name/argument checks through the OpenAI-style `tools` field. `scripts/quality_eval.py run` records one receipt line per prompt with the verdict and the answer hash; `compare` reports pass and hash agreement prompt by prompt between two configurations.
- Dry run on the bundle's Ornith server: code 5/5, tool use 5/5, reasoning 3/5, Bengali 2/5 (one wrong product, one misplaced vowel sign), all prompts repeat-stable. Two grader defects found and fixed by the dry run: a Windows console code-page abort on Bengali output, and the Bengali-script ratio counting the English answer label.

### GPU engine bundles: `package_release.py --variant vulkan|sycl`

- The packager takes `--variant {cpu,vulkan,sycl,cuda}`. The manifest records it, `verify` refuses an unapproved value, and a non-CPU variant is suffixed onto the archive name (`twarok-0.1.0-windows-x86_64-sycl.zip`) so two GPU bundles of one version cannot collide. Two names joined the approved vendor runtime list, `umf.dll` and `libhwloc-N.dll`, because the oneAPI 2026.1 Unified Runtime Level Zero adapters import them (found by walking PE import tables, not by guessing). The per-component size bound is 512 MiB: the bmg_g21 ahead-of-time `ggml-sycl.dll` measures 272 MB. 20 packaging tests, 45 script tests.
- Verified on this machine: the SYCL bundle (26 files, 150 MB zipped, 15 vendor DLLs beside the engine) was extracted to an empty folder and run with only `System32` on `PATH`. `llama-server --version` (0.8.0-dev build 120, commit c312c7e), `--list-devices` (SYCL0 Arc Pro B60) and `twarok doctor` all ran. The Level Zero path also reports the card's real free VRAM (3,329 MiB with the agent server loaded), which the Vulkan driver does not.
- Found by the same test: the Vulkan engine in `build/native-vulkan` still came from the pre-v0.8.0 tree (0.7.0-dev, commit 1e340b1) although the packager's hash check passed, because the packager attests file integrity and not build provenance. A rebuild from the current native tree is in progress; the Vulkan bundle is not a candidate until its engine reports the v0.8.0 base.
- Evidence boundary: both bundle runs enumerate devices and load no model. A real inference from the bundle, which exercises the oneMKL SYCL BLAS path, is the fresh-machine ten-minute test (G3) and has not run.

### `twarok doctor`: what this machine can run, before anything loads

- Rewritten from a single upstream ping into a read-only machine check with one verdict per line (`OK`, `WARN`, `FAIL`, exit code 1 on a failure, each failure with a one-line fix): the engine (located the same way as `run`, probed for version, backend, devices and planner flags), the GPUs (the engine's free-VRAM figure beside the OS's per-adapter dedicated VRAM in use, read from the Windows adapter counters), host RAM and commit headroom, and with `--model` the placement `run` would choose plus, for `gpu-moe-hot`, the host layers, cache size, KV estimate and host RAM needed. `--upstream URL` keeps the old endpoint check as an opt-in section; `--json` emits `twarok.doctor.v1`.
- Why: the free-VRAM limit found while testing `run` is now visible instead of silent. Verified on the live machine: with the agent server holding 20.9 GB of the Arc card, the engine still listed it as 23,613 MiB free; `doctor` reported the 20,092 MiB gap as a warning and marked the model plan as computed against a stale figure. 91 library tests, formatting and strict Clippy pass.

### `twarok run MODEL.GGUF`: one command from a file to a served model

- New subcommand. Finds the engine (`--server`, then `TWAROK_SERVER`, then `llama-server` beside the `twarok` executable), probes it, inspects the GGUF headers, and decides backend, device, layer count and memory profile from the measured rules: a sparse MoE goes to Vulkan when one exists (the SYCL MoE path measured 12 % slower and nondeterministic on 2026-11-04) with the `gpu-moe-hot` plan; a dense model that fits with 2 GiB to spare is fully resident on the preferred backend (SYCL > Vulkan > CUDA), otherwise the native `--fit` tiered profile places it; no GPU means CPU. Context defaults to 8192. The decisions are printed as one line each before anything loads; `--plan-only` stops there. Serving then goes through the existing `managed` path with its preflight, receipts and watchdog.
- Verified: 5 decision tests; plan-only runs on the real 35B-A3B (Vulkan2, gpu-moe-hot) and the 4B control (all layers resident) against the live engine; 88 library tests, formatting and strict Clippy pass. No model was loaded by this change.
- Known limit found while testing: on this Intel Vulkan driver the engine's `--list-devices` free-VRAM figure did not drop while another process held 20 GB of the card, so a plan can be computed against stale free memory; the launch preflight and the native allocation remain the safety net. Cross-checking against OS-level GPU memory counters is on the release list.

### Planner rule corrected from measurements

- `gpu-moe-hot` now keeps the fewest host layers that fit and gives the cache every spare MiB (capped at 80 % of the host-resident expert bytes), because decode speed tracked the expert bytes resident in VRAM in the B60 rows (6 layers + 1 GiB cache: 57 tok/s; 8 layers + 3 GiB: 67; 3.5 GiB no better). The all-GPU case was confirmed on the B60 at 85 tok/s, equal to stock llama.cpp's `--fit` on the same card. `docs/HOT_EXPERTS.md` explains the planner with the real numbers.

### `gpu-moe-hot`: Twarok plans expert placement for a sparse MoE on one GPU

- New opt-in memory profile. From GGUF tensor headers alone, `gguf::inspect` now reports total weight bytes, routed-expert bytes (`blk.N.ffn_{up,down,gate}_exps`) and the number of expert layers, using the ggml block/type size table (unknown types make the totals `null`, never wrong). The profile estimates the f16 KV cache from the attention geometry and the requested context, then chooses the fewest leading expert layers to keep in host RAM so that the rest of the weights, a GPU expert cache for those layers (80 % of their bytes, 256 MiB steps), the KV estimate and a 2 GiB reserve fit the selected GPU's reported free VRAM. Launch adds `--n-cpu-moe N --moe-cache-mib C --flash-attn on --batch-size 2048 --ubatch-size 2048 --load-mode dio`; a plan with zero host layers adds no cache flags. Fails closed on missing `--n-cpu-moe`/`--moe-cache-mib`/batch flags, non-positive `--gpu-layers`, incomplete tensor sizes, missing GPU inventory, a plan that cannot fit, or insufficient host RAM for the resident experts.
- The backend probe reports `batch_size` and `ubatch_size`; launch evidence carries `context_size`; the smoke gate only demands a positive native cache allocation when the plan requested one.
- Verified on the real 35B-A3B Q4_K_M header: Rust totals equal the engine's Python reader byte for byte (20,697 MiB weights, 19,098 MiB experts, 41 layers); `check --memory-profile gpu-moe-hot` refused correctly on a host with 7.6 GB free RAM. 83 library tests, integration tests, formatting and strict Clippy pass.

**Evidence boundary:** the plan itself has not yet been run end to end on the B60. The flags it reproduces were measured by hand on that card (63–67 tok/s decode vs 52.5 stock, identical output); whether the planner's own choice of layers and cache size reaches the same number is the next GPU gate.

## Unreleased — 3 November 2026

### Native engine moved to the KS fork's upstream v0.8.0 base

- `engine/native` now mirrors KS `d88bdcf7c` (KS main rebased onto upstream llama.cpp v0.8.0; 36 KS commits, 3,517 pinned files, up from 3,492). `scripts/relock_native_engine.py` regenerates `engine/source-lock.json` for a new revision with the importer's own selection rules and re-derives the two audited privacy overrides, which still hash to the pinned blobs; the audited importer then replaced the tree.
- Verified locally: 35 script tests, snapshot and parity checks, repository privacy gate, a CPU build of `llama-server` from the new tree, all nine KS regression executables, and the capability probe (every flag advertised). GPU builds and real-model runs on the new tree are separate gates.

### KS serving features reachable from the managed backend

- `twarok managed` accepts opt-in native serving flags: `--cache-disk DIR` with `--cache-disk-limit-gib`, `--sleep-idle-seconds`, `--spec-adaptive`, `--spec-type TYPES`, `--decision-seqs` and `--cache-reuse`. Each one is verified against the probed native `--help` and refused when absent, so a binary without the KS feature fails closed instead of silently dropping the flag. The standard launch argv is unchanged. Commits `1e340b1`, `b3a128f`.
- The backend probe now reports `cache_disk`, `sleep_idle`, `spec_adaptive`, `spec_type` and `cache_reuse` capabilities next to `decision_seqs`.
- The gateway forwards `POST /v1/decision` (native bounded choice scoring) under the same admission, size and timeout limits as chat completions.

**Evidence boundary:** 87 model-free Rust tests, formatting, strict Clippy and compilation passed locally. Measured separately on the Arc Pro B60 with a 4B Q4 control model: `--spec-type draft-mtp` raised decode from 92 to 130 tok/s on SYCL and to 108 tok/s on Vulkan with greedy outputs identical for the first 128 tokens; later divergence is float ordering and quality acceptance is still open. Disk-cache hits, sleep transitions and decision scoring were not measured by this change.

### Safer experimental MoE inference

- Added an explicitly opt-in `ssd-vram-moe-cache` profile to activate the native engine's existing segmented-LRU GPU expert cache, with model and GPU preflight checks. The standard inference profile is unchanged. [Implementation](https://github.com/jony100200/Twarok/commit/58d277f292fcc996370e186b0cbca7b9853497e2).
- Corrected owned MoE process monitoring so a memory watchdog covers **startup and generation**. The guarded path stops its own process below an 8 GiB available-RAM floor or 3 GiB Windows commit-headroom floor; unrelated services are not managed by this watchdog. [Safety fix](https://github.com/jony100200/Twarok/commit/7712368ffc586b0b759ac0fa40d53b79186c5e29).
- Added sanitised native startup-failure categories and numeric cache hit/miss/upload diagnostics where available. Absent backend statistics remain unknown, not zero. [Diagnostics](https://github.com/jony100200/Twarok/commit/7712368ffc586b0b759ac0fa40d53b79186c5e29).
- Added guarded SSD/VRAM launch and tiered-fit options without automatically relocating models or loading an unrelated service. [Tiered profile](https://github.com/jony100200/Twarok/commit/da6d7d5a53ffd773ed1e86b9bf7e067f8cc9f5ce).

**Evidence boundary:** the latest repair passed 79 model-free Rust tests plus formatting, strict Clippy, compilation and repository privacy checks in the recorded local verification. A large-model MoE cache startup encountered unacceptable physical-memory pressure and was interrupted. A successful live cache allocation, hit rate, speedup and quality parity **have not been demonstrated**. The next acceptance gate is a lightweight startup-watchdog check, followed by carefully bounded, sequential cache-off/cache-on measurements only when safe.

## Earlier verified milestones

- **2 November 2026 —** an explicitly owned Windows CPU GGUF smoke using the integrated native build matched two direct-versus-Rust-gateway output pairs and cleaned up its child process. This proves a narrow transport path, not general model correctness or throughput. [Smoke correction](https://github.com/jony100200/Twarok/commit/74aa89f90ef65a97c9e759364fc03ae894e2c861).
- **1–2 November 2026 —** the pinned 3,492-file native source import was verified, together with source integrity checks, local Windows CPU compilation and hosted Linux CPU compilation. GPU backend execution requires its own acceptance evidence.

## How to read this log

A compile, unit-test pass or read-only admission check is not a successful model-backed benchmark. Publish measured results only with a pinned model/build, an explicitly owned test, output/correctness checks and reproducible performance receipts. Keep model files, personal paths, host details, private logs and internal milestone reports out of this repository.

For reproducible procedures see [real-model acceptance](docs/REAL_MODEL_ACCEPTANCE.md) and [release gates](docs/RELEASE.md).
