# Performance on consumer hardware

These are **historical development measurements**, not guarantees for the planned CPU alpha or current unqualified package.

## v0.2.0-alpha development builds, December 24

One recorded run each of the same short coding task (temperature 0, one request at a time). Decode and prompt speed are the server's own counters. Every generated function was checked on 300 random inputs.

| Model | Hardware | Decode tokens/s | Prompt tokens/s | GPU memory |
| --- | --- | --- | --- | --- |
| Qwen 4 35B PQ25 + speed helper | Arc Pro B60 24 GB (Vulkan) | 136.0 | 206 | 21.4 GiB |
| Qwen 4 35B PQ25 + speed helper | RTX 4060 Ti 16 GB (CUDA) | 53.9 | 56 | 14.3 GiB |
| Qwen 4 35B PQ25 + speed helper | Ryzen 7 7700X, no GPU | 23.9 | 18 | - |
| Qwen 4 35B PQ25 | Core i5-6600K, no GPU | 3.4 | 17 | - |
| NemoChonk 95B, Q2 experts | RTX 4060 Ti 16 GB (CUDA) | 33.4 | 54 | 14.0 GiB |
| NemoChonk 95B, Q2 experts | Arc Pro B60 24 GB (SYCL) | 29.8 | 34 | 21.8 GiB |
| Muse Glimmer 1.5 30B + speed helper | Arc Pro B60 24 GB (SYCL) | 55.6 | 158 | 17.7 GiB |
| Muse Glimmer 1.5 30B | RTX 4060 Ti 16 GB (CUDA) | 20.9 | 722 | 14.3 GiB |

The v0.2.0-alpha Windows Vulkan build repeated the first row at 136.1 and 136.2 tokens/s.

The standard Qwen 4 Q4_K_M file on the RTX 4060 Ti, all experts in host memory for both engines: 9.3 tokens/s with stock llama.cpp, 43.8 with a 9 GiB expert cache. Stock was not tuned for its best offload split in that run.

## Intel Arc B60 24 GB — Ornith 1.5 35B-A3B Q4_K_M

Model file 21.7 GB, Vulkan. Fully GPU-resident: 84.3–84.7 tokens/s versus 84.7 with stock automatic fit. Three runs returned identical outputs. With eight expert layers in host memory and a 3 GiB GPU cache: 63–67 tokens/s versus 52.5 with the recorded stock comparison, with matching greedy outputs in the tested scope.

## RTX 4060 Ti 16 GB — Ornith 1.5 35B-A3B

Linux, 46 GB RAM, Ojon IQ4_XS 19.7 GB, 16k context, two slots. Quiet-machine remeasurement on November 24: stock automatic fit 30.9 tokens/s, 0.45 s to first token, 14.8 GB reported GPU memory; cache-first placement 56.2 tokens/s, 0.24 s, 12.9 GB. Quality scores 38/40 and 37/40 respectively. Earlier slower stock numbers were withdrawn because concurrent disk activity contaminated them. Cache-first loading may take longer; the quality difference needs broader evaluation.

## Small GPU

RTX 3050 laptop 4 GB, 15.8 GB RAM, SSD, Ojon IQ2_S/Q6_K 12.9 GB Ornith 35B: 15 tokens/s warm, 11 cold; first token 1.4 s warm and 20 s on first request. Reported VRAM 2.4 GB. Disk reads and task quality were not measured. This is not a general 35B-on-4GB promise.

## Agent serving

November 24 development service on RTX 4060 Ti 16 GB, Ornith 35B IQ4_XS, 10 GB expert cache, 16k context, two slots: a repeated approximately 2,900-token system prompt reused 2,874 tokens and evaluated 33. Warm first token averaged 0.30 s versus 6.1 s with changed prefixes. Two warmed clients delivered 90.3 tokens/s combined versus 63.3 for one, with first-token times 0.27 versus 0.22 s. Prompt reuse and parallel serving are also available in other compatible engines.

## Compare on your own machine

Keep the model file, hardware, context, prompt corpus, output budget and sampling settings identical. Measure quality, startup, warm/cold throughput, first-token latency and peak RAM/VRAM. For agents include all planning requests, tool calls, retries and total task completion time. Do not interpret synthetic schema bytes as model token savings.

For the B60 constrained-memory comparison, the cache-on settings were `--n-cpu-moe 8 --moe-cache-mib 3072 --flash-attn on -b 2048 -ub 2048`. The automatic planner must still be tested separately from this hand-tuned configuration. See the [command reference](REFERENCE.md) and [reproduction guide](maintainers/REAL_MODEL_ACCEPTANCE.md).


## Measured expert tuning (development source)

The offline `expert-tune` command selects CPU expert share and SSD prefetch depth from caller-supplied paired measurements. It requires three comparable trials per policy, matching outputs, measured host/device peaks within the supplied limits, at least 5% lower median elapsed time, and no paired trial more than 2% slower. It does not launch a model or collect measurements. It never changes expert routing automatically; approximate routing still requires explicit opt-in.

    twarok expert-tune evidence.txt --save-profile profile.txt

The version-1 evidence file is canonical ASCII with a final newline. Its first line is `twarok-expert-tuning-v1`; its second line contains four space-separated lowercase SHA-256 fingerprints (complete model, backend/runtime, hardware/driver, workload/settings) followed by host and device limits in bytes. Its third line is the number of candidates (0-32). Each subsequent line is one policy: CPU share in units of 1/65536, prefetch depth, then three sets of elapsed microseconds, peak host bytes, peak device bytes and output-match flag (0 or 1). The baseline comes first. New profiles are only saved for qualifying improvements; an existing profile is never overwritten. Reuse requires matching the complete measurement scope and verifying backend support. These are offline recommendations, not automatically attested measurements or speed claims.

On Windows, the current native backend uses the OS file cache for mapped experts rather than the explicit POSIX RAM arena. Memory plans distinguish that estimate from a native allocation.

## Intel non-contiguous expert views (development source)

The SYCL backend now runs F32 SCALE of a non-contiguous source into a contiguous destination on the GPU, instead of falling back to CPU. Contiguous SCALE is unchanged; unsupported strided in-place operations remain rejected. The local functional change is pinned separately from the original native revision. The small opt-in `tests/intel_strided_scale.cpp` probe passed on Intel Arc Pro B60 (contiguous and strided tensors, offset, exact reference output, source unchanged). A Qwen2.5-0.5B Q4_K_M inference smoke also passed on the rebuilt SYCL backend. These are correctness checks, not a new Inkling throughput measurement. The existing alpha download is unchanged.

The trellis reference now implements one complete coded linear operation (six coding rates, normalized Sylvester/Paley transforms, fused parts, scaling and optional gather permutations). It requires caller-supplied code and side buffers; it is not native GGUF model execution or an optimized accelerator kernel.

For CPU-only file-backed qualification, the development command reads just one
coded matrix and its side tensors from a single GGUF file:

    twarok trellis-linear model.gguf --weight blk.0.ffn_up.weight --input vector.json

The input file is a JSON array of finite numbers. Output is a JSON vector.
This reference command limits work to 8,388,608 coefficients and dimensions
of at most 65,536, rejects split trellis files and invalid side buffers, and
streams coded matrix tiles through a bounded 64 KiB read buffer instead of
loading the entire coded matrix. It does not load other model weights,
allocate GPU memory or generate tokens.
It is a correctness tool, not full NariQ model inference.

### Owned expert sweep (development source)

On Windows, `twarok expert-sweep --help` describes an explicit, serial six-launch
comparison of the baseline (zero CPU share, zero SSD prefetch) and one chosen
candidate. It requires a positive native expert cache on SYCL or Vulkan,
exact routing, a fixed placement fingerprint, three paired long-decode trials,
matching outputs and token counts, and explicit memory limits. The sweep
stops immediately on a cross-trial output, token-count or placement mismatch.
The result is provisional: owned child peak RSS is measured, but GPU memory has only ready/end
snapshots. It cannot create a persistent qualified profile or automatically
alter serving settings. Do not run it on a GPU serving another workload.

The current Windows native backend has no explicit RAM arena; the sweep therefore requires zero SSD prefetch and compares CPU share only. It does not claim to measure an inactive prefetch path.
