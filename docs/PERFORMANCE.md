# Performance on consumer hardware

These are **historical development measurements**, not guarantees for the planned CPU alpha or current unqualified package.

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
