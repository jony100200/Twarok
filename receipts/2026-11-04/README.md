# Receipts, 4 November 2026

One JSON line per measurement. Fields are the server's own `timings` (decode and prompt tokens per second, prompt
milliseconds), the SHA-256 of the generated text (the text itself is not published), peak working set, and the exact
flags. Machine: Intel Arc Pro B60 24 GB and NVIDIA RTX 4060 Ti 16 GB on a Ryzen 7 7700X with 32 GB DDR5, Windows 11;
the laptop rows come from an RTX 3050 Laptop 4 GB with 15.8 GB RAM. Engine: the pinned KS fork at the commit named in
`engine/source-lock.json` of the Twarok commit that published the file. Local paths are reduced to file names.

| file | what |
| --- | --- |
| `bench_2026-11-04.jsonl` | decode probes through the day (3x256 greedy) |
| `ornith_8081_ab_20261104_0951.jsonl`, `..._1221.jsonl` | six agent-server placements on the B60; the 4-slot run |
| `ornith_cut_ab_rtx4060ti_20261104_1117.jsonl` | Q4_K_M vs IQ4_XS cut on the RTX, matched offload |
| `ornith_cut_ab_b60-allgpu_20261104_1215.jsonl`, `..._smallcuts_20261104_1412.jsonl` | all files fully resident on the B60 |
| `quality_*.jsonl` | the 20-prompt quality set per configuration (pass flags and hashes) |
| `moe_cache_replay_20261104.csv` | routing-trace replay: hit rate vs cache size, LRU vs pinned |
| `ornith_vk_perf_lasttoken_optable.txt` | per-op Vulkan profile medians, all-GPU decode |
| `first_token_gate_vulkan_bundle_{cpu,rtx4060ti}_20261104.json` | `first_run_acceptance.py --model ... --execute-model`: the Vulkan bundle's own engine served a 0.8B model once directly and once through the gateway with matching output, on the CPU and on the RTX with GPU evidence |

Model files: `Ornith-1.5-35B-Uncensored-Q4_K_M.gguf` (sha256 081fa0ba...85bc9) and the Ojon cuts named in each row;
the cuts' recipes carry their own hashes.
