<p align="center">
  <img src="assets/brand/twarok_banner_green_v1.png" alt="TWAROK — Local AI Inference Engine" width="100%">
</p>

<img src="assets/brand/twarok_icon_green_transparent_v1.png" alt="Twarok emblem" width="88" align="right">

# Twarok

**Run a 35B mixture-of-experts model on one Intel Arc card. One command.**

Windows first · Intel Arc, NVIDIA and plain CPU · OpenAI-compatible API · every number below was measured, and you can re-run it.

<p>
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#speed">Speed</a> ·
  <a href="#linux-cpu-and-what-is-not-there-yet">Linux</a> ·
  <a href="#why-twarok">Why Twarok</a> ·
  <a href="#hardware">Hardware</a> ·
  <a href="#quality">Quality</a> ·
  <a href="#limits">Limits</a> ·
  <a href="docs/REFERENCE.md">Reference</a>
</p>

![Rust 2021](https://img.shields.io/badge/Rust-2021-26775c?style=flat-square)
![Engine base](https://img.shields.io/badge/engine-llama.cpp%20v0.8.0%20base-168b5e?style=flat-square)
![Model-free tests](https://img.shields.io/badge/model--free%20tests-119%20passing-168b5e?style=flat-square)
![Status](https://img.shields.io/badge/status-release%20candidate-36454f?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-168b5e?style=flat-square)

**Ornith-1.5-35B-A3B (a Qwen3.5-class MoE: 256 experts, 8 active) decodes at 85 tokens/s on a single Intel Arc Pro B60, from a 20 GB GGUF, with 32 GB of system RAM, on Windows.** You type one command. Twarok reads the model file, looks at your GPUs and RAM, decides where every layer goes, and serves it on an OpenAI-compatible port. The decisions are printed before anything loads, and the receipt shows the arithmetic.

Twarok is the serving runtime of the Kalponic Studio suite: a Rust host around a pinned fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that adds a GPU expert cache for sparse MoE models, a placement planner that works from GGUF headers alone, and a machine check that tells you what fits before you wait for a load.

**Open by default.** The code, the engine source lock, the benchmark receipts, the quality prompt set, the bundle recipes and the measurements that did not go our way are all published here. If you can run it, you can check it.

## Quick start

Download the bundle for your GPU from Releases, unzip it, download a GGUF (the model is a separate download; the 35B below is 21.7 GB), and run:

```powershell
twarok doctor --model path\to\model.gguf       # what this machine can run, one verdict per line, loads nothing
twarok run path\to\model.gguf                  # decides backend, device, placement and profile, prints them, serves
curl.exe http://127.0.0.1:8098/v1/models          # the served model id, as the engine advertises it
curl.exe http://127.0.0.1:8098/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"<id from /v1/models>\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}"
```

| Bundle | For | Contains |
| --- | --- | --- |
| `twarok-<version>-windows-x86_64-vulkan.zip` | Intel Arc, NVIDIA, AMD through the Vulkan driver you already have | `twarok.exe`, `llama-server.exe`, engine libraries (21 MB) |
| `twarok-<version>-windows-x86_64-sycl.zip` | Intel Arc through Level Zero; fastest for dense models and speculative decoding | the same plus the fifteen oneAPI 2026.1 runtime libraries it needs (150 MB, nothing to install) |
| `twarok-<version>-linux-x86_64.zip` | Linux x86_64 CPU-only host | `twarok`, `llama-server`, 20 native CPU engine libraries (25.5 MB) |

Both bundles were extracted to an empty folder and run with nothing but `System32` on `PATH`. If `doctor` says `FAIL`, the line beside it says what to change. Building from source is in the [reference](docs/REFERENCE.md#quick-start).

## Speed

Measured on the hardware below with greedy decoding, real text prompts, 256 generated tokens, three runs each. Receipts are kept per run. The planner's choice was run from the release bundle, not from a developer build.

**Ornith-1.5-35B-A3B Q4_K_M (21.7 GB, 20,697 MiB on disk), Intel Arc Pro B60 24 GB, Vulkan**

| placement | who chose it | decode | first token | identical output across runs |
| --- | --- | ---: | ---: | --- |
| all 41 expert layers on the GPU, direct I/O load | `twarok run`, from the headers | **84.3 to 84.7 tok/s** | 0.17 s | yes, 3 of 3 |
| stock llama.cpp `--fit`, same card, same file | stock | 84.7 tok/s | | |
| 8 expert layers in host RAM + 3 GiB GPU expert cache | hand-tuned, cache on | **63 to 67 tok/s** | 0.57 s | yes, equal to cache off |
| same layers in host RAM, stock llama.cpp, best flags | stock | 52.5 tok/s | | |

Read it honestly. **When the model fits the card, Twarok equals stock llama.cpp**; the planner's value is that it finds that placement from the file alone. **When the model does not fit, the expert cache is worth 20 to 28 %** on the same card with the same answers (63 to 67 against 52.5). That cache runs on Vulkan, so it works on Intel cards, which the ROCm- and CUDA-based engines do not target.

**Which file for which card.** Same model, four quantisations, measured where they run. On a card that holds the whole file, the Vulkan kernel's cost per weight decides the speed, not the size; size decides only when the card cannot hold the file.

| card | file (experts / rest) | size | placement | decode | quality (20 prompts) |
| --- | --- | ---: | --- | ---: | ---: |
| Arc Pro B60 24 GB | Q4_K_M | 21.7 GB | all on the GPU | **85 tok/s** | 16 |
| Arc Pro B60 24 GB | IQ4_XS / Q6_K (Ojon) | 19.7 GB | all on the GPU | 73 tok/s | **18** |
| Arc Pro B60 24 GB | IQ3_XXS / Q6_K (Ojon) | 14.9 GB | all on the GPU, 14.0 GB used | 76 tok/s | 17 |
| Arc Pro B60 24 GB | IQ2_S / Q6_K (Ojon) | 12.9 GB | all on the GPU, 12.1 GB used | 55 tok/s | 16 |
| RTX 4060 Ti 16 GB | Q4_K_M | 21.7 GB | 20 expert layers on the CPU, 2 GiB cache | 18 tok/s | 17 |
| RTX 4060 Ti 16 GB | IQ4_XS / Q6_K (Ojon) | 19.7 GB | same placement | **22 tok/s** | **19** |
| **RTX 3050 laptop 4 GB, 15.8 GB RAM, SSD** | IQ2_S / Q6_K (Ojon) | 12.9 GB | `--memory-profile ssd-vram-tiered`: memory-mapped, dense on the card, the OS pages experts in from the SSD (disk reads not measured) | **15 tok/s** warm, 11 cold | pending |

The laptop row is a physical measurement on a 4 GB card: first token 1.4 s warm and 20 s on the very first request while pages load, outputs identical across runs, 2.4 GB of VRAM in use. Where the file does not fit, fewer expert bytes win (the RTX rows); where it fits, Q4_K is the fastest kernel and IQ3_XXS the best small file. The emulated card-class rows that stood here before are kept in the engineering record, not in this table.

**Which file still works as an agent.** Speed is the easy half; the small files also have to do real work. Each cut below served the same Ornith-1.5-35B-A3B on the B60 (all on the GPU, 32k context, two slots) and ran three suites on 2026-11-04: Dolil, our local coding agent, on eight real repository tasks (edit, test, rename, count, read); a fixed 25-problem slice of MATH-500 (thinking on, 8192-token cap, one sample); and the 20-prompt Twarok set with code executed. One sample per problem, so differences of two or three are inside the noise; the shape across suites is the signal.

| suite | ojon-iq4xs-exps-q6k (19.7 GB) | q4_k_m (21.7 GB) | iq3xxs-exps-q6k (14.9 GB) | iq2s-exps-q6k (12.9 GB) | iq2s-exps-q4k-dense (12.5 GB) |
| --- | --- | --- | --- | --- | --- |
| Dolil agent suite (8 tasks) | **8/8** | **5/8** | **4/8** | **5/8** | **6/8** |
| MATH-500 fixed 25 | **22/25**, median 1203 tok | **21/25**, median 1494 tok | **19/25**, median 1214 tok | **20/25** | **20/25** |
| Twarok 20-prompt set | **15/20** | **15/20** | **18/20** | **18/20** | **17/20** |

Read it the same way as the speed table. The IQ4_XS expert cut keeps the full agent (8/8, 22/25) at 19.7 GB. Each step down costs agent reliability before it costs math: IQ3_XXS and IQ2_S both lose half the Dolil tasks on tool discipline (malformed calls, answering without reading, forgetting to write the result) while MATH drops only two or three. Round 5 (IQ2_S experts with a Q4_K dense part, 12.5 GB) matched the IQ2_S / Q6_K file on all three suites, so below 13 GB the dense quant is not the lever; the expert quant is. Receipts: `receipts/2026-11-04/rounds_realtask_20261104.jsonl` (the ledger) and the `quality_rounds_*.jsonl` files beside it. Caveat recorded with the ledger: the Dolil build used for the rounds (2b2674b) has a harness bug that turned some RENAME failures into internal errors; it is pinned so the rounds stay comparable.

**Dense 4B control model (Qwopus 3.5-4B Q4_K_S), Intel Arc Pro B60, from the SYCL bundle**

| mode | decode |
| --- | ---: |
| flash attention, 2048-token batches | 93 tok/s |
| plus native MTP speculative decoding | **133 to 153 tok/s** |

Speculation on this card is a speed story, not a parity story: one run in three produced a different 256-token continuation with or without it, because the SYCL backend is not bit-stable at that length. The quality set below is how that gets judged.

## Linux (CPU, and what is not there yet)

The Linux build is CPU-only today (`twarok-<version>-linux-x86_64.zip`, 25.5 MB, containing `twarok`, `llama-server` and 20 native CPU engine libraries). It unpacks offline with executable permissions intact:

```bash
unzip twarok-0.1.0-linux-x86_64.zip
./bin/twarok doctor --model path/to/model.gguf
./bin/twarok run path/to/model.gguf
```

**Measured on a 4-core CPU host (24 GB RAM, Ubuntu 24.04, no GPU), 2026-11-05:**

- **Model**: Ornith-1.5-35B-A3B IQ2_S / Q6_K (12.9 GB GGUF, 256 experts, 8 active).
- **Speed**: **5.0 tok/s** decode on 4 physical CPU threads (`-t 4`); 3.2 tok/s sustained over a long agent run.
- **First-token latency**: 1.84 s in the managed first-token gate (Qwen 0.5B control); 1.8 to 2.2 s warm on the 35B MoE.
- **RAM footprint**: 14.8 GB allocated for the 12.9 GB file, leaving > 8 GB free headroom on a 24 GB host.

**What is not there yet on Linux:**

1. **GPU acceleration archives**: No Vulkan or SYCL packages are distributed for Linux yet. The bundled engine uses `libggml-cpu.so`.
2. **GPU memory counters**: Host GPU enumeration on Linux reads sysfs DRM cards (`/sys/class/drm/card*/device`) and `vulkaninfo` when present, but does not read live per-process VRAM allocations or operating-system counters like the Windows DXGI/D3D12 monitor.
3. **MoE GPU cache**: Because inference runs on CPU on Linux today, the GPU expert cache is disabled and all active expert layers execute in system RAM.

## Routing trace diagnostics

For an existing native `LLAMA_MOE_TRACE` file, `twarok route-trace --trace routing.txt --experts 256 --cache-entries 32 --segment-callbacks 64` reports per-layer expert reuse and the maximum fixed-set coverage with perfect hindsight. It reads only the bounded trace file and does not load model weights. The oracle number is a **non-causal upper bound**, not a runtime cache hit rate, projected tokens/sec or the official paper metric. Without trace request boundaries, segments are windows of routing callbacks per layer, not individual user requests.

## Why Twarok

| | Twarok | Avalon | Strata | Project Maya |
| --- | --- | --- | --- | --- |
| GPU vendors | **Intel Arc (Vulkan and SYCL), NVIDIA, AMD via Vulkan, CPU** | AMD ROCm, NVIDIA | NVIDIA first | NVIDIA, AMD; Windows experimental |
| Expert cache for MoE on Intel | **yes, on Vulkan** | no Intel backend | no Intel backend | no native Intel backend |
| Placement | **planned from the GGUF headers, printed before loading, receipt with the arithmetic** | tuned per model by its author | auto-tunes | measures and auto-tunes |
| Machine check before loading | **`twarok doctor`: engine, each GPU with an OS cross-check, RAM, the plan** | | | |
| First-class OS | **Windows**; Linux CPU verified | Linux | Linux, desktop app | Linux; Windows experimental |
| Headline model class | 35B-A3B on one 24 GB card | 125B MoE on one 20 GB card + 64 GB RAM | 125B class | 321B to 748B |
| Claims | measured on three cards we own, receipts in the repo, stock A/B on the same card | measured by its author, plus a user-reported table | measured by its author | user-reported table |

Avalon, Strata and Maya are excellent at what they target: the biggest models on NVIDIA and AMD. Twarok exists for the box they do not serve: an Intel Arc card, a Windows desktop, 32 GB of RAM, and a model that should just run. If you have a 4090 and 128 GB, use them. If you have a B570, a B580 or a B60, this is the engine written for you.

**Two things Twarok does that the others do not**

1. **It tells you the truth about your GPU before it loads.** The Intel Vulkan driver reports the same free VRAM whether or not another process holds the card (23.6 GB free while 20.9 GB were in use, measured). `doctor` prints the engine's figure next to the operating system's counter and warns when they disagree, so a plan is never computed against memory that is not there.
2. **It refuses to claim speed it did not measure.** Every number in this file has a receipt row with the flags, the output hashes and the memory used, published under [`receipts/`](receipts/2026-11-04/). Where Twarok equals stock, the README says so.

## Hardware

What the numbers above were measured on. Nothing exotic, and no flagship card.

| part | what we have | why it matters |
| --- | --- | --- |
| GPU | **Intel Arc Pro B60 24 GB** (Battlemage, 456 GB/s), Vulkan and oneAPI 2026.1 SYCL | holds the dense weights, the KV cache and the hot experts |
| second GPU | NVIDIA RTX 4060 Ti 16 GB (288 GB/s, PCIe x8) | used for separate jobs, not layer splits: splitting a dense model across both measured 20 to 40 % slower |
| CPU | AMD Ryzen 7 7700X, 8 cores | computes the experts that do not fit on the GPU |
| RAM | 32 GB DDR5 | a 2 GiB floor is kept free; everything else is for models (direct-I/O loads keep the working set under 1 GB) |
| disk | NVMe | the model is streamed from it with direct I/O, no page-cache thrash |
| OS | Windows 11 | the release bundles are built and tested here first |

## Quality

Speed without the same answers is a bug. Twarok ships a 20-prompt set, five each of code, reasoning, Bengali and tool use, graded without an LLM judge: generated functions are executed against fixed cases, final answers are matched exactly, Bengali replies are checked for script and keywords, tool calls for name and arguments. `scripts/quality_eval.py` runs it against any OpenAI-compatible server and compares two configurations prompt by prompt, pass and output hash.

First run on Ornith, all-GPU: code 5/5, tool use 5/5, reasoning 3/5, Bengali 2/5, every prompt repeat-stable. The full cache-off versus cache-on versus stock table, and speculation on versus off, is the next release gate and will be published here with the receipts.

## What is inside

- **`twarok run`**: one command from a GGUF to a served model. Probes the engine, reads the headers, picks backend, device, layer placement, memory profile and context, prints each decision, then serves through the managed path with preflight, receipts and a watchdog.
- **`twarok doctor`**: a read-only machine check with one verdict per line and a fix beside every failure.
- **`twarok io-probe`**: opt-in bounded buffered file reads to calibrate the future NVMe expert tier. Reports read rate and p50/p95 per-read latency; it does not load weights into a model, measure physical SSD transfers or accelerate inference yet.
- **`gpu-moe-hot`**: the planner for sparse MoE models. The fewest host-resident expert layers that fit, all spare VRAM as a GPU expert cache, capped at the 80 % coverage the measurements showed is the knee. Explained with the real numbers in [docs/HOT_EXPERTS.md](docs/HOT_EXPERTS.md).
- **An OpenAI-compatible gateway** with bounded admission, disconnect-safe slots, streaming, embeddings and an optional controller-bound grant.
- **A pinned engine**: 3,517 native source files from the Kalponic fork of llama.cpp, locked by hash, importable and verifiable without network access.

Everything else, every flag and route, is in the [technical reference](docs/REFERENCE.md).

## Limits

- Three cards measured, all ours: the Arc Pro B60, the RTX 4060 Ti, and a 4 GB RTX 3050 laptop. Reports from other cards are welcome and will be listed as reported, not verified.
- No multi-GPU speedup. Splitting one model across two cards is slower on this hardware; the second card is for a second job.
- The expert cache helps only when the model does not fit the card. When it fits, Twarok equals stock llama.cpp and says so.
- SYCL on the Arc is faster for dense models and speculation, slower and not bit-stable for this MoE; `run` picks Vulkan for MoE models for that reason.
- The only physical small card measured so far is a 4 GB NVIDIA laptop; no 10 or 12 GB Intel card has been measured yet. Under 12 GB the file must be a smaller expert quant and, on 4 GB, experts page from the SSD.
- Windows is first. Linux has verified CPU builds and tests; Linux GPU bundles are not published yet.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml, the engine everything here stands on. Twarok's native tree is a pinned fork rebased on upstream v0.8.0.
- Intel's oneAPI, Level Zero and Arc driver teams, and the Arc community benchmarks that set the bar.
- [Avalon](https://github.com/freriadoc/Avalon), [Strata](https://github.com/Niko1221/Strata) and [Project Maya](https://github.com/mw00/project-maya), for showing what one model, one card and one honest number can do.
- The model authors whose GGUFs were used for measurement.

## License

[MIT](LICENSE). The pinned native engine is a fork of llama.cpp and ggml, also MIT, with their notice kept inside `engine/native`. Model files are not part of this repository and keep their own licenses.

---

<p align="center"><sub>Twarok is part of the Kalponic Studio suite. Serving is here; orchestration across machines is <a href="https://github.com/jony100200/Kolpona/tree/main/Ongon">Ongon</a>'s job. Development history: <a href="CHANGELOG.md">CHANGELOG</a>.</sub></p>
