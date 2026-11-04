<p align="center">
  <img src="assets/brand/twarok_banner_green_v1.png" alt="TWAROK — Local AI Inference Engine" width="100%">
</p>

<img src="assets/brand/twarok_icon_green_transparent_v1.png" alt="Twarok emblem" width="88" align="right">

# Twarok

**Local-first inference serving, built in Rust.**

Twarok is the inference and serving component of the Kalponic ecosystem. This repository contains its standalone Rust host: a bounded OpenAI-compatible HTTP gateway, native-backend management, GGUF inspection, device preflight and reproducible inference diagnostics. Model execution uses a llama.cpp-compatible native backend. The complete pinned KS native engine source now lives in `engine/native/` and can be built from this repository; the Rust service remains a separate serving layer.

![Rust 2021](https://img.shields.io/badge/Rust-2021-26775c?style=flat-square)
![Development](https://img.shields.io/badge/status-in%20development-36454f?style=flat-square)
![Model-free tests](https://img.shields.io/badge/model--free%20tests-79%20passed-168b5e?style=flat-square)

> **Development status:** The Rust gateway, Windows native CPU build, Linux hosted CPU compilation and an opt-in local CPU GGUF transport smoke have been verified. Model semantics, repeatable performance and Intel SYCL/CUDA/Vulkan inference remain separate gates. No public product release has been published.

Development history: [Development changelog](CHANGELOG.md). Benchmark and release claims remain gated by the [real-model acceptance guide](docs/REAL_MODEL_ACCEPTANCE.md).

## Why Twarok?

| Capability | What it provides |
| --- | --- |
| **Local HTTP gateway** | OpenAI-compatible model discovery, chat/completions, embeddings and streaming SSE. |
| **Controller-bound serving** | Optional expiring execution grant binds the upstream, exact model and concurrency to a trusted local controller. |
| **Bounded admission** | Configurable concurrent-request limit, request-size ceiling and no unbounded queue. |
| **Lifecycle safety** | Releases slots on disconnect, detects upstream failures and stops stalled streams. |
| **Native backend control** | Explicit CPU, SYCL, Vulkan or CUDA backend selection with conservative device preflight. |
| **KS serving features** | Opt-in persistent disk prompt cache, idle sleep, adaptive speculation, prompt reuse and `/v1/decision` scoring for a managed backend, each verified against the native binary before launch. |
| **GGUF inspection** | Bounded model-header inspection without loading tensors. |
| **Evidence over assumptions** | Opt-in direct-versus-gateway benchmarks, native timing fields and guarded smoke runs. |

Twarok **serves inference**; [Ongon](https://github.com/jony100200/Kolpona/tree/main/Ongon) is responsible for higher-level model placement, resource allocation and orchestration. Twarok does not pool physical RAM across machines, implement its own GPU kernels or claim an inference-speed improvement merely from using Rust.

## Native source migration

Twarok has a locked inventory of **3,517 native source/build files** from the
maintained KS fork, including CPU, SYCL, CUDA and Vulkan backends. It is recorded
in [`engine/source-lock.json`](engine/source-lock.json). **All 3,517 pinned
source files are imported** into [`engine/native/`](engine/native/).
Independent verification confirms 3,490 original source blobs and the two
approved privacy replacements, recorded in
[`engine/source-manifest.json`](engine/source-manifest.json).

The full source integrity, local Windows CPU `llama-server` build and hosted
Linux CPU `llama-server` compilation gates have passed, along with nine
local model-free KS regressions. The Linux build completed in
[hosted acceptance run 41420311696](https://github.com/jony100200/Twarok/actions/runs/41420311696),
which also passed Linux/Windows Rust acceptance and source-integrity checks.
Actual GGUF model-output and GPU parity remain separate acceptance gates.

The source integrity check and import safety tests run without models, GPU access,
user-specific paths or live services:

```sh
python scripts/verify_engine_snapshot.py
python scripts/engine_parity.py
python -m unittest discover -s scripts -p "test_*.py"
```

The [portable importer](scripts/import_native_engine.py) accepts an explicitly
provided Git checkout or authenticated remote URL. A separate
[private source-bundle importer](scripts/import_native_bundle.py) independently
verifies the frozen source inventory, hashes, and two approved privacy
substitutions. Both are read-only by default.

The [manual cloud migration workflow](.github/workflows/native-source-migration.yml)
accepts a successful private KS baseline run ID and downloads only its
sanitised, short-lived source artifact using a repository-scoped Actions-read
credential. It validates the entire bundle, compiles the imported CPU engine,
runs KS regressions and Rust acceptance, and commits only after every gate
passes. Current import status is recorded in
[`engine/source-manifest.json`](engine/source-manifest.json).
See [engine migration status](engine/README.md).

## Quick start

**Requirements:** Rust and Cargo (edition 2021). A compatible native inference server is required only for commands that connect to or launch a real model.

### One command: run a model

```sh
twarok run path/to/model.gguf --server path/to/llama-server
```

`run` probes the engine, reads the GGUF headers, and decides the backend,
device, layer count and memory profile from measured rules (a sparse MoE goes
to Vulkan with the `gpu-moe-hot` plan; a dense model that fits is fully
resident; otherwise the native `--fit` tiered profile places it; no GPU means
CPU). It prints one line per decision before loading anything, then serves on
`127.0.0.1:8098` through the same preflight, receipts and watchdog as
`managed`. Add `--plan-only` to see the decisions without loading, `--backend`
or `--device` to override one, `--context-size` to change the 8192 default.
If `--server` is omitted it uses `TWAROK_SERVER` or a `llama-server` beside the
`twarok` executable (the bundle layout). Limit: the free-VRAM figure comes from
the engine's device listing, which on some drivers does not reflect memory held
by other processes; the native allocation is the final check.

Build from the repository root:

```sh
cargo build --release --locked
cargo test --locked --all-targets
```

### Proxy an already-running model

Start an existing native inference server on `127.0.0.1:8080` independently. Then launch Twarok:

```sh
cargo run --release --locked -- serve \
  --listen 127.0.0.1:8098 \
  --upstream http://127.0.0.1:8080
```

On Windows PowerShell, use a single-line command; the example above uses Unix shell line continuations.

Check the local gateway:

```sh
curl http://127.0.0.1:8098/twarok/v1/health
curl http://127.0.0.1:8098/twarok/v1/ready
curl http://127.0.0.1:8098/twarok/v1/stats
```

`health` describes the gateway process; `ready` confirms upstream model-list reachability (and the granted model ID, when configured), **not** successful token generation.

### Optional controller-bound serving

Ongon can supply a trusted, local `twarok.execution_grant.v1` JSON file with a node ID, lease ID, exact model ID, model and engine digest claims, issued/expiry Unix milliseconds (maximum one-hour lifetime), upstream base URL and concurrency ceiling. The grant is installed by the controller, **not accepted from an HTTP client**.

```sh
twarok grant-check --file path/to/grant.json --upstream http://127.0.0.1:8080
twarok serve --listen 127.0.0.1:8098 --upstream http://127.0.0.1:8080 --grant-file path/to/grant.json
```

Requests for another model or with an expired grant are refused; granted readiness checks for the exact advertised model. The file is loaded when serving starts, is **not** automatically renewed and does not prove model-file hashes, GPU leases or token generation. Without `--grant-file`, the existing standalone proxy works as before. Ongon still owns placement and native worker lifecycle.

### Ask the machine first

```sh
twarok doctor --server path/to/llama-server --model path/to/model.gguf
```

One screen, four verdicts, nothing loaded: the engine (found, probed, which
planner flags it has), every GPU the engine lists next to the VRAM the
operating system says is in use, host RAM, and the placement `twarok run`
would choose for the model with the host RAM it needs. The OS figure is the
cross-check for the engine's own free-VRAM number: when another process holds
the card and the engine still reports it empty, `doctor` says so and marks the
plan as computed against a stale figure. Each line starts with `OK`, `WARN`
or `FAIL`; a `FAIL` line carries a one-line fix and the exit code is 1. Add
`--json` for the `twarok.doctor.v1` record, `--upstream URL` to also check a
running server, `--context-size` to size the KV estimate. Without `--server`
it looks for `TWAROK_SERVER` or a `llama-server` beside `twarok`.

### Inspect and validate before loading

Measure current memory pressure first, without launching or disturbing models:

```sh
twarok memory --sample-ms 1000
```

The read-only Windows/Linux JSON reports physical RAM available, system commit
and its headroom, plus a one-second paging activity sample. Windows reads OS
commit and PDH page I/O counters; Linux reads `/proc/meminfo`, `/proc/vmstat`
and memory PSI. These are different OS counters, not identical metrics across
systems. High commit usage does **not** imply an equally large physical working
set, and page reads can come from mapped files rather than the pagefile.
Missing counter values remain null. The command never reads model weights,
collects process names or changes OS memory settings. Run before and after
one explicitly owned model-loading experiment to compare the difference.

```sh
twarok inspect path/to/model.gguf
twarok probe --server path/to/llama-server
twarok check --server path/to/llama-server --model path/to/model.gguf --backend cpu
```

These checks do not load model weights. GPU selection fails closed if required native flags, device enumeration or available memory cannot be verified.

### Run an explicitly owned backend

#### Optional SSD + dedicated-VRAM launch profile

Use an existing GGUF on a **local SSD/NVMe**, a native server with GPU support,
and a known GPU ID from `twarok probe`. Test the available RAM, commit budget,
VRAM budget and required native flags **without loading the model**:

```sh
twarok check --server path/to/llama-server --model path/to/model-on-ssd.gguf --backend vulkan --device Vulkan0 --gpu-layers 99 --memory-profile ssd-vram --for-smoke
```

Only after a passing preflight, opt into the same profile on a separately owned
model launch (`managed` or `smoke --execute`):

```sh
twarok managed --server path/to/llama-server --model path/to/model-on-ssd.gguf --backend vulkan --device Vulkan0 --gpu-layers 99 --memory-profile ssd-vram
```

This profile requests memory-mapped weights (`--load-mode mmap`), lazy mode
`auto`, GPU KV offload with Q8 K/V cache and Flash Attention, one parallel
slot, and a disabled in-RAM prompt cache. It requires at least 4 GiB of
available system RAM **plus a bounded model-staging allowance** (up to another
4 GiB), conservative Windows commit headroom, and selected-GPU
free VRAM greater than the model file size plus a 1 GiB reserve. It checks
supported flags against the **exact selected binary** and rejects a launch
when a requirement is missing; the existing `standard` default is unchanged.

**SSD placement is a prerequisite, not automatic:** this does not move model
files, attest physical storage type, promise GPU-only execution or combine
separate GPUs' VRAM. Driver allocations may still use shared system memory.
Q8 KV may change model output; benchmark correctness and memory use before
keeping this setting. `ssd-vram-no-host` is a separate experimental opt-in
which also requests `--no-host`; it can be slower or fail on some backends.
Keep an unmodified standard profile as the rollback. No existing LM Studio
model or unmanaged worker is modified.

For an **oversized model** that cannot be placed entirely in one GPU's free
VRAM, use the separate `ssd-vram-tiered` profile. It takes advantage of the
native backend's automatic GPU layer fit rather than assuming the whole GGUF
must fit in VRAM. **Do not specify GPU layers**: the profile requires
`--gpu-layers 0` (the CLI default) and omits `--n-gpu-layers` from the
native command so the native `auto` default can take effect. Explicitly
select one supported GPU. Start with a *read-only check*:

```sh
twarok check --server path/to/llama-server --model path/to/model-on-ssd.gguf --backend vulkan --device Vulkan0 --memory-profile ssd-vram-tiered --for-smoke
```

It validates actual backend `--fit` support, mmap and Q8 KV flags, the
selected GPU's reported available memory (including a reserve), at least
4 GiB host RAM reserve plus up to 4 GiB model staging, and bounded Windows
commit headroom. The receipt reports when the GGUF file is larger than the
safe GPU weight budget; **this is not a prediction of working fit or speed**.
File bytes can undercount sharded models. Mapped SSD pages can generate
significant disk I/O when models exceed RAM and VRAM. Do not mistake
file-backed pages for actual system memory saved.

Only after verifying a controlled test model, use the same mode on an
explicitly owned `smoke --execute` or `managed` launch. For smoke, specify
`--max-model-mib` to allow the selected model size (tiered mode permits up
to 262144 MiB; ordinary smoke stays limited to 4096 MiB). Confirm
GPU offload, working-set and commit measurements, token speed, and answer
quality. The model is not downloaded, moved or loaded by `check`. Native
`--fit` alone is not an expert cache; see the separate opt-in native MoE
profile below. Ongon continues to own machine-wide scheduling and leases.

#### Planned hot-expert placement for a sparse MoE on one GPU

`gpu-moe-hot` is for a Mixture-of-Experts GGUF that *almost* fits one GPU.
Twarok reads the tensor headers (never the weights), sums the routed-expert
bytes per layer, estimates the f16 KV cache for the requested context from
the attention geometry, and picks the **fewest leading expert layers** that
must stay in host RAM so that the remaining weights, a native GPU expert
cache for those layers (80 % of their bytes, rounded to 256 MiB), the KV
estimate and a 2 GiB reserve fit the GPU's reported free VRAM. It then
launches the native engine with `--n-cpu-moe N --moe-cache-mib C`,
`--flash-attn on`, 2048-token batches and direct-I/O loading. If every
expert layer in RAM would still not fit, it refuses and names the numbers.

```sh
twarok check --server path/to/llama-server --model path/to/moe.gguf --backend vulkan --device Vulkan0 --gpu-layers 99 --context-size 8192 --memory-profile gpu-moe-hot --for-smoke
twarok managed --server path/to/llama-server --model path/to/moe.gguf --backend vulkan --device Vulkan0 --gpu-layers 99 --context-size 8192 --memory-profile gpu-moe-hot
```

The preflight receipt (`twarok.gpu_moe_hot_preflight.v1`) records the header
sizes, the KV estimate and its source, the planned layer count, cache size
and GPU total, so a reader can check the arithmetic. The plan is pure
arithmetic on header-derived sizes; the native engine still owns allocation,
replacement and execution, and the owned-process memory watchdog applies.
Direct-I/O loading keeps the weights out of the OS page cache (no mmap
thrash on a busy desktop) but makes them private committed memory while they
stream to the GPU; the host-RAM gate accounts for the experts that stay
resident, not for GPU-resident weights. Hit rate, speed and output
correctness are measured separately with `smoke` or a benchmark harness.
Measured on an Arc Pro B60 with a 35B-A3B Q4_K_M model: the hand-tuned
equivalent (`--n-cpu-moe 8 --moe-cache-mib 3072`, flash attention, 2048
batches) decoded 63–67 tokens/s against 52.5 for the best stock llama.cpp
configuration on the same card, with byte-identical greedy output; the
profile's own plan for that card has not yet been run end to end.

#### Experimental adaptive MoE expert cache

For a sparse Mixture-of-Experts GGUF, `ssd-vram-moe-cache` activates the
**existing native SLRU GPU expert cache**, not a Rust GPU kernel. It keeps
MoE experts host-backed (`--cpu-moe`) with mmap loading, uses the same
native automatic dense-layer fit, and assigns the cache a conservative
**256–2048 MiB** budget from the selected GPU's reported free VRAM. At least
6 GiB is reserved for other GPU allocations before budgeting the cache.
Frequently reused experts remain in GPU cache slots; misses are uploaded
from host-backed pages, potentially faulting in data from the SSD.

Before launching, check that the exact selected native executable advertises
`--cpu-moe` and `--moe-cache-mib` in addition to the tiered flags, that
the GGUF header declares a valid sparse expert count, and that the OS/GPU
memory admission checks pass:

```sh
twarok check --server path/to/llama-server --model path/to/moe-on-ssd.gguf --backend vulkan --device Vulkan0 --memory-profile ssd-vram-moe-cache --for-smoke
```

This is opt-in. `check` never starts inference or changes an existing model.
An owned `smoke --memory-profile ssd-vram-moe-cache --execute` additionally
requires the native startup logs to report a **positive GPU cache allocation**;
an offered budget without a usable cache does not pass. Cache size is chosen
at startup, while native SLRU adapts which experts occupy the slots during
generation. During native **startup and inference** of an owned MoE-cache
process, a roughly one-second watchdog stops that child if physical RAM
falls below 2 GiB (`TWAROK_RAM_FLOOR_MIB` overrides the floor) or Windows commit headroom below 3 GiB; it never
interferes with other applications. Completed owned tests record native
cache hits, misses, calculated hit rate and uploaded MiB where the backend
emits its destructor counters. Startup failures report only an allowlisted
diagnostic class, never arbitrary native logs. Absent cache metrics stay
unknown; they must not be interpreted as zero misses. No runtime
cache-resizing or CPU/GPU overlap speedup is claimed. The engine can still run slowly with SSD misses
or fail if the native backend cannot allocate its buffers. Compare against
`ssd-vram-tiered` using the same GGUF, device and prompts before adoption.
On Windows, mmap-backed model loads can rapidly consume physical RAM as
file-backed pages are faulted in; successful admission is not a guarantee
that available RAM will remain stable. Do not bypass a watchdog stop merely
to complete a comparison.

For **owned smoke tests**, the same conservative RAM and Windows commit gate
also applies to the standard baseline, preventing a comparison from starting
a model when another program has consumed the memory budget. This cannot
control other applications or replace Ongon's fleet-wide admission authority.
Use `twarok check --memory-profile standard --for-smoke` to test the baseline's
headroom **without starting a model**. An unsuccessful check must not be
bypassed merely to obtain a benchmark result.

```sh
twarok managed \
  --server path/to/llama-server \
  --model path/to/model.gguf \
  --backend cpu --gpu-layers 0
```

`managed` **loads the selected model**. It uses local ports, refuses occupied ports and owns only the child it launched; it does not adopt or terminate an unrelated service.

## Command reference

| Command | Purpose |
| --- | --- |
| `serve` | Forward a restricted set of local HTTP API requests to an existing backend, optionally constrained by a controller grant. |
| `grant-check` | Validate a trusted local execution grant without running an inference model. |
| `doctor` | Say what this machine can run: engine, GPUs with an OS VRAM cross-check, host RAM, and the plan for one model. Loads nothing. |
| `inspect` | Read bounded GGUF header metadata and tensor descriptions. |
| `probe` | Inspect a supplied native binary's version, flags and devices. |
| `check` | Validate native backend and model compatibility without loading weights. |
| `managed` | Run one explicitly selected, owned native backend and local proxy. |
| `bench --execute` | Compare direct and gateway inference on already-running local endpoints; starts no model. |
| `smoke --execute` | Temporarily start one owned model on OS-selected loopback ports, verify paired inference and clean up. |

```sh
twarok bench \
  --direct http://127.0.0.1:8080 \
  --gateway http://127.0.0.1:8098 \
  --model YOUR_MODEL_ID --runs 3 --streaming --require-correctness --execute

twarok smoke \
  --server path/to/llama-server \
  --model path/to/model.gguf \
  --model-id YOUR_MODEL_ID \
  --backend cpu --gpu-layers 0 --execute
```

See the [real-model acceptance guide](docs/REAL_MODEL_ACCEPTANCE.md) for
a reproducible native-build, CPU smoke and evidence checklist. Passing the
hosted Linux compile does not substitute for real model-backed generation.

The inference commands are intentionally opt-in. `smoke` enforces a model-file ceiling, validates the backend, launches only its owned native process and records a model-backed receipt; successful receipts omit model paths, model IDs, generated text and endpoints. The owned smoke test selects a stable model alias and disables reasoning to keep its short response-budget check focused on visible text; normal managed inference is unchanged.

For opt-in hardware verification, `smoke --require-gpu-evidence` requires either a positive GPU-layer count from the owned native log or at least 256 MiB of **dedicated GPU allocation attributed by Windows WDDM to the exact native child process**. The receipt keeps native layer counts separate from OS allocation and refuses a strict PASS if neither is available. The Windows-only counter is collected via Rust and PDH without shells or external monitoring tools; Linux requires native backend layer logs for the strict gate. No raw native logs, adapter LUIDs, model paths or private prompts are stored. Allocation is evidence of GPU memory use, not of every kernel's execution location. A separate named-device/LUID cross-check and longer-run benchmark are needed for device-specific throughput claims.

`bench` now reports both exact output equality **and** a separate, limited answer sanity check. The fixed prompt asks for two plus two; `arithmetic_fixture` counts exact answers of `4` (ignoring surrounding whitespace). `--require-correctness` prints the receipt and exits non-zero unless **every** direct and gateway answer is correct and all pairs match. This is a single arithmetic fixture, **not** a model-quality certificate. Model discovery means the model is advertised, not necessarily loaded; explicit benchmark inference may cause a backend with automatic model loading to load the selected model. Use only a model known to be safe and already running when preserving other services.

For reasoning models with chat-template controls, `bench` additionally supports opt-in `--reasoning-strength low|medium|high|xhigh` and up to `--max-tokens 2048`. For example, Muse Glimmer's native chat template cannot disable reasoning and may consume a short budget before emitting visible content. When supported by the selected backend, use `--reasoning-strength low --max-tokens 512` for a bounded short-answer probe. Unsupported models may reject this parameter; no reasoning setting is sent by default. A response without visible content is recorded as an inconclusive/failed completion, **not** proof of a broken native engine.

### Longer generation measurements

Use the separate long-decode workload when studying throughput rather than
the two-token arithmetic fixture. It never changes backend/model placement:

```sh
twarok bench --direct http://127.0.0.1:8080 --gateway http://127.0.0.1:8098 --model YOUR_MODEL_ID --workload long-decode --max-tokens 512 --min-completion-tokens 128 --runs 5 --warmups 1 --streaming --require-min-tokens --execute
```

Every sample must contain at least 128 backend-reported completion tokens and
256 visible characters. The receipt separates prefill, decode and first-token
timings when provided, and never prints the prompt or generated text. Hidden
reasoning may count towards backend token usage, so the visible-output floor is
independent. These endpoints normally share an inference engine: this is an
HTTP overhead and duration sanity test, **not** a cross-engine speed comparison.
The arithmetic correctness gate remains available only for the arithmetic
workload. Run only against an explicitly approved existing model.

To compare **standard vs SSD-VRAM memory use** on one model and GPU, use the
owned-model `smoke` command twice, **sequentially**: once with
`--memory-profile standard`, then `--memory-profile ssd-vram`. Use the same
native server, GGUF, device, context size, 256–512 token budget, warmup and
repeats; confirm the model file hash independently. For either run, supply:

```sh
twarok smoke --server path/to/llama-server --model path/to/model-on-ssd.gguf --model-id owned-test --backend vulkan --device Vulkan0 --gpu-layers 99 --context-size 2048 --max-model-mib 4096 --workload long-decode --max-tokens 512 --min-completion-tokens 128 --runs 3 --memory-profile ssd-vram --require-gpu-evidence --execute
```

Each successful receipt includes Windows peak process commit (PSAPI
PeakPagefileUsage), peak resident working set, system-wide memory snapshots
before load, after readiness and after generation, native timing, and owned
process GPU allocation where available. The Windows peak commit measure is
**not actual pagefile disk usage**. System-wide snapshots can include other
agents' work; they are not proof that this model caused every memory change.
This test rejects unsafe host headroom before starting the owned native child.
If a long generation lacks sufficient visible output or token accounting it
**fails** rather than producing an invented performance figure. The short
arithmetic smoke remains the default. The command never replaces or unloads
an existing server.

## HTTP surface

| Route | Meaning |
| --- | --- |
| `GET /twarok/v1/health` | Gateway process health. |
| `GET /twarok/v1/ready` | Bounded upstream model-list connectivity check. |
| `GET /twarok/v1/stats` | Process-local, aggregate admission and lifecycle counters. |
| `GET /twarok/v1/status` | Read-only operating mode, granted admission state and serving capacity without sensitive model or machine data. |
| `GET /v1/models` | Forward native model discovery. |
| `POST /v1/chat/completions` | Forward chat inference, including streaming SSE. |
| `POST /v1/completions` | Forward native text completions. |
| `POST /v1/embeddings` | Forward native embeddings. |

Only explicit routes are forwarded. Both listener and upstream must use numeric loopback addresses. The gateway limits request bodies to **1 MiB** and upstream responses to **32 MiB**, and defaults to **8 concurrent requests**. Capacity excess returns 503 and oversized requests return 413. An oversized declared upstream response is rejected with 502 before forwarding; a chunked response that crosses the ceiling terminates with a downstream body error because its HTTP status may already have been sent.

The `serve` options `--max-in-flight`, `--upstream-timeout-seconds` and `--stream-idle-seconds` control admission and timeouts. Client disconnection releases an admitted slot. A stalled stream is closed rather than occupying a slot indefinitely. Counters reset on restart and do not represent GPU utilisation or Ongon's scheduling state.

## Development and verification

Run before committing:

```sh
cargo fmt --all -- --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
```

The model-free Rust suite covers request cancellation, capacity saturation, stream idle timeout, controller-bound admission, exact-answer acceptance, long-decode receipt limits, bounded native log parsing, PID-specific Windows GPU counter parsing, and smoke launch controls. Earlier opt-in CPU and Intel B60 Vulkan GGUF smokes generated matching, correct arithmetic output through native and gateway paths and confirmed owned-process cleanup; the Vulkan smoke additionally measured positive dedicated GPU memory for its owned native process. Three paired two-token completions per backend are **not** a sustained throughput or general model-quality benchmark, nor certification of Intel SYCL/CUDA or distribution readiness. Consult the current CI run for up-to-date test counts.

## Repository layout

```text
assets/brand/    Approved Twarok banner and transparent emblem
engine/native/    Complete pinned KS inference source (Windows CPU build verified)
engine/          Source provenance and integrity manifest
scripts/         Portable source import and integrity checks
.github/workflows/ Hosted source and Rust verification
src/             Rust CLI, backend controls, proxy and inspection
tests/           Bounded HTTP gateway integration tests
Cargo.toml       Standalone crate and dependency manifest
Cargo.lock       Reproducible locked dependency resolution
AGENTS.md        Minimal repository development instructions
```

**One product, clear responsibilities:** Twarok is the inference-serving product, while Ongon handles orchestration. Source-only verification and real hardware acceptance are tracked separately; this repository is not yet a public release.
