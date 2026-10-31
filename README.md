# Twarok

Independent, local-first Rust inference transport. It currently provides bounded GGUF header inspection, explicit native llama.cpp-compatible backend management and a bounded OpenAI-compatible streaming proxy. It has **no dependency on an enclosing workspace**.

Compute remains in the supplied native backend (ggml/llama.cpp); Twarok does not claim to implement Rust GPU kernels or improve token throughput.

## Build and test

From this directory:

```sh
cargo fmt --all -- --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
```

## Commands

```sh
twarok inspect path/to/model.gguf
twarok probe --server path/to/llama-server
twarok smoke --server path/to/llama-server --model path/to/model.gguf --model-id YOUR_MODEL_ID --execute
twarok bench --direct http://127.0.0.1:8080 --gateway http://127.0.0.1:8098 --model YOUR_MODEL_ID --runs 3 --streaming --execute
twarok check --server path/to/llama-server --model path/to/model.gguf
twarok managed --server path/to/llama-server --model path/to/model.gguf --backend cpu
twarok serve --listen 127.0.0.1:8098 --upstream http://127.0.0.1:8080
twarok doctor --upstream http://127.0.0.1:8080
```

`managed` starts only the explicitly selected backend, binds it to `127.0.0.1:8099`, and exposes the proxy at `127.0.0.1:8098`. It accepts `/health` only from that child, stops the child on shutdown, and asks the operating system to stop the child if this process exits. It refuses an already-occupied backend port and never terminates an unrelated model service. Server and model paths are resolved to absolute paths before launch. Options include `--context-size`, `--gpu-layers` (CPU-safe default: 0), `--device`, `--backend-port`, and `--startup-seconds`.

`inspect` reads bounded GGUF metadata and tensor headers without loading tensors. `probe` runs the supplied executable with `--version`, `--list-devices` and `--help` only. `check` validates the model, native flags and device selection without loading weights. `managed` applies the same checks before starting the backend. Choose `--backend cpu|sycl|vulkan|cuda|auto` and optionally `--device SYCL0` with `--gpu-layers`. GPU requests fail closed when device enumeration or required launch flags cannot be verified. No model weights, binaries, private paths or credentials are included.

## Explicit end-to-end inference acceptance

`bench` is opt-in (`--execute`). Against **already-running** direct and proxy services on distinct loopback ports, it confirms the requested model ID on both, sends one fixed non-sensitive prompt, warms both endpoints, alternates request order, and measures wall-clock p50/p95, streaming first-content latency (with `--streaming`), and generated text equality. Results omit model IDs, paths, endpoints and generated text. Only 1–20 paired runs, 0–3 warmups and 1–256 generated tokens per call are accepted. It never starts, stops or replaces a model process. Benchmarks represent observed sequential HTTP latency, **not** kernel throughput or speedup proof.

## Opt-in owned native model smoke

`smoke` is an explicitly authorised (`--execute`) end-to-end test. It checks the selected native binary and GGUF, enforces a default 2048 MiB model-file ceiling, reserves two **temporary** loopback ports, starts exactly one owned backend, waits for a listener owned by its child, and compares real direct and proxy completions. Backend defaults to `--backend cpu --gpu-layers 0`; Intel SYCL is opt-in with `--backend sycl --gpu-layers N` and an enumerated device. Pass the exact model ID advertised by the native backend using `--model-id`. Use a small known-good model first. Model and executable paths, generated text and model ID are omitted from successful receipts.

The smoke test never installs services, connects to existing model ports or replaces another worker. It exits and cleans up its owned process after its paired checks.

### M5 native timing and resource evidence

`bench` and `smoke` accept `--generation-seconds 5..300` (default 90), enforced as the HTTP request timeout. Reports preserve **backend-reported** llama.cpp `timings.prompt_ms`, `timings.predicted_ms`, `timings.prompt_per_second` and `timings.predicted_per_second` as independent prefill/decode measurements where available, including streaming terminal chunks. Missing or invalid numbers remain null; no token throughput is inferred from HTTP wall time. The direct/gateway p50 delta remains *proxy overhead*, not a GPU speedup.

`smoke` additionally checks the native server's enumerated device free-VRAM estimate against the model GGUF file size **plus `--gpu-headroom-mib`** (default 1024 MiB). Insufficient or unverified free VRAM refuses GPU execution before weights load. This conservative file-size comparison **cannot guarantee actual runtime VRAM sufficiency**. Successful smoke receipts include OS-reported high-water RSS/working set of the owned child process if available; this does **not** include GPU VRAM or descendant memory. No process memory sampling is performed in default tests.

Hardware acceptance is explicitly separate: with a real, runnable small GGUF, run CPU first using `--backend cpu --gpu-layers 0 --execute`; run SYCL only with an enumerated device, independently verified available VRAM, and permission to occupy the GPU. Collect direct/proxy reports and verify real generated output and the selected device externally. Do not claim Intel B60 inference until it has actually passed on that hardware.
 This is actual inference when explicitly invoked; it is **not** performed during the default test suite. File-size ceilings do not guarantee RAM/VRAM capacity, and startup time is not a kernel benchmark. Real CPU/SYCL acceptance and memory/performance measurements remain hardware gates.

## API and limits

- `GET /twarok/v1/health`: proxy process health only.
- `GET /twarok/v1/ready`: upstream model list responds, not token generation proof.
- `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`: restricted local HTTP proxy; streaming response bodies are preserved.

Both listener and backend are loopback-only. The proxy bounds input to 1 MiB and refuses excess in-flight requests immediately; unknown routes are not forwarded.

## M6 — Bounded gateway admission and lifecycle

`serve` now accepts `--max-in-flight 1..64` (default 8), `--upstream-timeout-seconds 5..600` (default 600) and `--stream-idle-seconds 1..300` (default 120, no greater than total timeout). Settings are validated **before binding a listener**. No queue, background model load, GPU reservation, retry storm or competing router is introduced.

- `GET /twarok/v1/stats` returns process-local aggregate admitted, active, completed, cancelled, failed, capacity-rejected, oversized-payload and upstream-timeout counters. It does not return prompts, tokens, model IDs, paths, upstream addresses or per-user identities.
- Every admitted inference request owns one slot until its upstream response finishes or its downstream client disconnects. Disconnected/abandoned response bodies release capacity and increment the cancellation count.
- Over-capacity returns HTTP 503; oversized bodies return HTTP 413; upstream initial timeouts return HTTP 504. An upstream SSE stream that stalls beyond the idle deadline is cut off with an error rather than consuming a slot indefinitely. Streaming chunks are not buffered into a full response.
- `GET /twarok/v1/ready` uses a separate three-second upstream discovery check. Readiness does not prove token generation.

Counters reset on process restart and cannot be used as authoritative GPU occupancy or Ongon scheduling signals. Model-free integration tests cover admission pressure, dropped streams and streaming idle timeout. Real-model and Intel Arc testing remains deferred.

Full GGUF tensor validity, real Intel GPU inference, backend crashes, device performance, cross-platform builds and distributed serving require independent acceptance tests; source inclusion is not a pass certificate.
