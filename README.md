# Twarok

Independent, local-first Rust inference transport. It currently provides GGUF header inspection, explicit native llama.cpp-compatible backend management and a bounded OpenAI-compatible streaming proxy. It has **no source or build dependency on Kolpona, Rupayan Flow or Ongon**.

Compute remains in the supplied native backend (ggml/llama.cpp); Twarok does not claim to implement Rust GPU kernels or improve token throughput.

## Build and test

From this directory:

```sh
cargo build --release
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

## Commands

```sh
twarok inspect path/to/model.gguf
twarok check --server path/to/llama-server --model path/to/model.gguf
twarok managed --server path/to/llama-server --model path/to/model.gguf
twarok serve --listen 127.0.0.1:8098 --upstream http://127.0.0.1:8080
twarok doctor --upstream http://127.0.0.1:8080
```

`managed` starts only the explicitly selected backend, binds it to `127.0.0.1:8099`, waits for its health endpoint, and exposes the proxy at `127.0.0.1:8098`. It stops its own child on normal shutdown and refuses already-occupied backend ports. It never attaches to or terminates an existing unrelated model service. Options include `--context-size`, `--gpu-layers` (CPU-safe default: 0), `--device`, `--backend-port`, and `--startup-seconds`.

`inspect` and `check` read a bounded subset of GGUF metadata without loading tensors. `check` validates file paths and arguments, **not** backend capabilities or inference correctness. No model weights, binaries, private paths or credentials are included.

## API and limits

- `GET /twarok/v1/health`: proxy process health only.
- `GET /twarok/v1/ready`: upstream model list responds, not token generation proof.
- `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`: restricted local HTTP proxy; streaming response bodies are preserved.

Both listener and backend are loopback-only. The proxy bounds input to 1 MiB and in-flight requests to eight. Unknown application routes are not forwarded.

Native GGUF tensor validity, real Intel GPU inference, backend crashes, device performance, cross-platform builds and distributed serving require independent acceptance tests; source inclusion is not a pass certificate.
