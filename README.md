# Twarok

A standalone Rust HTTP transport for a local llama.cpp-compatible inference server. Twarok is being developed in the Kolpona source tree but has **no Kolpona or Ongon build dependencies**.

This initial implementation is a loopback-only proxy. It does not execute inference, manage model files, start or stop llama.cpp, claim faster token generation or combine memory across machines. Existing model and device ownership stays with the active inference host.

## Build

From the `Twarok` directory:

```sh
cargo build --release
cargo test
```

## Run

Start an existing llama.cpp-compatible service on `127.0.0.1:8080`, then run:

```sh
cargo run --release -- serve --listen 127.0.0.1:8098 --upstream http://127.0.0.1:8080
```

Verify the upstream without launching a model:

```sh
cargo run -- doctor --upstream http://127.0.0.1:8080
```

Endpoints:

- `GET /twarok/v1/health`: Twarok process liveness (not model readiness).
- `GET /twarok/v1/ready`: upstream `/v1/models` responds successfully.
- `GET /v1/models` and `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`: bounded proxying with streaming response bodies.

Both listener and upstream must be local loopback addresses. The proxy limits request bodies to 1 MiB and concurrent in-flight requests to eight. Non-proxy, agent and application-specific routes are deliberately not forwarded.

The tests use a synthetic local upstream. Real inference, Intel B60 performance, Windows/Linux compatibility and multi-node routing require separate hardware verification before release.
