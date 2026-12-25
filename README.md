<h1><img src="assets/brand/twarok_icon_green_transparent_v1.png" width="46" alt="" /> Twarok</h1>

<p align="center"><img src="assets/brand/twarok_banner_green_v1.png" alt="TWAROK — Local AI Inference Engine" width="100%"></p>

**Run faster. Run bigger. Work smarter.**

Twarok helps you run local AI models on the hardware you already own. It combines a Rust runtime with a maintained native inference backend, intelligent memory placement and optional agent-oriented decisions. Bring your own compatible GGUF model and use it through an OpenAI-compatible local API.

[Get started](docs/GETTING_STARTED.md) · [Performance](docs/PERFORMANCE.md) · [Hardware](docs/COMPATIBILITY.md) · [AI agents](docs/AGENT_INTEGRATION.md) · [Roadmap](ROADMAP.md)

## Why Twarok?

- **Make better use of Intel Arc.** Find a suitable backend and memory layout, with particular attention to consumer Intel GPUs.
- **Run models that exceed GPU memory.** Use host memory and expert caching for suitable sparse models, with SSD-backed placement where practical.
- **Spend less time waiting.** Choose measured settings rather than assuming that every optimization makes every model faster.
- **Make local agents more efficient.** Reuse prompt computation and optionally select relevant tool definitions before a model request.
- **Avoid guesswork.** Inspect a model and preview its memory plan before loading it.

## What can your PC do?

Selected historical development measurements, not benchmarks of the downloadable alpha:

| Hardware | Workload | Observed result |
| --- | --- | --- |
| Intel Arc Pro B60, 24 GB | Qwen 4 35B, Ojon PQ25, speed helper | 136 tokens/s |
| RTX 4060 Ti, 16 GB | Qwen 4 35B, Ojon PQ25, speed helper | 54 tokens/s |
| Ryzen 7 7700X, no graphics card | Qwen 4 35B, Ojon PQ25, speed helper | 24 tokens/s |
| RTX 4060 Ti, 16 GB | NemoChonk 95B, Ojon Q2 experts | 33 tokens/s |
| Intel Arc Pro B60, 24 GB | NemoChonk 95B, Ojon Q2 experts | 30 tokens/s |
| Intel Arc Pro B60, 24 GB | Muse Glimmer 1.5 30B, Ojon, speed helper | 56 tokens/s |
| Intel Arc Pro B60, 24 GB | Ornith 35B, Q4_K_M, fully resident | 84.3–84.7 tokens/s, matching the stock baseline |
| Intel Arc Pro B60, constrained VRAM | Same model, host experts + GPU cache | 63–67 tokens/s vs 52.5 in the recorded comparison |
| RTX 4060 Ti, 16 GB | Ornith 35B, IQ4_XS, host experts + GPU cache | 56.2 tokens/s vs 30.9 with automatic fit |
| RTX 3050 laptop, 4 GB | Ojon-compressed Ornith 35B | 15 tokens/s warm; quality not yet qualified |

See [measurement conditions, quality and limitations](docs/PERFORMANCE.md). These results depend on model, quantization, memory, backend and workload. The cache and other native capabilities may also be available in upstream engines; Twarok's focus is selecting and combining useful settings.

## Qwen 4 Ojon PQ25

[Download Qwen 4 Ojon PQ25 (24.94 GB) on Hugging Face](https://huggingface.co/KalponicStudio/Qwen4-35B-A3B-Heretic-Ojon-PQ25-GGUF). It scored 25/25 on our local task set using a compatible development runtime on Linux with an RTX 4060 Ti 16 GB and 48 GB system RAM. Benchmark evidence and limitations are on the model page.

The source on this branch runs PQ25; the v0.1.0-alpha download does not. The v0.2.0-alpha packages are undergoing release checks. Check [Twarok releases](https://github.com/jony100200/Twarok/releases) for the compatible build before attempting to run it.

## Get started

**Download [v0.1.0-alpha](https://github.com/jony100200/Twarok/releases/tag/v0.1.0-alpha).** Windows CPU AVX2, Intel SYCL and Vulkan packages passed local GGUF inference checks. Independent clean-machine testing remains pending. See the release notes for available builds and requirements.

Build the Rust host from source and supply a compatible native server:

```sh
cargo build --release --locked
twarok doctor --server path/to/llama-server --model path/to/model.gguf
twarok run --server path/to/llama-server --plan-only path/to/model.gguf
twarok run --server path/to/llama-server path/to/model.gguf
```

Use the executable in `target/release` if it is not on PATH. The default local endpoint is `http://127.0.0.1:8098/v1`. Models are not bundled.

[Complete quickstart](docs/GETTING_STARTED.md) · [Supported hardware and backends](docs/COMPATIBILITY.md) · [Downloads](https://github.com/jony100200/Twarok/releases)

## For AI agents

Connect a local coding assistant or other API-compatible client. Repeated prompts can reuse cached computation, and an experimental decision endpoint can help narrow the tools exposed to a model. Fewer executed calls and lower total task token usage are goals, not verified release claims.

[Connect your agents](docs/AGENT_INTEGRATION.md)

## What's next?

The Performance, Intel, Agent, Memory Freedom and Plug & Play updates aim to make local inference more useful on everyday computers. [Explore the roadmap](ROADMAP.md).

Tell us which model, GPU or agent you want to run in [GitHub Issues](https://github.com/jony100200/Twarok/issues).

[Command reference](docs/REFERENCE.md) · [What's new](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
