# Get started

Twarok runs a compatible GGUF through a native inference server. Start with a small model and choose hardware that can hold it.

## Build the Rust runtime

Install Rust/Cargo and the platform's compiler prerequisites. From a checkout:

```sh
cargo build --release --locked
```

The executable is `target/release/twarok` (Windows: `target\release\twarok.exe`). Supply a compatible `llama-server` built for your CPU or GPU. The pinned native source is under `engine/native`; see [native build instructions](maintainers/RELEASE.md). Specialized features require a backend advertising the corresponding flags.

## Check your computer

```sh
twarok doctor --server path/to/llama-server --model path/to/model.gguf
twarok run --server path/to/llama-server --plan-only path/to/model.gguf
```

These checks do not load weights. Leave enough RAM and VRAM for the OS and other applications. The plan is an estimate, not a promise of successful allocation.

## Run and connect

```sh
twarok run --server path/to/llama-server path/to/model.gguf
```

Use `--backend cpu`, `--backend vulkan`, `--backend sycl` or `--backend cuda` only with a compatible native executable and a supported device. The default gateway is loopback port 8098.

In another terminal, list the served model:

```sh
curl http://127.0.0.1:8098/v1/models
```

Configure your OpenAI-compatible client with base URL `http://127.0.0.1:8098/v1` and the returned model ID. Stop the owned service with Ctrl+C. Do not expose the local gateway to untrusted networks.

## Portable package

Download the [Windows alpha](https://github.com/jony100200/Twarok/releases/tag/v0.1.0-alpha), choose the CPU AVX2, Intel SYCL or Vulkan ZIP, verify its SHA-256, extract it and keep the files in the bin directory together. Intel SYCL requires a compatible Level Zero driver; Vulkan requires a compatible Vulkan driver. Rust, Python and GPU compiler installations are not required for these portable packages. Local package tests do not guarantee compatibility on every machine. Model weights are not included.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Model does not fit | Reduce context size or select a smaller quantization/model; rerun doctor. |
| GPU not found | Check the driver and backend build using `twarok probe --server path/to/llama-server`. |
| Port already used | Select unused listener/backend ports; never replace another model service. |
| Slow generation | Compare model placement, available memory and warm vs cold runs; disk paging can be slow. |
| Incorrect output | Compare with a reference backend and exact routing. Report model architecture, version, hardware and settings. |

[Compatibility](COMPATIBILITY.md) · [Agent integration](AGENT_INTEGRATION.md) · [Command reference](REFERENCE.md)
