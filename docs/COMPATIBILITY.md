# Hardware and model compatibility

| Platform | Development status |
| --- | --- |
| Windows x64 AVX2 CPU | Local app-local CPU ZIP passed real GGUF inference; refreshed candidate and independent clean-machine acceptance pending |
| Intel Arc Pro B60, Vulkan | Real GGUF development measurements; no current downloadable GPU package qualified |
| Intel SYCL | Local Intel Arc Pro B60 SYCL ZIP passed real GGUF inference with positive dedicated GPU allocation and matched output; refreshed candidate and other GPU/clean-machine acceptance pending |
| NVIDIA CUDA/Vulkan | Historical real-model measurements; current package qualification pending |
| Linux | Historical CPU/native inference and CUDA development measurements; current portable package pending |
| AMD, Metal, other GPUs | No broad Twarok-specific acceptance claimed |

Use `twarok probe` to identify the capabilities of the exact native binary and `twarok doctor` to check the model before launching. Twarok is a Rust runtime with a pinned C/C++ inference backend, not a replacement for GPU drivers or a wholly Rust-native tensor engine.

## Models

Bring your own compatible GGUF. Architecture and quantization support depend on the supplied backend. Sparse MoE models may benefit from expert caching; dense models do not automatically gain the same advantage. Longer context and concurrent slots consume additional memory.

Large models can be mapped from SSD, but storage is much slower than GPU memory. Capacity is not the same as usable speed. Avoid assuming that multiple cards form one contiguous VRAM pool.

[Performance](PERFORMANCE.md) · [Quickstart](GETTING_STARTED.md)
