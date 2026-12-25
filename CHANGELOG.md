# What's new in Twarok

## v0.2.0-alpha - December 24, 2026

- **Qwen 4 and Ojon PQ25 files** run on Intel, NVIDIA and CPU.
- **Speed helper:** a small draft model guesses ahead and the main model checks the guesses.
- **Faster Intel Arc:** Vulkan kernels tuned for Xe2, including mixture-of-experts layers and low-bit Ojon formats.
- **Long chats on small cards:** Qwen 4 attention rows can live in system RAM on NVIDIA (`TWAROK_QSA_KV_HOST=1`, off by default).
- **Direct reads from system RAM on NVIDIA** (`TWAROK_CUDA_HOST_ZEROCOPY=1`, off by default).
- The native source follows a newer llama.cpp revision.

Windows CPU, Intel SYCL and Vulkan ZIPs passed local GGUF first-token checks. NVIDIA CUDA and Linux build from source in this release.

## v0.1.0-alpha - December 2, 2026

- **Better memory placement:** inspect GGUF headers, available memory and backend capabilities before choosing a model layout.
- **Faster supported sparse models:** cache frequently used experts on the GPU while keeping other experts in host memory. Measured development results depend on the selected model and placement.
- **More control:** choose exact, balanced or fast routing where the native backend supports it. Approximate routing can change answers.
- **Easier agent connections:** local OpenAI-compatible serving and client configuration helpers.
- **Smaller tool prompts (experimental):** optional capability planning selects relevant tool families, preserves required tools and falls back when uncertain.
- **Clearer onboarding:** quickstart, hardware guide, agent integration, performance reference and product roadmap.

Windows CPU, Intel SYCL and Vulkan ZIPs are available in the alpha release. All three passed local real GGUF first-token checks; 240 Rust tests passed with two intentionally ignored. Independent clean-machine acceptance and real agent-task efficiency measurements remain open.

[Performance evidence](docs/PERFORMANCE.md) · [Getting started](docs/GETTING_STARTED.md)
