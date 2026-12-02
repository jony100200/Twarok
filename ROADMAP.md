# What's next for Twarok

**Run faster. Run bigger. Work smarter.** Each update must solve a real local-inference problem. Directions below are not promised release dates.

| Update | What you gain | What must work before shipping |
| --- | --- | --- |
| Performance | Faster supported models on existing hardware | Matched model, hardware, settings and answer-quality comparisons |
| Intel | Better use of Arc GPUs, particularly on Windows and Linux | Current Intel Vulkan/SYCL builds and real model execution; performance measured against stock |
| Agent | Smaller tool prompts and fewer unnecessary decisions | Complete tasks with measured total tokens, calls, latency and quality, including planning overhead |
| Memory Freedom | Run suitable models beyond dedicated VRAM | Stable GPU/RAM/storage placement, explicit memory limits and useful sustained speed |
| Long Context | Reuse prompt computation and preserve more conversation | Measured context memory, cache correctness and isolation |
| Hardware Choice | Broader CPU and GPU backend availability | Current CUDA, Vulkan, SYCL and CPU build/launch qualification on supported devices |
| Plug & Play | Download, unzip and run | Reproducible versioned packages, clear quickstart and independent clean-machine acceptance |
| Multimodal | Use compatible vision-language models | Actual image-input and text-output checks on supported models |

Start with the [current compatibility guide](docs/COMPATIBILITY.md). Twarok serves local models; it does not replace a fleet scheduler, bundle model weights or promise that every oversized model is practical.

What are you trying to run? Share your hardware and workload in [Issues](https://github.com/jony100200/Twarok/issues).
