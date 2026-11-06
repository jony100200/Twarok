# Real-model acceptance (manual gate)

Twarok's pinned native source and its Rust transport have **separate** acceptance gates. Passing a CMake compile, source digest, mock HTTP test or model-free Rust test does not prove real GGUF inference.

## 1. Prerequisites

- Use a clean, verified Twarok checkout: `cargo run --locked -- native-snapshot` and `cargo run --locked -- native-parity --require-complete`.
- Build `llama-server` **from this repository's `engine/native/`**, rather than a separately installed llama.cpp or LM Studio executable. Keep the build output outside the tracked source tree.
- Choose an existing, supported **text-generation** GGUF small enough for the test machine (do not mistake a multimodal projector `mmproj` for a language model).
- Check the model's size and backend preflight before launching it. Do not change or stop any unrelated local model service.

CPU-only build (portable CMake example):

```sh
cmake -S engine/native -B build/native-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_SYCL=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build/native-cpu --config Release --target llama-server --parallel 2
```

The binary location depends on the OS and CMake generator. On Windows, a multi-configuration generator typically puts it in a `Release` subdirectory.

## 2. One owned, temporary real-model test

```sh
cargo run --release --locked -- smoke --server PATH_TO_BUILT_LLAMA_SERVER --model PATH_TO_SMALL_MODEL.gguf --model-id LOCAL_TEST_MODEL --backend cpu --gpu-layers 0 --max-model-mib 2048 --startup-seconds 180 --generation-seconds 120 --runs 2 --streaming --execute
```

This is an **explicit opt-in** operation: Twarok launches its own native child process, binds temporary loopback endpoints, tests direct-versus-gateway chat completions and terminates the owned child. It does not adopt, shut down or restart an unrelated service. For a GGUF larger than 2 GiB, select a larger ceiling explicitly, up to the command's 4096 MiB limit.

The smoke benchmark sends deterministic low-temperature requests, records direct/gateway output matches and checks a single exact-answer arithmetic fixture. A successful `arithmetic_fixture.all_correct` proves only that the selected model answered the fixed two-plus-two prompt correctly in this run, **not** general model quality. Output is not stored in the receipt.

## 3. Accept or fail closed

Record the exact Twarok commit and native source pin, operating system, compiler/build configuration, backend, independently recorded model checksum, bounded run settings and timestamp in the **private engineering record**. Do not commit a local model path, model ID, generated response, endpoint, credential or machine-specific log.

The machine-local evidence should show:

- the native GGUF process reached readiness and generated nonempty text;
- `all_output_pairs_match = true` with the requested `runs` count;
- `arithmetic_fixture.all_correct = true` for the limited exact-answer check;
- `native_process_stopped = true` after completion;
- no uncaught failure or process left behind;
- independent, broader semantic checks if you want to claim real model-quality parity (the compact receipt omits generated text).

If a step fails, report **FAIL** or **NOT RUN**, not partial success. Model-free regressions do not override a failed real-model check.

## 4. Performance and GPU follow-up

First establish repeatable CPU acceptance with the same GGUF and native build. Then compare the direct native endpoint and Twarok gateway under controlled settings using `twarok bench --execute`, reporting observed latency, model/backend identity, warmups and number of runs. Differences in wall time and optional backend timing fields are measurements, not a generic speedup claim.

Intel SYCL, CUDA and Vulkan require separately compiled backends, explicit device preflight, real output checks and repeated measurements. Do not infer GPU execution from the presence of source files or an available backend flag.

### Vulkan native acceptance (opt-in)

Vulkan needs a working Vulkan SDK and device driver; no Intel SYCL toolchain is needed for the Vulkan backend. A dedicated build directory keeps this separate from the accepted CPU executable and existing production models:

```sh
cmake -S engine/native -B build/native-vulkan -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
cmake --build build/native-vulkan --config Release --target llama-server --parallel 4

twarok probe --server PATH_TO_VULKAN_LLAMA_SERVER
twarok check --server PATH_TO_VULKAN_LLAMA_SERVER --model PATH_TO_SMALL_MODEL.gguf --backend vulkan --device SELECTED_VULKAN_DEVICE --gpu-layers 99
twarok smoke --server PATH_TO_VULKAN_LLAMA_SERVER --model PATH_TO_SMALL_MODEL.gguf --model-id LOCAL_TEST_MODEL --backend vulkan --device SELECTED_VULKAN_DEVICE --gpu-layers 99 --max-model-mib 4096 --gpu-headroom-mib 1024 --runs 3 --streaming --require-gpu-evidence --execute
```

Choose the exact device ID returned by `probe`, not a hard-coded index: enumeration can include integrated and discrete GPUs from several vendors. `check` does not load weights, while `smoke` explicitly starts and stops its own child. Both commands refuse invalid preflight parameters. Vulkan's measured free memory is a **preflight estimate**, not proof of which GPU actually executed every kernel; externally measured device allocations/utilisation or native per-layer offload evidence are a further acceptance gate. Record Vulkan receipt evidence in the private engineering log rather than committing device inventories or local file paths.

The strict `--require-gpu-evidence` gate reads bounded native output for exact layer-offload counters. On Windows, it independently samples the **owned child process's** per-adapter dedicated GPU memory through Rust's native PDH API. The receipt separates `native_gpu_offload` (which can be null when the backend does not emit layer logs) from `gpu_process_memory` (largest WDDM dedicated allocation in MiB). A positive allocation is real process GPU memory, **not** independent proof of the selected device's LUID, per-layer execution or useful GPU throughput. The gate requires at least 256 MiB in one process-attached adapter when layer logs are absent; it fails rather than substituting preflight free-memory estimates. Linux currently has no WDDM fallback, so the optional strict gate requires native positive layer logs there. No raw log lines or GPU device identifiers are stored in receipts.

For a short **CPU vs Vulkan latency sanity comparison**, run CPU and Vulkan `smoke` separately on the **same model checksum**, the same 4096 context, `--runs 3`, one warmup, and the same token fixture. Record the p50 and p95 response times and model start times, then stop each owned child. A two-token completion can indicate startup or short-request latency but does **not** support a sustained tokens-per-second or speedup claim; a later long-prompt and long-decode benchmark is needed.

### Reasoning-model transport sanity

For already-running models with supported chat-template controls, `bench --require-correctness --reasoning-strength low --max-tokens 512 --execute` can distinguish a wrong exact answer from a correctly forwarded one. The reasoning option is never sent by default, and models without compatible template support may reject it. A model that spends the entire small token budget reasoning can return empty visible content; increase the bounded allowance or explicitly lower reasoning strength before treating that as an inference failure. The single prompt remains a smoke fixture, not a general reasoning benchmark.

**Evidence ledger:** source-lock and hosted CI prove import integrity and cross-platform CPU compilation. Local real-model CPU and Vulkan runs, with exact build and receipts, can satisfy narrow correctness, transport and owned GPU-allocation gates. Sustained compute-engine utilisation, named-adapter automated LUID attestation, long-decode performance, Intel SYCL, CUDA, Linux standby and two-node acceptance still require separate evidence; do not infer them from a short smoke test.
