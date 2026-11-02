# Real-model acceptance (manual gate)

Twarok's pinned native source and its Rust transport have **separate** acceptance gates. Passing a CMake compile, source digest, mock HTTP test or model-free Rust test does not prove real GGUF inference.

## 1. Prerequisites

- Use a clean, verified Twarok checkout: `python scripts/verify_engine_snapshot.py` and `python scripts/engine_parity.py --require-complete`.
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

The benchmark sends deterministic low-temperature requests and records whether corresponding direct/gateway text matches. It is a transport equivalence check for this selected request, **not** a general model-quality evaluation or an assertion that the model answers correctly.

## 3. Accept or fail closed

Record the exact Twarok commit and native source pin, operating system, compiler/build configuration, backend, independently recorded model checksum, bounded run settings and timestamp in the **private engineering record**. Do not commit a local model path, model ID, generated response, endpoint, credential or machine-specific log.

The machine-local evidence should show:

- the native GGUF process reached readiness and generated nonempty text;
- `all_output_pairs_match = true` with the requested `runs` count;
- `native_process_stopped = true` after completion;
- no uncaught failure or process left behind;
- a separate, explicitly reviewed semantic sanity check for model correctness (the compact smoke receipt intentionally omits generated text).

If a step fails, report **FAIL** or **NOT RUN**, not partial success. Model-free regressions do not override a failed real-model check.

## 4. Performance and GPU follow-up

First establish repeatable CPU acceptance with the same GGUF and native build. Then compare the direct native endpoint and Twarok gateway under controlled settings using `twarok bench --execute`, reporting observed latency, model/backend identity, warmups and number of runs. Differences in wall time and optional backend timing fields are measurements, not a generic speedup claim.

Intel SYCL, CUDA and Vulkan require separately compiled backends, explicit device preflight, real output checks and repeated measurements. Do not infer GPU execution from the presence of source files or an available backend flag.

**Evidence ledger:** source-lock and current hosted CI prove import integrity and cross-platform compilation; Windows local KS model-free regressions prove selected native test programs. Real model-backed CPU, semantic correctness, Intel, CUDA and Vulkan remain distinct acceptance gates until proven with actual receipts.
