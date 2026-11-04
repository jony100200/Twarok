# Twarok changelog

Twarok remains in **private development**. This is a concise record of verified code changes, not a list of released versions or a claim of benchmarked speedups. Detailed engineering receipts and unpublished blog drafts are maintained separately.

## Unreleased — 3 November 2026

### Native engine moved to the KS fork's upstream v0.8.0 base

- `engine/native` now mirrors KS `d88bdcf7c` (KS main rebased onto upstream llama.cpp v0.8.0; 36 KS commits, 3,517 pinned files, up from 3,492). `scripts/relock_native_engine.py` regenerates `engine/source-lock.json` for a new revision with the importer's own selection rules and re-derives the two audited privacy overrides, which still hash to the pinned blobs; the audited importer then replaced the tree.
- Verified locally: 35 script tests, snapshot and parity checks, repository privacy gate, a CPU build of `llama-server` from the new tree, all nine KS regression executables, and the capability probe (every flag advertised). GPU builds and real-model runs on the new tree are separate gates.

### KS serving features reachable from the managed backend

- `twarok managed` accepts opt-in native serving flags: `--cache-disk DIR` with `--cache-disk-limit-gib`, `--sleep-idle-seconds`, `--spec-adaptive`, `--spec-type TYPES`, `--decision-seqs` and `--cache-reuse`. Each one is verified against the probed native `--help` and refused when absent, so a binary without the KS feature fails closed instead of silently dropping the flag. The standard launch argv is unchanged. Commits `1e340b1`, `b3a128f`.
- The backend probe now reports `cache_disk`, `sleep_idle`, `spec_adaptive`, `spec_type` and `cache_reuse` capabilities next to `decision_seqs`.
- The gateway forwards `POST /v1/decision` (native bounded choice scoring) under the same admission, size and timeout limits as chat completions.

**Evidence boundary:** 87 model-free Rust tests, formatting, strict Clippy and compilation passed locally. Measured separately on the Arc Pro B60 with a 4B Q4 control model: `--spec-type draft-mtp` raised decode from 92 to 130 tok/s on SYCL and to 108 tok/s on Vulkan with greedy outputs identical for the first 128 tokens; later divergence is float ordering and quality acceptance is still open. Disk-cache hits, sleep transitions and decision scoring were not measured by this change.

### Safer experimental MoE inference

- Added an explicitly opt-in `ssd-vram-moe-cache` profile to activate the native engine's existing segmented-LRU GPU expert cache, with model and GPU preflight checks. The standard inference profile is unchanged. [Implementation](https://github.com/jony100200/Twarok/commit/58d277f292fcc996370e186b0cbca7b9853497e2).
- Corrected owned MoE process monitoring so a memory watchdog covers **startup and generation**. The guarded path stops its own process below an 8 GiB available-RAM floor or 3 GiB Windows commit-headroom floor; unrelated services are not managed by this watchdog. [Safety fix](https://github.com/jony100200/Twarok/commit/7712368ffc586b0b759ac0fa40d53b79186c5e29).
- Added sanitised native startup-failure categories and numeric cache hit/miss/upload diagnostics where available. Absent backend statistics remain unknown, not zero. [Diagnostics](https://github.com/jony100200/Twarok/commit/7712368ffc586b0b759ac0fa40d53b79186c5e29).
- Added guarded SSD/VRAM launch and tiered-fit options without automatically relocating models or loading an unrelated service. [Tiered profile](https://github.com/jony100200/Twarok/commit/da6d7d5a53ffd773ed1e86b9bf7e067f8cc9f5ce).

**Evidence boundary:** the latest repair passed 79 model-free Rust tests plus formatting, strict Clippy, compilation and repository privacy checks in the recorded local verification. A large-model MoE cache startup encountered unacceptable physical-memory pressure and was interrupted. A successful live cache allocation, hit rate, speedup and quality parity **have not been demonstrated**. The next acceptance gate is a lightweight startup-watchdog check, followed by carefully bounded, sequential cache-off/cache-on measurements only when safe.

## Earlier verified milestones

- **2 November 2026 —** an explicitly owned Windows CPU GGUF smoke using the integrated native build matched two direct-versus-Rust-gateway output pairs and cleaned up its child process. This proves a narrow transport path, not general model correctness or throughput. [Smoke correction](https://github.com/jony100200/Twarok/commit/74aa89f90ef65a97c9e759364fc03ae894e2c861).
- **1–2 November 2026 —** the pinned 3,492-file native source import was verified, together with source integrity checks, local Windows CPU compilation and hosted Linux CPU compilation. GPU backend execution requires its own acceptance evidence.

## How to read this log

A compile, unit-test pass or read-only admission check is not a successful model-backed benchmark. Publish measured results only with a pinned model/build, an explicitly owned test, output/correctness checks and reproducible performance receipts. Keep model files, personal paths, host details, private logs and internal milestone reports out of this repository.

For reproducible procedures see [real-model acceptance](docs/REAL_MODEL_ACCEPTANCE.md) and [release gates](docs/RELEASE.md).
