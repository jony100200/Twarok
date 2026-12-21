# Repository engineering guidelines

Twarok is a Rust inference host and transport with a pinned native C/C++ inference backend.

- Implement new host functionality and tests in Rust. Preserve the native backend compatibility boundary.
- Keep serving, admission, cancellation, backend preflight and bounded diagnostics in this repository. External orchestration is out of scope.
- Never launch or terminate unrelated services. Use loopback bindings and clean up only owned processes.
- Do not commit credentials, private paths, local settings, weights, build outputs or internal reports.
- Preserve upstream notices and source integrity. Keep comments focused on behavior and design.
- Keep changes focused, stage explicit paths, and avoid overwriting another contributor's work.
- Run formatting, checks, strict Clippy and model-free tests with bounded concurrency. Real-model or GPU tests are opt-in.
- Report measured results accurately; distinguish compilation, package validation and hardware acceptance.

Verification:

    cargo fmt --all -- --check
    cargo check --locked --all-targets -j 1
    cargo clippy --locked --all-targets -j 1 -- -D warnings
    cargo test --locked --all-targets -j 1 -- --test-threads=1

See CONTRIBUTING.md and docs/maintainers/RELEASE.md for build and release instructions.

## Inference engine ownership

- KS llama.cpp is the single native inference R&D and integration repository: upstream reconciliation, experimental architectures, H4/H5 interventions, experimental kernels, quantization compatibility and model benchmarks belong there. Use isolated KS llama.cpp worktrees for experiments and preserve unrelated work.
- Twarok is the public-facing production inference product. Keep its Rust host, transport, admission, packaging and release work there. Import native code only from an identified, qualified KS llama.cpp revision using Twarok's existing source-lock and snapshot tools. Do not create a parallel experimental native engine or port unfinished experimental features into Twarok.
- Promote completed KS changes after native build and relevant runtime/regression verification; requalify Twarok's imported snapshot and release binaries. Merge completed branches safely and retire redundant worktrees only after preservation and verification. Never present source parity alone as runtime qualification.
