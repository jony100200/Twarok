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
