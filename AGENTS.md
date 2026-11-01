# Repository instructions

Twarok is a standalone Rust (edition 2021) inference-host and transport crate. Keep its dependencies independent of Kolpona, Ongon and Kathamo.

## Engineering boundaries

- Keep serving, request admission, cancellation, backend preflight and bounded diagnostics in Twarok.
- Leave model orchestration, remote scheduling, worker allocation and GPU leases to Ongon. Do not introduce another scheduler.
- Native GGUF execution remains in a supplied llama.cpp-compatible backend. Do not claim custom Rust GPU compute or performance gains without measured evidence.
- Never auto-launch, adopt, terminate or replace unrelated model services. Preserve owned-child cleanup and loopback-only bindings.
- Avoid hard-coded machine paths, personal settings, private model IDs, binary files, weights or credentials in committed files.
- Do not add internal milestone reports, local agent workspace files, scratch data or generated test outputs to this repository.

## Verification

For each source change, run (or request the existing Porikkha `twarok/acceptance` profile):

```sh
cargo fmt --all -- --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
```

Report the exact commit SHA and test receipt. Model-free tests must never load weights or use the GPU. Real CPU, SYCL and other hardware checks require explicitly selected model/binary paths and opt-in commands; do not convert them into automatic CI.

## GitHub presentation

Keep `README.md` concise, truthful and user-facing. Maintain only essential code, tests, build instructions and the approved files in `assets/brand/`. Keep private engineering reports in the existing Twarok Google Drive Docs folder. Do not change the approved green-and-silver identity without an explicit user request. Keep the repository private until publication is approved.
