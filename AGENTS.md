# Repository instructions

Twarok is a standalone Rust (edition 2021) inference-host and transport crate. Keep its dependencies independent of Kolpona, Ongon and Kathamo.

## Rust-only development requirement

- Implement all new Twarok-owned features, prototypes intended for integration, data-processing tools, cache-policy experiments, diagnostics, tests and benchmarks in **Rust**. Use Cargo and Rust test/benchmark binaries rather than adding Python, JavaScript or other-language implementations.
- Existing non-Rust research scripts are reference material only. When a technique is useful, port the smallest validated functionality into the existing Rust modules instead of duplicating or extending another implementation.
- Preserve the pinned C/C++ llama.cpp-compatible inference backend as an existing compatibility boundary until a working Rust replacement passes numerical, performance and hardware acceptance. Do not describe Twarok as a fully Rust-native inference engine before that is true.
- Cargo commands/configuration may orchestrate builds and verification, but do not introduce new Python or shell-script toolchains as dependencies for these capabilities.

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

## Development writing and dev blogs

- At meaningful verified milestones, update `CHANGELOG.md` with concise, user-facing facts, the exact commit reference, test status and the remaining evidence gates. Keep `README.md` status and test counts consistent.
- Maintain **unpublished Twarok dev-blog drafts** in the existing Twarok Google Drive folder. A draft should tell a practical engineering story: problem, attempted change, what actually happened, evidence, limits and next step. Do not publish a draft without the owner's instruction.
- The detailed experimental ledger, model/device receipts, failures and internal reports belong in Google Drive, not the GitHub repository. Do not copy personal paths, account details, raw logs or model identifiers into public-facing writing.
- Never turn a successful preflight, compile or unit test into a claim of hardware acceptance, model quality or performance gain. Say `not measured` when appropriate. Avoid duplicate reports for every minor commit.

## Shared agent rules (all agents: Claude, GPT/Codex, AGY, Grok, humans)

The owner set these rules once. They apply in every Kalponic repository.

1. **No AI attribution anywhere.** No `Co-Authored-By:`, `Claude-Session:`, "Generated with …" or similar trailers in commits, PRs, issues or code comments. The owner is the author. Credit for outside work goes only in `ACKNOWLEDGMENTS.md`.
2. **Stage explicit paths.** Never `git add .`, `git add -A` or a whole folder. Never commit secrets, local config or build output.
3. **One writer per checkout.** Never overwrite or commit another agent's uncommitted work. On a shared checkout, work in your own worktree. Fetch and rebase right before every push. No force pushes.
4. **Direct commits to `main` are fine** when the checkout is safe and tests pass. Ask first only before destructive or hard-to-undo steps.
5. **No machine-local details in shared output.** No absolute paths, host names, IPs, ports, user names or keys in code, docs or tests. Load them from config, env or discovery.
6. **Never install boot, auto-start or scheduled services.** Give the owner the start command instead.
7. **Models: poke before inference.** Check that the exact model is loaded before calling it. Never silently load, unload or swap a model, or touch a model another session is using.
8. **Evidence over claims.** Never report a test, benchmark, model readiness or release that was not actually run. Report failures with their output.
9. **Tests live where the repo says.** Pothik's tests live in `Pothik-Tests`. Cross-project suites live in `MasterTests`.
10. **Plain English** in docs, commits and reports. Keep them short.
