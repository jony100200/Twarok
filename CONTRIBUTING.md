# Contributing to Twarok

Thank you for looking. Twarok is small enough that one person can read all of it, and the rules below keep it that way.

## What helps most

1. **Numbers from your card.** Run the quick start on your own GPU and open an issue with the `doctor` output, the `run` decision lines, and the `tok/s` the server reports for a 256-token greedy decode. Say the card, driver version, OS, RAM and the exact GGUF (name and SHA-256). Reported numbers are listed as reported, never as verified, until someone reproduces them.
2. **A model that the planner places badly.** Attach the `doctor --json` output and the model's header summary (`twarok inspect`), not the model file.
3. **A failing prompt from the quality set**, or a new prompt whose answer can be graded without an LLM: an exact answer, a code function with test cases, or a tool call with expected arguments. See `docs/quality/prompt_set_v1.json` for the shape.

## Rules for code

- **Measure before you claim.** A change that says "faster" comes with a receipt: same card, same file, same flags, stock versus Twarok, output hashes. The changelog states what was measured and what was not.
- **Fail closed.** A flag the engine does not advertise is refused, not dropped. A plan that cannot fit says why, with the numbers.
- **No hidden rules.** Every floor, reserve and threshold is a named constant with a comment that says what measurement justified it. If you cannot name the measurement, do not add the rule.
- **The native tree is pinned.** `engine/native` is imported from a locked source list; do not edit it by hand. Engine changes go to the fork and arrive through `scripts/relock_native_engine.py`.
- **Nothing private.** No machine paths, no personal data, no model weights in the repository. The Rust `cargo run --locked -- repository-privacy` gate runs in CI and must pass.

## Before you open a pull request

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
python -m unittest discover -s scripts -p "test_*.py"
python scripts/verify_engine_snapshot.py
cargo run --locked -- repository-privacy
```

Keep the change focused, explain in the description what you measured, and put the evidence boundary in the changelog entry: what the change proves, and what it does not.

## Scope

Twarok serves one model on one machine. Multi-machine orchestration, model downloads and schedulers live elsewhere in the suite and are out of scope here; a pull request that adds a second scheduler will be declined kindly.
