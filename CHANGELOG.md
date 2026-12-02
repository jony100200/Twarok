# What's new in Twarok

## Unreleased — Performance and Agent preview

- **Better memory placement:** inspect GGUF headers, available memory and backend capabilities before choosing a model layout.
- **Faster supported sparse models:** cache frequently used experts on the GPU while keeping other experts in host memory. Measured development results depend on the selected model and placement.
- **More control:** choose exact, balanced or fast routing where the native backend supports it. Approximate routing can change answers.
- **Easier agent connections:** local OpenAI-compatible serving and client configuration helpers.
- **Smaller tool prompts (experimental):** optional capability planning selects relevant tool families, preserves required tools and falls back when uncertain.
- **Clearer onboarding:** quickstart, hardware guide, agent integration, performance reference and product roadmap.

Windows CPU and Intel Arc Pro B60 SYCL packages have passed local real-GGUF first-token checks at prior revisions. The reconciled tool-family planner at `81b128d` passed 240 Rust tests with two intentionally ignored heavy tests and strict Clippy. The current source is a development candidate, not a published binary release. Refreshed package acceptance, real agent-task savings and independent hardware qualification remain open.

[Performance evidence](docs/PERFORMANCE.md) · [Getting started](docs/GETTING_STARTED.md)
