# Native inference engine

This is Twarok's **source-controlled native inference engine** directory. It is
integrated into the Twarok repository, not a Git submodule, link to a local installation,
or a replacement for Ongon's model orchestration.

## Migration status

The first audited source slice contains **43 files** from the maintained llama.cpp
fork, pinned to `f89dd05340bb836e29721cd2a3d735bee80c765c`. It brings the
KS-specific memory planner, multi-GPU policy, expert cache, KV policies, speculative
selector, tensor taxonomy, BlobPager, MoE cache, decision API, server disk cache,
checkpoint IO and corresponding tests, preserving their native source paths.
The source manifest records the original blob identifiers and two small privacy
sanitisations.

**The native tree is incomplete and must not be advertised or compiled as a finished
engine yet.** Core source dependencies, complete CMake build inputs, other backends and
runtime assets still require a separate source-only import and audit. Twarok's existing
Rust host continues to work independently. No GPU inference was run during this import.

## Target structure

```text
Twarok/
  src/             Rust host, gateway and diagnostics
  engine/
    native/        Native inference source, matching the original relative paths
    source-manifest.json
  tests/           Rust integration tests
```

The completed distribution will be built from version-pinned, platform-specific
source and packaged with checksums. Neither the source tree nor build scripts will
refer to a developer's drive letter or a fixed local model installation.

Twarok is one product: the Rust service plus its maintained native inference engine.
Ongon remains the authoritative owner of model placement and leases.
