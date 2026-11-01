# Native inference engine

This is Twarok's **source-controlled native inference engine** directory. It is
integrated into the Twarok repository, not a Git submodule, link to a local installation,
or a replacement for Ongon's model orchestration.

## Migration status

The source parity lock, [`source-lock.json`](source-lock.json), now records the **3,492 pinned native source/build files** from the original KS fork, across CPU, CUDA, Vulkan and SYCL paths. It intentionally excludes original development documentation, media, model/vocabulary fixtures and machine configuration. Exactly **43** of those locked source files are physically present in Twarok today. A lock entry is proof of inventory only; it is not the imported file content.

The first audited source slice contains **43 files** from the maintained llama.cpp
fork, pinned to `f701afc74121816cf31f424c0f76f2b069cbc824`. It brings the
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
    source-lock.json
  tests/           Rust integration tests
```

## Cloud migration acceptance

[`native-source-migration.yml`](../.github/workflows/native-source-migration.yml)
is manually dispatched with a successful KS native baseline run ID. It downloads
**only the sanitised private source artifact**, not an unredacted checkout,
and independently verifies each file against Twarok's pinned lock. The private
artifact is short-lived and the run must have completed successfully.

The workflow needs the Twarok Actions secret `TWAROK_SOURCE_READ_TOKEN` with
read access to Actions artifacts in the private KS source repository. This
credential is never stored in Git history or passed to the source importer.
Without it the job stops before download and makes no repository changes.
A hosted Linux CPU `llama-server` compilation, nine model-free KS regressions,
Rust checks and source/privacy integrity must pass **before** a direct commit
to Twarok's private `main`.

Neither source-lock integrity nor a successful CPU build establishes Intel SYCL,
CUDA, Vulkan, model correctness or cross-machine parity.

## Private, source-only transfer bundle

The private KS fork also runs a hosted Linux/Windows native CPU reference test
and a strict frozen-source privacy audit. Only when both succeed does its
`twarok-native-baseline.yml` workflow generate the short-lived private
`twarok-native-source-private-bundle` artifact. The archive retains the full
locked native source and applies **only the two exact, hash-verified privacy
redactions**.

Twarok can verify that sealed bundle independently, without a private Git
checkout, through:

```sh
python scripts/import_native_bundle.py --bundle PATH_TO_EXTRACTED_PRIVATE_BUNDLE
```

The default is a **dry-run**, which rejects missing, added, renamed, modified,
duplicate, symlinked, traversing, oversized or privacy-unsafe files. To install
into a clean Twarok checkout after inspection, add `--apply`. This route
does not eliminate the need to transfer the private artifact into the Twarok
runner through an authorised channel; it avoids relying on the source repo's
credential within the importer itself.

## Portable completion workflow

The scripts below require only Python 3 and Git. They can run in a clean cloud
workspace with access to the maintained source repository. No particular Windows
drive, CPU/GPU, local model, or existing native-server installation is required.

First audit a full source snapshot against its pinned commit; this is read-only:

```sh
python scripts/import_native_engine.py --remote GIT_SOURCE_URL --revision f701afc74121816cf31f424c0f76f2b069cbc824
```

When the privacy review and diff are accepted, repeat with `--apply` in a clean
checkout. The importer permits only native build/source paths, skips binary model
fixtures, preserves the two audited privacy overrides, checks input size and
path traversal, and replaces the staged native directory without mixing
unrelated files. The manifest then records the new content digest.

```sh
python scripts/verify_engine_snapshot.py
python -m unittest discover -s scripts -p "test_*.py"
```

The hosted verification workflow checks source identity and model-free Rust
acceptance on clean runners. Native CMake CPU compilation is gated on complete
source parity; even a passing build will not establish model-output correctness,
Intel SYCL performance, or GPU compatibility.

The completed distribution will be built from version-pinned, platform-specific
source and packaged with checksums. Neither the source tree nor build scripts will
refer to a developer's drive letter or a fixed local model installation.

Twarok is one product: the Rust service plus its maintained native inference engine.
Ongon remains the authoritative owner of model placement and leases.
