# Native inference engine

This is Twarok's **source-controlled native inference engine** directory. It is
integrated into the Twarok repository, not a Git submodule, link to a local installation,
or a replacement for Ongon's model orchestration.

## Migration status

The source parity lock, [`source-lock.json`](source-lock.json), records **3,517 pinned
native source/build files** from the maintained KS llama.cpp fork, across CPU,
CUDA, Vulkan and SYCL paths. All 3,517 are present in `native/`, pinned to
`d88bdcf7cdfd2db2eefa4706191f9b4016866473`, preserving their original
relative paths. The pin moved on 2026-11-03 from `f701afc7` (KS base `c6fb3b5`, upstream
0.7.0-dev) to `d88bdcf7` (KS main rebased onto upstream **v0.8.0**, 36 KS commits) with
`scripts/relock_native_engine.py` followed by the audited importer; the two privacy
overrides re-derived to the same pinned blobs. The manifest independently verifies 3,490 original Git blobs
and exactly two hash-pinned privacy-only substitutions.

The import includes the KS planner, multi-GPU policy, expert cache, KV policies,
speculative selector, BlobPager, MoE cache, server cache, checkpoint IO and tests.
The source/digest gate passed. A local Windows MSVC CPU-only `llama-server`
build and all nine model-free KS regressions also passed. Twarok's Rust host
passes its model-free acceptance checks independently.

A hosted Linux CPU-only `llama-server` compile also passed in
[acceptance run 41420311696](https://github.com/jony100200/Twarok/actions/runs/41420311696);
Linux and Windows Rust checks passed in that run. Real-model output
equivalence, Intel SYCL, CUDA and Vulkan execution remain **unverified**.
Source parity and passing CPU compilers do not establish inference speed or
model correctness. See the [manual real-model acceptance guide](../docs/maintainers/REAL_MODEL_ACCEPTANCE.md).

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
python scripts/import_native_engine.py --source PATH_TO_LOCAL_KS_CLONE --revision d88bdcf7cdfd2db2eefa4706191f9b4016866473
```

An authenticated `--remote GIT_SOURCE_URL` is also supported where no local
checkout exists. When the privacy review and diff are accepted, repeat with
`--apply` in a clean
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
source parity; a Windows MSVC CPU-only build and nine model-free KS regressions
have passed locally. This does not establish model-output correctness, Intel
SYCL performance, or GPU compatibility.

The completed distribution will be built from version-pinned, platform-specific
source and packaged with checksums. Neither the source tree nor build scripts will
refer to a developer's drive letter or a fixed local model installation.

A SYCL or CUDA engine build additionally needs vendor runtime DLLs that are not
ggml/llama/mtmd names, so a bundle built without them exits with
`STATUS_DLL_NOT_FOUND`. `scripts/package_release.py build` accepts repeatable
`--runtime-dir PATH` and `--runtime-lib NAME` options; each requested name must
match the strict vendor allowlist, exist in exactly one supplied directory, and is
then recorded under `runtime_libraries` in `MANIFEST.json` and named in the bundle's
`README.txt`. Unlisted or oversized vendor libraries fail the build, and `verify`
rejects any `bin/` runtime library that the manifest does not record with a matching
SHA-256. Bundling a file attests its bytes only, not that the DLL set is complete
or that the GPU path runs on the target machine.

Twarok is one product: the Rust service plus its maintained native inference engine.
Ongon remains the authoritative owner of model placement and leases.
