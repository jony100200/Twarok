# Twarok — offline release candidate gate

This procedure produces a **CPU binary release candidate** from already-built
executables. It does not build or load a model, contact the network, install
drivers, start a service, or publish anything. Passing an archive checksum
is not proof of executable provenance or inference correctness.

## Local release verification

Porikkha's `acceptance`, `source`, `release` and `bootstrap` profiles are the local automated verification contract. Setu can run the equivalent commands with one build worker and serial tests when the Porikkha agent is unavailable. Record the exact commit and exit status; do not mark a skipped or incomplete gate as passed. GitHub Actions is optional and manually dispatched; no hosted CI result is required to run the local gates.

Before publishing a Windows alpha, verify the CPU and Intel SYCL archives separately using the bundled runtime, `release-verify`, `release-pe-imports` and explicitly admitted real-model `release-first-run`. Keep GPU allocation evidence and the native source pin with the private receipt. A successful local package check does not establish fresh-machine compatibility.

## Historical CPU-only preview decision

The first user-facing release can be labelled **v0.1.0-alpha — Windows x64
AVX2 CPU only**. Its minimum functional gate is: build the bundled Rust host
from reviewed code; package it with the pinned native CPU engine and four
explicit x64 MSVC/OpenMP runtime DLLs; verify archive SHA/manifest/PE imports;
execute one owned real GGUF CPU first-token test plus a real `twarok run` →
`/v1/chat/completions` response; run independent Rust acceptance; and publish
a source commit/tag/ZIP/checksum that agree. [CPU_ALPHA.md](CPU_ALPHA.md) is
the planned user quickstart. Do not advertise GPU, SYCL, Vulkan, CUDA or Linux
runtime support from that CPU-only artifact.

The R3E17 app-local ZIP and R3E19 `twarok run`/chat path have passed on the
developer Windows 11 x64 PC. **Clean Windows, other AVX2 CPUs, long workloads,
and independent reproducible builds have not passed.** Those limitations may
be stated plainly for an *experimental* first alpha rather than silently
treated as fully supported. They remain strong acceptance gates before a
stable or broad-compatibility release.

Publication itself is separate: verify main-branch integration, review privacy
including non-signature history risks, freeze exact source and build hashes,
obtain an explicit public visibility/distribution decision, then verify the
public page and download actually work. The repository was private when this
gate was prepared. A private repository asset is not a public distribution.
Do not switch GitHub repository visibility or upload publicly before review.

## Interrupted native source import recovery (Rust)

The native transfer importer requires an explicit `--apply` flag and stages under `engine/.native-apply-PID-NN`. Replacing the native tree and manifest takes several filesystem renames; it is **not a crash-atomic transaction**.

If an import is interrupted, preserve the original backup and inspect the exact journal directory under `engine/`:

```sh
cargo run --locked -- native-recover --journal .native-apply-PID-NN
```

Inspection validates every candidate original source file and manifest against the Git index and rejects unrecognised, modified or symlinked backups. To explicitly restore the verified pre-import tree:

```sh
cargo run --locked -- native-recover --journal .native-apply-PID-NN --restore
```

Rust uses a persistent, Git-ignored `engine/.native-apply.lock` with an operating-system-exclusive file lock. A concurrent Rust importer prevents recovery; an unlocked valid marker left after a process crash is reusable. Unrecognised legacy markers fail closed and require operator inspection. Recovery quarantines partially installed data inside the journal and preserves the journal itself for review. Verify the recovered Git checkout before explicitly cleaning the retained journal. A new `--apply` is refused while interrupted staging remains. This does not provide power-failure atomicity or protect against uncooperative external writers.

## Acceptance prerequisites

Before preparing a public repository, run
`twarok repository-privacy --history --secrets` on the reviewed checkout.
`--history` detects sensitive filenames anywhere in reachable Git history,
including files later deleted. `--secrets` additionally reads reachable Git
blob contents using a bounded batch reader and a deliberately limited set of
high-confidence credential patterns. It returns redacted rule counts, never
matched content or object locations, and fails closed on incomplete scans.
One exact immutable upstream documentation blob containing a literal sample
database URL is exempted only when its historical blob ID and the placeholder
itself match; a changed blob or another matching URL is not exempt.
The R3E13 scan passed across 4,245 reachable blobs (83,056,429 bytes) with
one audited vendor example and no unresolved high-confidence matches.
This is **not an exhaustive secret guarantee**: unknown patterns, obfuscated
values, unreachable/reflog objects and commit messages still require a
separate review before making the repository public.

1. Use a clean, reviewed commit. Run native inventory checks:
   `cargo run --locked -- native-snapshot`,
   `cargo run --locked -- native-parity --require-complete`, and
   `python -m unittest discover -s scripts -p "test_*.py"`.
2. Run `cargo fmt --all -- --check`,
   `cargo check --locked --all-targets`,
   `cargo clippy --locked --all-targets -- -D warnings`, and
   `cargo test --locked --all-targets`.
3. Build the Rust host with `cargo build --release --locked`.
   Compile the pinned native `engine/native` llama-server for the **same**
   target OS and architecture. Record the exact compiler and configuration.
4. Ensure native `llama-server` and its `ggml`, `llama`, and `mtmd`
   dynamic libraries are in the same native output directory. This bundle
   does not automatically discover system or vendor runtime dependencies.
   Verify any remaining dependency on a clean target system.

For a small, CPU-only Windows candidate, configure the pinned native tree in
an **isolated** build directory, not an existing shared build directory:

```powershell
$sourceLock = Get-Content engine/source-lock.json | ConvertFrom-Json
cmake -S engine/native -B build/native-cpu -G "Visual Studio 17 2022" -A x64 `
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF `
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF `
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF `
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF `
  -DLLAMA_CURL=OFF `
  "-DLLAMA_BUILD_COMMIT=$($sourceLock.source_commit)" -DLLAMA_BUILD_NUMBER=0
cmake --build build/native-cpu --config Release --target llama-server --parallel 2
cargo build --release --locked -j 1
```

Disable both the local UI build and prebuilt UI downloads for a headless
release. Use a fresh build directory without cached or manually supplied UI
assets; the current native build can otherwise embed previously downloaded
assets even when both switches are off. A headless build should report
`UI: embedded 0 assets`. Check `llama-server --version` against the
intended checkout before packaging: an old CPU build can pass archive hash
checks while containing a different engine revision.
`LLAMA_BUILD_TOOLS=ON` is required because upstream CMake nests the server
target under `tools/`; disabling it silently omits the `llama-server` project.
When the native source is vendored inside Twarok's Git checkout, CMake's
automatic Git metadata can name Twarok's host commit instead of the pinned
native commit. Set the version override from `engine/source-lock.json`,
verify the exact `--version` output, and save the source-integrity results,
CMake cache options, compiler identity and binary SHA-256 values as a private
build receipt. R3E14 rebuilt the Windows AVX2 CPU engine in a new isolated
directory with these checks; its `llama-server --version` reports the pinned
`ffa301955ea07820b6bb238b04ebe8b25f21d877` commit instead of the older
binary's unrelated `74198da` version. The pinned snapshot includes two
explicitly audited overrides. This is traceable **local** build provenance,
not an independent bit-for-bit reproducible-build attestation.
R3E15 verified the **fresh R3E14 ZIP**, SHA-256
`827eebac17ce51b2144d1ebecc5b01629e78c26971ae0f9110e11dbc681710e0`,
with a real 1.27 GB GGUF and `release-first-run --execute-model --backend cpu
--gpu-layers 0`. The strict bootstrap reported `first_token_verified: true`,
correct/matching native direct/gateway outputs, and owned native-process
cleanup (8.968 s total, 6.539 s smoke, 3.302 s startup); the existing
independently managed Ornith service stayed healthy. A preflight rejected an
earlier attempt with less than 6 GiB free RAM before loading any model.
The extracted ZIP's Rust gateway separately passed 2/2 non-streaming and 1/1
streaming correctness comparisons using Ornith, without loading a new model.
These are development-machine tests. Fresh Windows/MSVC/OpenMP dependencies,
CPU ISA portability and independent reproducibility are not certified.
`GGML_NATIVE=OFF` is also essential here: when enabled on an AVX-512-capable
build machine it can silently produce an AVX-512-only CPU engine. This recipe
explicitly targets **AVX2** as its minimum supported CPU instruction set;
AVX2 is not universal across all x86-64 machines. Do not call this an
all-x86-64 release until older CPU compatibility has been tested separately.
An MSVC build also requires an explicit dependency audit. On the verified
AVX2 candidate, `dumpbin /DEPENDENTS` showed external `VCOMP140.dll`
(OpenMP), `MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`, and Windows
runtime imports. These are **not** bundled by the Rust ZIP packager. The
matching Visual C++ runtime must be present on the destination system; only
a real fresh-machine acceptance can close that dependency gate.

Run `twarok release-pe-imports <release.zip>` to inspect the **direct PE
import tables** of every x86-64 executable and DLL in an integrity-verified
Windows archive, without executing or loading any binary. The R3E12 CPU ZIP
inventory found seven bundled native DLLs and four **external** vendor runtime
imports: `msvcp140.dll`, `vcomp140.dll`, `vcruntime140.dll`, and
`vcruntime140_1.dll`. All four were present in System32 on the development
machine. The report is `INVENTORY_ONLY`: it does not certify versions,
transitive OS dependencies, delay-load imports, or any clean-machine runtime.

For an **optional app-local Windows CPU ZIP**, the Rust packager can now
include the four exact DLLs above through repeated `--runtime-dir` and
`--runtime-lib` arguments. Source them from the matching **x64 Visual Studio
Redist** directories (`VC/Redist/MSVC/<toolset>/x64/Microsoft.VC143.CRT`
and `.../x64/Microsoft.VC143.OpenMP`), not from the running Windows
`System32` installation. Example, after locating the installed x64 folders:

```powershell
twarok release-build --root . --platform windows-x86_64 --variant cpu `
  --host target/release/twarok.exe `
  --native-dir build/native-cpu/bin/Release --output-dir dist/cpu-app-local `
  --runtime-dir $crtDir --runtime-dir $openMpDir `
  --runtime-lib msvcp140.dll --runtime-lib vcomp140.dll `
  --runtime-lib vcruntime140.dll --runtime-lib vcruntime140_1.dll
twarok release-verify dist/cpu-app-local/twarok-0.1.0-windows-x86_64.zip
twarok release-pe-imports dist/cpu-app-local/twarok-0.1.0-windows-x86_64.zip
```

The runtime file names are allowlisted, explicitly requested, hashed and
listed in `MANIFEST.json`; the default bundle remains unchanged. Confirm the
PE-import report's remaining external imports after bundling, and update
packaged runtime DLLs when deploying a new runtime version. App-local
dependencies reduce prerequisites but **do not prove** clean-Windows
compatibility, CPU ISA support or complete transitive/delay-load closure.

R3E17 tested the exact R3E16 app-local CPU archive at manifest revision
`7ac6bc14aa190b433a05740ec451f066c09f5d0a`, SHA-256
`cca219cebe5eb97a6ea166b7c2686d2238fd3fde341aed973ffc9cbc4d9f5e04`.
`release-verify` and `release-pe-imports` passed (11 bundled DLLs and **zero**
remaining direct external MSVC/OpenMP runtime imports). An explicitly admitted
1.27 GB GGUF loaded through the archive's own CPU native server, produced
correct/matching native direct and Rust-gateway arithmetic replies, and
reported `first_token_verified: true`, `native_process_stopped: true`,
`gpu_layers: 0` (10.968 seconds total; 8.584 seconds native smoke; 5.498
seconds model startup). The existing external model server remained healthy.
This completes development-machine CPU inference acceptance for the **app-local
ZIP itself**. The only unresolved Windows portability check requires a
different Windows environment: unpack this exact SHA-256-verified archive,
confirm the bundled x64 CRT/OpenMP DLLs resolve locally, then perform bounded
`release-first-run --execute-model --backend cpu --gpu-layers 0` with one
authorized small GGUF. Record the actual OS/CPU AVX2 capability, outcome,
native cleanup and bundle SHA-256; do not infer a clean-machine pass from
this development-machine result.

## Create and verify an offline candidate

### R3E18: portable clean-Windows acceptance without Rust/Python installed

Windows PowerShell 5.1 on the **target** machine can run the repository's
`scripts/windows_cpu_alpha_acceptance.ps1`. It checks the pinned ZIP SHA-256
**before extraction**, Windows x64 and the OS's AVX2 feature bit, the bundled
Rust archive verifier, PE import inventory, four app-local runtime DLLs,
and the bundled model-free first-run. It emits a redacted, machine-readable
receipt and fails closed with a nonzero exit code. A real CPU first-token check
requires **both** an existing small GGUF and `-ExecuteModel` (never implicit).
Only the model size reaches the receipt, not model paths or generated text.

```powershell
$zip = 'dist/r3e16/twarok-0.1.0-windows-x86_64.zip'
$sha = 'cca219cebe5eb97a6ea166b7c2686d2238fd3fde341aed973ffc9cbc4d9f5e04'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/windows_cpu_alpha_acceptance.ps1 `
  -Archive $zip -ExpectedSha256 $sha
# For an explicitly approved model test on a separate Windows environment,
# additionally provide -Model 'C:/some/small.gguf' -ExecuteModel.
```

On supported Windows 11 Education/Pro/Enterprise systems, the accompanying
`scripts/new_windows_sandbox_acceptance.ps1` prepares a **private** `.wsb`
file without starting the Sandbox or changing Windows features. It maps the
exact verified ZIP and test script read-only, an optional approved GGUF folder
read-only, and a separate receipts folder writable to the host. Networking,
vGPU and clipboard sharing are disabled; memory defaults to 6144 MiB.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/new_windows_sandbox_acceptance.ps1 `
  -Archive $zip -ExpectedSha256 $sha `
  -OutputDirectory dist/r3e18-sandbox-acceptance `
  -Model 'C:/path/to/approved-small.gguf' -ExecuteModel
# Then, on a system with Windows Sandbox already enabled, open the generated
# dist/r3e18-sandbox-acceptance/Twarok-CPU-Alpha.wsb file.
# The acceptance receipt is written to its private receipts/ directory.
```

Enabling Windows Sandbox is an **administrator action** under Windows optional
features (`Containers-DisposableClientVM`) and may require a reboot. The
packaging scripts never request elevation, enable that feature, or launch a
guest automatically. Before launching a 6144 MiB guest, check host memory
and any running models; do not starve the existing inference service.

R3E18 development-machine verification: the model-free portable runner
passed against the exact R3E16 ZIP; SHA-mismatch and model-without-opt-in
cases failed closed; both offline scripts executed and the generated `.wsb`
parsed with networking and vGPU disabled. **A Windows Sandbox guest was not
launched**, so clean-guest acceptance remains open. Windows Sandbox uses the
host's OS build and virtualized CPU: even a successful run is not proof of
different Windows versions, CPU models or bare-metal machines.

Pass the actual build paths; the following Windows command is illustrative.
The native output location depends on your CMake generator.

```powershell
cargo run --locked -- release-build `
  --platform windows-x86_64 `
  --host target/release/twarok.exe `
  --native-dir build/native-cpu/bin/Release `
  --output-dir dist
cargo run --locked -- release-verify dist/twarok-0.1.0-windows-x86_64.zip
```

For a GPU engine build pass `--variant vulkan`, `--variant sycl` or
`--variant cuda`; the archive name gains that suffix and the manifest records
it. Before packaging any engine, run `<native-dir>/llama-server --version` and
check that the build commit matches the native tree pinned in
`engine/source-lock.json`: the packager hashes what it is given and cannot
tell a stale build from a current one. A SYCL engine also needs the vendor
runtime DLLs it imports placed beside it; stage them in **one** directory and
request each by name with `--runtime-dir DIR --runtime-lib NAME` (the
approved names are enforced by the Rust `release_bundle.rs` allowlist). Walk the PE import tables
of `llama-server`, `ggml-sycl.dll` and the Unified Runtime adapters to find
the set for a given oneAPI release rather than copying a whole `bin` folder.

### Windows Intel SYCL toolchain preflight

Initialize the x64 Visual Studio developer command environment **before** loading
the installed oneAPI environment. In a Command Prompt:

```bat
call "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat"
call "%ONEAPI_INSTALL%\setvars.bat" --force
sycl-ls
```

Set `VS_INSTALL` and `ONEAPI_INSTALL` to the installed roots. Ensure Ninja is
available. A missing `kernel32.lib` or manifest tool at the compiler-link check
indicates an incomplete Windows SDK environment, not a GPU kernel failure.

For the optimized configuration, install the GPU-enabled oneDNN development
package and supply its CMake directory if it is not automatically detected.
Keep `GGML_SYCL_DNN=ON`; a runtime-only copy of `dnnl.dll` cannot satisfy the
development dependency. Supply the Level Zero SDK include directory and import
library explicitly when discovery fails. In PowerShell started from the
initialized developer environment:

```powershell
$pin = (Get-Content engine/source-lock.json -Raw | ConvertFrom-Json).source_commit
cmake -S engine/native -B build/native-sycl -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx `
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF `
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_DNN=ON `
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF `
  "-DDNNL_DIR=$dnnlCmakeDir" `
  "-DLEVEL_ZERO_DEV_INCLUDE_DIR=$levelZeroSdk/include" `
  "-DZE_LOADER_LIB=$levelZeroSdk/lib/ze_loader.lib" `
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF `
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF `
  -DLLAMA_CURL=OFF "-DLLAMA_BUILD_COMMIT=$pin" -DLLAMA_BUILD_NUMBER=0
cmake --build build/native-sycl --target llama-server --parallel 1
```

The command assumes `$dnnlCmakeDir` points to a GPU-enabled oneDNN package and
`$levelZeroSdk` points to the installed Level Zero SDK. An explicitly labeled
baseline without oneDNN may instead use `-DGGML_SYCL_DNN=OFF` and omit
`DNNL_DIR`. That baseline is not evidence of optimized prefill or oneDNN
performance. Check the CMake output for successful MKL and Level Zero discovery.
Successful configuration or a standalone SYCL kernel probe does not qualify a
Twarok GPU package; the actual native server, bundled runtime dependencies,
strict model acceptance and positive GPU allocation/offload evidence must pass.

On Linux, use `--platform linux-x86_64`, the host named `twarok`,
and a native output directory containing `llama-server` and the
appropriate `.so` files. Unsupported platforms fail explicitly rather than
being relabelled.

### Linux acceptance from a Windows-connected Setu node

Setu's Windows-to-Linux path mapping gives the Linux worker access to the
same files, but **does not translate Git worktree metadata**. A linked Windows
worktree can have a `.git` file pointing at an absolute Windows path, which
Linux Git cannot resolve. Do not edit that pointer or repurpose another
agent's checkout. Also avoid interpreting cross-OS line-ending changes in a
shared Windows checkout as real source changes.

Instead prepare a separate reviewed checkout with its own `.git` directory
and LF files, then verify its cleanliness from **both** hosts:

```sh
git -c core.autocrlf=false clone --local --branch <reviewed-branch> <source-repo> <isolated-checkout>
git -C <isolated-checkout> config core.autocrlf false
git -C <isolated-checkout> status --short
```

Use the actual paths permitted by the existing Setu worker. Prefer an
isolated Linux-native filesystem checkout for compilation. Setu's Linux
worker may permit a narrow set of read-only commands but reject Cargo or
CMake commands under its trusted-command policy. A successful `pwd`, `uname`
or Git status proves **transport/checkout access only**, never a Linux
binary build or release acceptance. Obtain an approved build/test command
profile before running Linux compilation; do not bypass the worker allowlist.

The Rust release builder is the default; the previous `scripts/package_release.py`
remains available as a parity oracle/rollback until remote Windows and Linux
release gates are accepted. The Rust and Python ZIP writers can emit different
compressed archive bytes and thus different whole-ZIP SHA-256 values. Their
member bytes, manifest, fixed timestamps and permissions are compared instead;
each Rust writer build is reproducible under the same dependency/toolchain
configuration. Re-run release verification after moving an archive.

The archive includes `bin/twarok`, `bin/llama-server`, only recognised
native libraries, `README.txt`, and `MANIFEST.json`. It excludes GGUF,
model projectors, weights, keys, credentials and account configuration.
All files have recorded SHA-256 checksums and deterministic archive ordering.
The tool refuses an existing archive and refuses packaging from a dirty
tracked checkout.

A successful `release-verify` means the archive matches its internal manifest.
It does **not** prove that the binaries were built from the stated commit,
that DLL/SO dependencies are complete, or that hardware inference works.
Those proofs require build receipts and a clean-machine execution test.

## Candidate smoke and public release conditions

On a fresh Windows/Linux machine, first verify `twarok --help` and
`llama-server --version` without loading a model:

```
cargo run --locked -- release-first-run dist/twarok-<version>-<platform>-<variant>.zip
```

The Rust command reuses the release ZIP verifier, extracts only verified regular
members into a disposable private directory, scrubs inherited environment
variables, and runs two bounded subprocesses. Its Rust-owned process-tree
containment shuts down descendants before joining output pipes, including when
the parent executable exits or times out (Windows Job Object; Unix process group). It records a model-free JSON
receipt, fails on an empty/nonzero/timeout result, and cleans temporary files.
Use it only for a bundle whose origin you trust: internal SHA-256 manifests
alone are not signed build provenance. It performs no model inference.

A Rust strict smoke-receipt acceptance function checks schema, exact
backend/model bytes, arithmetic correctness, owned-native cleanup and positive
GPU evidence before accepting first-token reports. A fabricated JSON receipt
is not hardware proof; run this only with a trusted, provenance-checked bundle.

An already-loaded compatible model server can also be used to validate the
**Rust gateway alone**: start `twarok serve` on an otherwise unused loopback
port, pointing `--upstream` at that server, then compare a bounded set of
direct and gateway completions using `twarok bench --execute --require-correctness`.
Check non-streaming and streaming separately, and stop the owned gateway
afterward. This must not restart, replace, or load the upstream model. Passing
gateway checks proves forwarding, **not** the bundled native engine, CPU
first-token release acceptance, GPU offload, or better inference throughput.

The Rust first-run command now supports an explicitly selected model/GPU
gate using the bundle's own existing `twarok smoke --execute`, with the
bounded owned-process tree and scrubbed runtime environment. Its smoke
receipt is parsed and validated before only an allowlisted summary is emitted;
model paths, prompt/output text and arbitrary native logs are not copied into
the first-token receipt. The Python wrapper remains a comparison/rollback tool.
Do not enable the model gate in default CI.
The selected first-token backend must match the ZIP's engine variant exactly,
including CPU. Use the CPU ZIP for CPU first-token acceptance; a successful
CPU fallback from a GPU ZIP cannot establish CPU release acceptance.

Before launching any archive executable for an opt-in model gate, Rust reuses
the existing bounded GGUF header inspector and rejects invalid headers,
missing architecture metadata and models with no tensors. This checks only
headers, not tensor payload integrity or inference correctness; a successful
header check is never first-token proof.

Then, with a deliberately selected small owned GGUF and sufficient memory, run
the first-token gate from the same extracted bundle. It drives the bundle's own
`twarok smoke --execute` in the scrubbed environment: one bounded generation
directly and one through the gateway, exact-match output, owned-child cleanup,
no listener left on loopback, and for a GPU backend the strict GPU-evidence
gate (a bundle that silently fell back to the CPU fails):

```
cargo run --locked -- release-first-run dist/<bundle>.zip --model path/to/small.gguf --execute-model
cargo run --locked -- release-first-run dist/<bundle>.zip --model path/to/small.gguf --execute-model --backend vulkan --device Vulkan0
```

The receipt carries `first_token_verified: true` only when every check held;
nothing about the model but its size is recorded. Record model digest, target
OS and build commit in the **private** engineering record, not in the public
package. The receipt is fresh-machine evidence only when produced on one.

The Windows CPU AVX2 candidate at reviewed source revision
`ffd23de7038b179cac16baafc383afc3125c2350` passed an explicitly opted-in
small-GGUF first-token test on its development machine (R3E11): bundled native
engine, direct and gateway correct/matching output, bounded startup and owned
process cleanup all passed. An unrelated existing model service remained
healthy. This confirms the **CPU development-machine first-token gate**, not
clean Windows dependency/ISA portability, GPU or Linux support, or source-to-
binary provenance. Keep the detailed model and runtime receipt private.

Before publication, validate artifact provenance, all runtime libraries,
full repository history privacy, dependency scanning, Windows and Linux
native start-up, tests, and rollback instructions. GPU backends (SYCL,
CUDA, Vulkan) require separate explicit compilation and performance evidence.
Do not label any of these gates PASS merely because packaging succeeded.
