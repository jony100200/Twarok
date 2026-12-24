# Native inference engine

Twarok includes a pinned llama.cpp-compatible C/C++ backend under native/. The Rust host provides local serving, model inspection, placement planning and diagnostics.

The source lock (source-lock.json) and manifest (source-manifest.json) record the exact native revision and file inventory. Verify both before compiling or packaging:

    cargo run --locked -j 1 -- native-snapshot
    cargo run --locked -j 1 -- native-parity --require-complete

The current native snapshot contains 3,750 files, including two audited privacy-only substitutions and one separately pinned local functional change (Intel SYCL strided SCALE). Preserve original notices and provenance. Source integrity is not a substitute for model or hardware acceptance.

The licenses of the code it contains are in [LICENSES.txt](LICENSES.txt).

See [build and release instructions](../docs/maintainers/RELEASE.md) and [hardware compatibility](../docs/COMPATIBILITY.md).
