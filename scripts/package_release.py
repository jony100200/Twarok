"""Deterministic, offline Twarok CPU release-bundle builder and verifier.

No compilation, model loading, services, downloads or credentials. Bundle only
explicitly supplied host/native executables and native inference libraries, plus
explicitly requested vendor runtime DLLs for GPU builds.
A passing bundle check attests file integrity, not runtime compatibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

PLATFORMS = {"windows-x86_64": ".exe", "linux-x86_64": ""}
EPOCH = (1980, 1, 1, 0, 0, 0)
# The SYCL engine's ggml-sycl.dll carries ahead-of-time kernels for the target
# GPU architecture and measured 272,408,576 bytes for bmg_g21 (2026-11-04), so
# one component may be up to 512 MiB; the whole archive stays bounded below.
MAX_BINARY_SIZE = 512 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED = 768 * 1024 * 1024
LIBRARY_NAME = re.compile(
    r"^(?:lib)?(?:ggml|llama|mtmd)(?:[-_][a-z0-9_-]+)?(?:\.so(?:\.\d+)*|\.dll|\.dylib)$",
    re.IGNORECASE,
)
# Vendor runtime DLLs a SYCL/CUDA engine build needs beside llama-server. Only
# these names may be bundled, and only when the operator requests them.
RUNTIME_LIBRARY_NAME = re.compile(
    r"^(?:sycl\d+|mkl_[a-z0-9_]+(?:\.\d+)?|dnnl|tbb\d*|svml_dispmd|libmmd|libiomp5md"
    r"|ur_[a-z0-9_]+|pi_[a-z0-9_]+|umf|libhwloc-\d+)\.dll$",
    re.IGNORECASE,
)
COMMIT = re.compile(r"^[0-9a-f]{40}$")
# Engine variant tag in the manifest and (for GPU builds) the archive name: the
# compute backend the bundled llama-server was compiled for. "cpu" is the
# default and keeps the existing CPU candidate archive name unchanged.
VARIANT = re.compile(r"^(?:cpu|vulkan|sycl|cuda)$")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_component(path: Path, root: Path | None = None) -> bytes:
    if not path.is_file():
        raise ValueError(f"Missing regular release component: {path.name}")
    if root is not None:
        # A runtime symlink is allowed only if it resolves within its directory.
        if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
            raise ValueError(f"Runtime component escapes its selected directory: {path.name}")
    size = path.stat().st_size
    if size == 0 or size > MAX_BINARY_SIZE:
        raise ValueError(f"Invalid executable/library size: {path.name}")
    return path.read_bytes()


def collect_runtime_libraries(runtime_dirs: list[Path], runtime_libs: list[str]) -> dict[str, bytes]:
    """Resolve each requested vendor DLL to exactly one supplied runtime directory."""
    if len({name.casefold() for name in runtime_libs}) != len(runtime_libs):
        raise ValueError("Duplicate vendor runtime library request")
    directories = []
    for directory in runtime_dirs:
        if not directory.is_dir():
            raise ValueError(f"Missing vendor runtime directory: {directory.name}")
        directories.append(directory)
    resolved: dict[str, bytes] = {}
    for name in runtime_libs:
        if not RUNTIME_LIBRARY_NAME.fullmatch(name):
            raise ValueError(f"Unapproved vendor runtime library name: {name}")
        found = [
            path
            for directory in directories
            for path in sorted(directory.iterdir(), key=lambda item: item.name.lower())
            if path.name.casefold() == name.casefold() and path.is_file()
        ]
        if not found:
            raise ValueError(f"Vendor runtime library not found in any runtime directory: {name}")
        if len(found) > 1:
            raise ValueError(f"Vendor runtime library found in multiple runtime directories: {name}")
        path = found[0]
        resolved[path.name] = read_component(path, path.parent)
    if len({name.casefold() for name in resolved}) != len(resolved):
        raise ValueError("Conflicting vendor runtime library filenames")
    return resolved


def inventory(host: Path, native_dir: Path, platform: str, revision: str, version: str,
              runtime_dirs: list[Path] | tuple[Path, ...] = (),
              runtime_libs: list[str] | tuple[str, ...] = (),
              variant: str = "cpu") -> dict[str, bytes]:
    if platform not in PLATFORMS:
        raise ValueError("Unsupported platform; add a verified platform profile first")
    if not VARIANT.fullmatch(variant):
        raise ValueError("Unsupported engine variant; use cpu, vulkan, sycl or cuda")
    if not COMMIT.fullmatch(revision):
        raise ValueError("A full, lowercase 40-hex commit revision is required")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.-]+)?", version):
        raise ValueError("Invalid release version")
    suffix = PLATFORMS[platform]
    if host.name != "twarok" + suffix:
        raise ValueError("Explicit host must be the selected platform's twarok executable")
    server = native_dir / ("llama-server" + suffix)
    items = {
        "bin/" + host.name: read_component(host),
        "bin/" + server.name: read_component(server, native_dir),
    }
    for path in sorted(native_dir.iterdir(), key=lambda p: p.name.lower()):
        if LIBRARY_NAME.fullmatch(path.name):
            items["bin/" + path.name] = read_component(path, native_dir)
    for name, data in sorted(collect_runtime_libraries(list(runtime_dirs), list(runtime_libs)).items()):
        items["bin/" + name] = data
    if len({name.casefold() for name in items}) != len(items):
        raise ValueError("Conflicting release filenames")
    runtime_names = sorted(
        name[4:] for name in items
        if name.startswith("bin/") and RUNTIME_LIBRARY_NAME.fullmatch(name[4:])
    )
    notes = (
        f"Twarok {version} ({platform}, {variant} engine)\n"
        "LOCAL inference server / transport release candidate.\n"
        f"Source revision: {revision}\n"
        "No models, keys, accounts or GPU drivers are included.\n"
        "twarok and llama-server are separate executables.\n"
        "Starting llama-server with a model explicitly loads that model.\n"
        "Do not expose inference endpoints outside your trusted environment.\n"
        f"Vendor runtime libraries included: {', '.join(runtime_names) or 'none'}\n"
        "File hashes are checked; runtime dependencies, model answers, and GPU parity\n"
        "require separate acceptance on the target operating system.\n"
    )
    items["README.txt"] = notes.encode("utf-8")
    manifest = {
        "schema": "twarok.release_bundle.v1",
        "version": version,
        "platform": platform,
        "variant": variant,
        "source_revision": revision,
        "scope": "native-binaries-and-libraries-plus-requested-vendor-runtime-only" if runtime_names else "cpu-binaries-and-native-libraries-only",
        "binary_build_provenance": "not_attested_by_packager",
        "runtime_libraries": [
            {"name": name, "sha256": digest(items["bin/" + name]), "bytes": len(items["bin/" + name])}
            for name in runtime_names
        ],
        "files": [
            {"path": name, "bytes": len(data), "sha256": digest(data)}
            for name, data in sorted(items.items())
        ],
    }
    items["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return items


def write_bundle(items: dict[str, bytes], output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    # Do not replace an existing release archive silently.
    if output.exists():
        raise FileExistsError(f"Release archive already exists: {output.name}")
    staged = output.with_name("." + output.name + ".staged")
    if staged.exists():
        raise FileExistsError("Staged archive exists; inspect before retrying")
    try:
        with zipfile.ZipFile(staged, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, data in sorted(items.items()):
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError("Unsafe release archive member")
                entry = zipfile.ZipInfo(name, date_time=EPOCH)
                entry.create_system = 3
                entry.external_attr = ((0o100755 if name.startswith("bin/") else 0o100644) << 16)
                entry.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        verify_bundle(staged)
        staged.replace(output)
    finally:
        if staged.exists():
            staged.unlink()
    return digest(output.read_bytes())


def verify_bundle(archive: Path) -> dict:
    with zipfile.ZipFile(archive, "r") as z:
        names = z.namelist()
        if len(names) != len(set(names)) or len(names) != len({n.casefold() for n in names}):
            raise ValueError("Duplicate or case-colliding release members")
        if "MANIFEST.json" not in names or "README.txt" not in names:
            raise ValueError("Missing release metadata")
        sizes = [item.file_size for item in z.infolist()]
        if any(size > MAX_BINARY_SIZE for size in sizes) or sum(sizes) > MAX_ARCHIVE_UNCOMPRESSED:
            raise ValueError("Release archive exceeds bounded unpacked size")
        for info in z.infolist():
            if (info.create_system == 3 and
                    stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError("Release archive contains a link or non-regular file")
        for name in names:
            if (not name or name.startswith("/") or "\\" in name
                    or ".." in Path(name).parts
                    or not (name in ("MANIFEST.json", "README.txt") or name.startswith("bin/"))):
                raise ValueError(f"Unsafe release archive path: {name}")
        manifest = json.loads(z.read("MANIFEST.json"))
        if manifest.get("schema") != "twarok.release_bundle.v1":
            raise ValueError("Unknown release manifest schema")
        platform = manifest.get("platform")
        if platform not in PLATFORMS or not COMMIT.fullmatch(str(manifest.get("source_revision", ""))):
            raise ValueError("Invalid release platform or revision")
        variant = manifest.get("variant", "cpu")
        if not isinstance(variant, str) or not VARIANT.fullmatch(variant):
            raise ValueError("Invalid release engine variant")
        suffix = PLATFORMS[platform]
        required = {"bin/twarok" + suffix, "bin/llama-server" + suffix, "README.txt"}
        runtime_entries = manifest.get("runtime_libraries", [])
        if not isinstance(runtime_entries, list) or not all(isinstance(e, dict) for e in runtime_entries):
            raise ValueError("Malformed runtime library inventory")
        runtime_records: dict[str, dict] = {}
        for entry in runtime_entries:
            name = entry.get("name")
            if not isinstance(name, str) or not RUNTIME_LIBRARY_NAME.fullmatch(name):
                raise ValueError(f"Unapproved vendor runtime library name: {name}")
            if (not isinstance(entry.get("bytes"), int) or entry["bytes"] <= 0
                    or not isinstance(entry.get("sha256"), str)):
                raise ValueError(f"Malformed runtime library record: {name}")
            if name.casefold() in {key.casefold() for key in runtime_records}:
                raise ValueError(f"Duplicate vendor runtime library record: {name}")
            runtime_records[name] = entry
        for name in names:
            if (name.startswith("bin/") and RUNTIME_LIBRARY_NAME.fullmatch(name[4:])
                    and name[4:] not in runtime_records):
                raise ValueError(f"Vendor runtime library is not recorded in the manifest: {name}")
        entries = manifest.get("files")
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise ValueError("Malformed release file inventory")
        expected = {e.get("path") for e in entries}
        if len(expected) != len(entries) or expected != set(names) - {"MANIFEST.json"}:
            raise ValueError("Release manifest inventory mismatch")
        if not required.issubset(expected):
            raise ValueError("Missing core release executables")
        for entry in entries:
            name = entry["path"]
            data = z.read(name)
            if not isinstance(entry.get("bytes"), int) or entry["bytes"] != len(data):
                raise ValueError(f"Length mismatch for {name}")
            if entry.get("sha256") != digest(data):
                raise ValueError(f"Digest mismatch for {name}")
            if name.startswith("bin/") and name not in required:
                if LIBRARY_NAME.fullmatch(name[4:]):
                    continue
                if name[4:] in runtime_records:
                    continue
                raise ValueError(f"Unapproved native release component: {name}")
        for name, entry in runtime_records.items():
            member = "bin/" + name
            if member not in names:
                raise ValueError(f"Manifest runtime library is missing from the release: {name}")
            data = z.read(member)
            if entry["bytes"] != len(data) or entry["sha256"] != digest(data):
                raise ValueError(f"Runtime library digest mismatch for {name}")
            if member not in expected:
                raise ValueError(f"Runtime library is not in the release file inventory: {name}")
        return manifest


def checked_revision(repo: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=10).strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Cannot package from a dirty tracked worktree")
    revision = git("rev-parse", "HEAD")
    if not COMMIT.fullmatch(revision):
        raise ValueError("Cannot resolve a stable source revision")
    return revision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Package already-built, explicit CPU binaries")
    build.add_argument("--host", type=Path, required=True)
    build.add_argument("--native-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    build.add_argument("--runtime-dir", type=Path, action="append", default=[], metavar="PATH",
                       help="Directory searched for explicitly requested vendor runtime DLLs (repeatable)")
    build.add_argument("--runtime-lib", action="append", default=[], metavar="NAME",
                       help="Vendor runtime DLL name to bundle under bin/ (repeatable)")
    build.add_argument("--variant", choices=["cpu", "vulkan", "sycl", "cuda"], default="cpu",
                       help="Compute backend the bundled llama-server was built for; "
                            "non-cpu variants are suffixed onto the archive name")
    check = sub.add_parser("verify", help="Verify an offline release zip without running it")
    check.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify":
            result = verify_bundle(args.archive)
            print(json.dumps({"status": "PASS", "platform": result["platform"],
                              "variant": result.get("variant", "cpu"), "files": len(result["files"])}))
            return 0
        repo = Path(__file__).resolve().parents[1]
        with (repo / "Cargo.toml").open("rb") as file:
            version = tomllib.load(file)["package"]["version"]
        revision = checked_revision(repo)
        items = inventory(args.host, args.native_dir, args.platform, revision, version,
                          runtime_dirs=args.runtime_dir, runtime_libs=args.runtime_lib,
                          variant=args.variant)
        tag = "" if args.variant == "cpu" else f"-{args.variant}"
        dest = args.output_dir / f"twarok-{version}-{args.platform}{tag}.zip"
        archive_hash = write_bundle(items, dest)
        print(json.dumps({"status": "PASS", "archive": str(dest), "sha256": archive_hash,
                          "files": len(items) - 1, "source_revision": revision}))
        return 0
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, KeyError) as exc:
        print(f"RELEASE_FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
