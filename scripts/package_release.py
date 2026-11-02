"""Deterministic, offline Twarok CPU release-bundle builder and verifier.

No compilation, model loading, services, downloads or credentials. Bundle only
explicitly supplied host/native executables and native inference libraries.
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
MAX_BINARY_SIZE = 256 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED = 768 * 1024 * 1024
LIBRARY_NAME = re.compile(
    r"^(?:lib)?(?:ggml|llama|mtmd)(?:[-_][a-z0-9_-]+)?(?:\.so(?:\.\d+)*|\.dll|\.dylib)$",
    re.IGNORECASE,
)
COMMIT = re.compile(r"^[0-9a-f]{40}$")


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


def inventory(host: Path, native_dir: Path, platform: str, revision: str, version: str) -> dict[str, bytes]:
    if platform not in PLATFORMS:
        raise ValueError("Unsupported platform; add a verified platform profile first")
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
    if len({name.casefold() for name in items}) != len(items):
        raise ValueError("Conflicting release filenames")
    notes = (
        f"Twarok {version} ({platform})\n"
        "LOCAL inference server / transport release candidate.\n"
        f"Source revision: {revision}\n"
        "No models, keys, accounts or GPU drivers are included.\n"
        "twarok and llama-server are separate executables.\n"
        "Starting llama-server with a model explicitly loads that model.\n"
        "Do not expose inference endpoints outside your trusted environment.\n"
        "File hashes are checked; runtime dependencies, model answers, and GPU parity\n"
        "require separate acceptance on the target operating system.\n"
    )
    items["README.txt"] = notes.encode("utf-8")
    manifest = {
        "schema": "twarok.release_bundle.v1",
        "version": version,
        "platform": platform,
        "source_revision": revision,
        "scope": "cpu-binaries-and-native-libraries-only",
        "binary_build_provenance": "not_attested_by_packager",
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
        suffix = PLATFORMS[platform]
        required = {"bin/twarok" + suffix, "bin/llama-server" + suffix, "README.txt"}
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
            if name.startswith("bin/") and name not in required and not LIBRARY_NAME.fullmatch(name[4:]):
                raise ValueError(f"Unapproved native release component: {name}")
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
    check = sub.add_parser("verify", help="Verify an offline release zip without running it")
    check.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify":
            result = verify_bundle(args.archive)
            print(json.dumps({"status": "PASS", "platform": result["platform"], "files": len(result["files"])}))
            return 0
        repo = Path(__file__).resolve().parents[1]
        with (repo / "Cargo.toml").open("rb") as file:
            version = tomllib.load(file)["package"]["version"]
        revision = checked_revision(repo)
        items = inventory(args.host, args.native_dir, args.platform, revision, version)
        dest = args.output_dir / f"twarok-{version}-{args.platform}.zip"
        archive_hash = write_bundle(items, dest)
        print(json.dumps({"status": "PASS", "archive": str(dest), "sha256": archive_hash,
                          "files": len(items) - 1, "source_revision": revision}))
        return 0
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, KeyError) as exc:
        print(f"RELEASE_FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
