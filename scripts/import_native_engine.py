#!/usr/bin/env python3
"""Reproducible, audited KS-native-source migration. Requires Git and Python 3.

The complete source inventory is locked in engine/source-lock.json. A dry run
never changes the checkout. --apply requires a clean checkout and a complete
privacy, provenance, size, file-mode and source-integrity pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
DESTINATION = ENGINE / "native"
MANIFEST = ENGINE / "source-manifest.json"
LOCK = ENGINE / "source-lock.json"

SOURCE_DIRS = frozenset({
    "app", "cmake", "common", "conversion", "examples", "ggml",
    "gguf-py", "grammars", "include", "pocs", "src", "tests",
    "tools", "vendor",
})
SOURCE_ROOT_FILES = frozenset({
    "CMakeLists.txt", "CMakePresets.json", "Makefile", "LICENSE",
    "AUTHORS", "build-xcframework.sh",
})
SOURCE_BUILD_SCRIPTS = frozenset({
    "scripts/connect-download.cmake", "scripts/ui-assets.cmake",
})
SKIP_SUFFIXES = frozenset({
    ".bin", ".dll", ".exe", ".gguf", ".jpg", ".jpeg", ".mp4",
    ".pdf", ".png", ".pt", ".safetensors", ".webp", ".wav", ".zip",
    ".jar", ".mp3", ".ico",
    ".a", ".so", ".dylib", ".o", ".obj", ".pdb",
})
MAX_SOURCE_FILES = 8_000
MAX_SOURCE_BYTES = 160 * 1024 * 1024
MAX_FILE_BYTES = 8 * 1024 * 1024
REQUIRED = frozenset({
    "CMakeLists.txt", "cmake/common.cmake", "common/CMakeLists.txt",
    "ggml/CMakeLists.txt", "ggml/include/ggml.h", "include/llama.h",
    "src/CMakeLists.txt", "tools/server/CMakeLists.txt",
})
PRIVACY_CHECKS = (
    re.compile(r"(?i)\b[A-Z]:[\\/](?:Users|KSAppDev|GitHUB|LMStudio|Desktop)\b"),
    re.compile(r"(?<!\d)192\.168\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"(?<!\d)10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"/home/[^\s/]+/"),
    re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*[\"'][^\"']{12,}[\"']"),
)


# Exact upstream fixture values reviewed against the pinned original Git tree.
# These exceptions apply to inherited examples, never to arbitrary source paths.
SAFE_SOURCE_FIXTURES = {
    "tests/test-chat.cpp": ("/home/user/development/exllamav3",),
    "tools/rpc/README.md": ("192.168.88.10:50052", "192.168.88.11:50052"),
    "tools/server/README.md": ("sk-no-key-required", "/home/user/models"),
    "tools/server/tests/unit/test_basic.py": ("test-multiple-addresses",),
    "tools/server/tests/unit/test_router.py": ("sk-router-secret",),
    "tools/server/tests/unit/test_service.py": ("test-router-key",),
    "tools/server/tests/unit/test_security.py": ("sk-this-is-the-secret-key",),
    "tools/ui/src/lib/utils/url.ts": ("'192.168.1.1'               -> null",),
    "tools/ui/tests/client/exec-shell-command-streaming.svelte.test.ts": ("/home/user/project",),
    "tools/ui/tests/client/ui-settings-sync.svelte.test.ts": ("'sk-user-key'", "'admin-placeholder'"),
    "tools/ui/tests/unit/hf-helpers.test.ts": ("/home/u/.cache/llama.cpp",),
    "tools/ui/tests/unit/mention-badge.test.ts": ("/home/user/src/main.rs",),
    "tools/ui/tests/unit/uri-template.test.ts": ("file:///home/user/doc.txt",),
    "tools/ui/tests/unit/working-directory.test.ts": ("/home/al/",),
    "vendor/cpp-httplib/httplib.cpp": ('"10.0.0.0/"',),
    "vendor/cpp-httplib/httplib.h": ('"10.0.0.0/8"',),
    "vendor/miniaudio/miniaudio.h": ("10.3.1.1. Linear Resampling",),
}


def git(*args: str, cwd: Path | None = None) -> str:
    command = ["git"]
    if cwd is not None:
        command.extend(["-C", str(cwd)])
    process = subprocess.run(
        [*command, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError("Git operation failed; inspect access and pinned source revision")
    return process.stdout.decode("utf-8", "replace").strip()


def blob_sha(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()


def safe_source_path(name: str) -> str | None:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise RuntimeError("Native archive contains an unsafe path")
    if name in SOURCE_BUILD_SCRIPTS:
        return name
    if len(relative.parts) == 1:
        return name if name in SOURCE_ROOT_FILES else None
    return name if relative.parts[0] in SOURCE_DIRS else None


def load_lock() -> dict:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock.get("schema") != "twarok.native_source_lock.v1":
        raise RuntimeError("Missing or unsupported pinned native source lock")
    source_commit = lock.get("source_commit")
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise RuntimeError("Native source lock has an invalid commit")
    if not isinstance(lock.get("source_tree_sha"), str) or not re.fullmatch(
        r"[0-9a-f]{40}", lock["source_tree_sha"]
    ):
        raise RuntimeError("Native source lock has an invalid tree object")
    entries = lock.get("files")
    if not isinstance(entries, list) or len(entries) != lock.get("source_files_count"):
        raise RuntimeError("Native source lock has invalid file count")
    if not (len(REQUIRED) <= len(entries) <= MAX_SOURCE_FILES):
        raise RuntimeError("Native source lock exceeds a safety bound")
    seen = set()
    size = 0
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 4:
            raise RuntimeError("Native source lock contains a malformed file entry")
        name, sha, length, mode = entry
        if not isinstance(name, str) or safe_source_path(name) != name:
            raise RuntimeError("Native source lock contains a forbidden file path")
        if name in seen or (name == "tools/ui/.env.example"):
            raise RuntimeError("Native source lock duplicates a file or includes local configuration")
        seen.add(name)
        if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise RuntimeError("Native source lock contains an invalid Git blob ID")
        if not isinstance(length, int) or not (0 <= length <= MAX_FILE_BYTES):
            raise RuntimeError("Native source lock contains an unsafe file length")
        if mode not in ("100644", "100755"):
            raise RuntimeError("Native source lock contains unsupported Git file mode")
        size += length
    if not REQUIRED.issubset(seen) or size > MAX_SOURCE_BYTES:
        raise RuntimeError("Native source lock is incomplete or too large")
    if size != lock.get("source_files_bytes"):
        raise RuntimeError("Native source lock size does not match its file inventory")
    overrides = lock.get("audited_overrides")
    if not isinstance(overrides, dict) or set(overrides) != {
        "common/ks-planner.h", "tests/test-ks-planner.cpp",
    }:
        raise RuntimeError("Native source lock has unexpected privacy overrides")
    for name, sha in overrides.items():
        if name not in seen or not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise RuntimeError("Native privacy override is not pinned")
    functional = lock.get("functional_overrides", {})
    if not isinstance(functional, dict) or not set(functional).issubset({"ggml/src/ggml-sycl/ggml-sycl.cpp"}):
        raise RuntimeError("Unexpected functional native overrides")
    originals = {entry[0]: entry[1] for entry in entries}
    for name, sha in functional.items():
        if (name not in seen or name in overrides or not isinstance(sha, str)
                or re.fullmatch(r"[0-9a-f]{40}", sha) is None or sha == originals[name]):
            raise RuntimeError("Native functional override is not pinned")
    return lock


def inspect_source(path: Path, revision: str, archive: Path, tree_sha: str | None = None) -> None:
    actual = git("rev-parse", "--verify", revision + "^{commit}", cwd=path)
    if actual != revision:
        raise RuntimeError("Native source revision differs from pinned source commit")
    if tree_sha is not None:
        actual_tree = git("rev-parse", "--verify", revision + "^{tree}", cwd=path)
        if actual_tree != tree_sha:
            raise RuntimeError("Native source tree hash differs from pinned source tree")
    paths = sorted(SOURCE_DIRS | SOURCE_ROOT_FILES | SOURCE_BUILD_SCRIPTS)
    # Preserve pinned Git bytes regardless of Windows core.autocrlf settings.
    git("-c", "core.autocrlf=false", "archive", "--format=tar", "--output=" + str(archive),
        revision, *paths, cwd=path)


def audit_text(name: str, value: bytes) -> None:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Source encoding review required: {name}") from exc
    for number, line in enumerate(text.splitlines(), 1):
        if name == "tools/server/tests/unit/test_proxy.py" and line.strip() in (
            '"http://10.0.0.1/",', '"http://192.168.1.1/",',
        ):
            continue
        if name == "tools/server/server-common.cpp":
            line = line.rstrip().removesuffix("// 192.168.0.0/16")
        if any(pattern.search(line) for pattern in PRIVACY_CHECKS):
            if any(example in line for example in SAFE_SOURCE_FIXTURES.get(name, ())):
                continue
            raise RuntimeError(f"Source privacy review required: {name}:{number}")


def prepare_files(archive: Path, lock: dict | None = None) -> tuple[dict[str, tuple[bytes, int]], int]:
    expected = {entry[0]: entry for entry in lock["files"]} if lock else None
    overrides = {**lock["audited_overrides"], **lock.get("functional_overrides", {})} if lock else {}
    chosen: dict[str, tuple[bytes, int]] = {}
    ignored = 0
    total = 0
    with tarfile.open(archive, "r:") as source:
        for item in source:
            name = safe_source_path(item.name)
            if name is None or item.isdir():
                ignored += 1
                continue
            if item.issym() or item.islnk() or not item.isfile():
                raise RuntimeError(f"Native source contains an unsupported link: {name}")
            if expected is not None and name not in expected:
                ignored += 1
                continue
            if expected is None and PurePosixPath(name).suffix.lower() in SKIP_SUFFIXES:
                ignored += 1
                continue
            if item.size > MAX_FILE_BYTES:
                raise RuntimeError(f"Oversized native source file: {name}")
            handle = source.extractfile(item)
            if handle is None:
                raise RuntimeError(f"Could not read native source file: {name}")
            content = handle.read(MAX_FILE_BYTES + 1)
            if len(content) != item.size or b"\0" in content:
                raise RuntimeError(f"Malformed or binary input in source snapshot: {name}")
            if expected is not None:
                _, original_sha, original_size, original_mode = expected[name]
                if item.size != original_size or blob_sha(content) != original_sha:
                    raise RuntimeError(f"Pinned source bytes differ from KS fork: {name}")
                actual_mode = "100755" if item.mode & 0o100 else "100644"
                if actual_mode != original_mode:
                    raise RuntimeError(f"Pinned source file mode differs: {name}")
            if name in overrides:
                override = DESTINATION / name
                if not override.is_file():
                    raise RuntimeError(f"Audited native override is missing: {name}")
                # Use the exact audited Git blob, not checkout-converted CRLF bytes.
                result = subprocess.run(
                    ["git", "-C", str(ROOT), "cat-file", "blob", overrides[name]],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"Audited native Git blob is unavailable: {name}")
                content = result.stdout
                if blob_sha(content) != overrides[name]:
                    raise RuntimeError(f"Audited native override has changed: {name}")
            audit_text(name, content)
            if name in chosen:
                raise RuntimeError(f"Duplicate native archive path: {name}")
            total += len(content)
            if len(chosen) >= MAX_SOURCE_FILES or total > MAX_SOURCE_BYTES:
                raise RuntimeError("Native source import exceeded fixed resource limits")
            chosen[name] = (content, 0o755 if item.mode & 0o100 else 0o644)
    missing = REQUIRED - set(chosen)
    if missing:
        raise RuntimeError("Native build inputs are missing: " + ", ".join(sorted(missing)))
    if expected is not None and set(chosen) != set(expected):
        absent = sorted(set(expected) - set(chosen))
        raise RuntimeError(f"Native source snapshot incomplete: {len(absent)} missing file(s)")
    return chosen, ignored


def assert_clean_checkout() -> None:
    checkout = Path(git("rev-parse", "--show-toplevel", cwd=ROOT)).resolve()
    if checkout != ROOT.resolve():
        raise RuntimeError("Run the source migration in a clean Twarok checkout")
    if git("status", "--porcelain", "--untracked-files=all", cwd=ROOT):
        raise RuntimeError("Twarok checkout is dirty; source replacement refused")


def replace_source(files: dict[str, tuple[bytes, int]], manifest: dict) -> None:
    if not DESTINATION.is_dir() or not MANIFEST.is_file():
        raise RuntimeError("Expected existing native import and manifest are missing")
    previous_manifest = MANIFEST.read_bytes()
    with tempfile.TemporaryDirectory(prefix=".native-import-", dir=ENGINE) as work:
        scratch = Path(work)
        stage = scratch / "new"
        old = scratch / "previous"
        stage.mkdir()
        for name, (content, mode) in files.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            path.chmod(mode)
        manifest_path = scratch / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        DESTINATION.rename(old)
        try:
            stage.rename(DESTINATION)
            manifest_path.replace(MANIFEST)
        except Exception:
            if DESTINATION.exists():
                shutil.rmtree(DESTINATION)
            old.rename(DESTINATION)
            MANIFEST.write_bytes(previous_manifest)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and migrate pinned KS native source")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--source", type=Path, help="Existing authenticated Git checkout")
    choice.add_argument("--remote", help="Git URL; authentication via Git credentials only")
    parser.add_argument("--revision", required=True, help="Exact 40-character Git source commit")
    parser.add_argument("--apply", action="store_true", help="Apply only after complete audit")
    args = parser.parse_args()
    lock = load_lock()
    if args.revision != lock["source_commit"]:
        parser.error("Source revision must match engine/source-lock.json")
    if args.remote:
        parsed = urlsplit(args.remote)
        if parsed.username is not None or parsed.password is not None:
            parser.error("Do not embed credentials in the source repository URL")
    if args.apply:
        assert_clean_checkout()

    with tempfile.TemporaryDirectory(prefix="twarok-source-audit-") as work:
        temporary = Path(work)
        if args.remote:
            repository = temporary / "repository"
            git("clone", "--quiet", "--no-checkout", "--filter=blob:none",
                args.remote, str(repository))
        else:
            repository = args.source.resolve()
            if not repository.is_dir():
                parser.error("--source must be an existing Git checkout")
        archive = temporary / "source.tar"
        inspect_source(repository, args.revision, archive, lock["source_tree_sha"])
        selected, ignored = prepare_files(archive, lock)

    names = sorted(selected)
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(selected[name][0]).digest())
    manifest = {
        "schema": "twarok.native_source_snapshot.v2",
        "status": "native_source_imported_build_unverified" if args.apply else "validated_dry_run",
        "source_repository": lock["source_repository"],
        "source_commit": lock["source_commit"],
        "source_tree_sha": lock["source_tree_sha"],
        "source_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "imported_file_count": len(names),
        "original_source_blobs_verified": len(names),
        "imported_bytes": sum(len(selected[name][0]) for name in names),
        "ignored_archive_entries": ignored,
        "content_manifest_sha256": digest.hexdigest(),
        "source_path_prefix": "engine/native",
        "preserved_privacy_overrides": sorted(lock["audited_overrides"]),
        "preserved_functional_overrides": sorted(lock.get("functional_overrides", {})),
        "native_build": "NOT_RUN",
        "hardware_execution": "NOT_RUN",
    }
    if not args.apply:
        print(json.dumps(manifest, indent=2))
        print("Dry-run only: source, privacy and 1:1 native inventory gates passed")
        return 0
    replace_source(selected, manifest)
    print(json.dumps(manifest, indent=2))
    print("Native source imported; independent build and behaviour parity remain unverified")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, tarfile.TarError, ValueError, KeyError) as error:
        print(f"Native source import blocked: {error}", file=sys.stderr)
        sys.exit(1)
