#!/usr/bin/env python3
"""Audited, source-only import of the pinned native Twarok inference backend.

Requires Git and Python 3; does not execute or build model backends.
An authenticated Git checkout or Git URL is supplied by the operator.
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

SOURCE_DIRS = frozenset({
    "cmake", "common", "conversion", "examples", "ggml", "gguf-py",
    "grammars", "include", "src", "tests", "tools", "vendor",
})
SOURCE_ROOT_FILES = frozenset({
    "CMakeLists.txt", "CMakePresets.json", "Makefile", "LICENSE",
    "AUTHORS", "build-xcframework.sh",
})
SKIP_SUFFIXES = frozenset({
    ".bin", ".dll", ".exe", ".gguf", ".jpg", ".jpeg", ".mp4",
    ".pdf", ".png", ".pt", ".safetensors", ".webp", ".wav", ".zip",
    ".a", ".so", ".dylib", ".o", ".obj", ".pdb",
})
MAX_SOURCE_FILES = 8_000
MAX_SOURCE_BYTES = 160 * 1024 * 1024
MAX_FILE_BYTES = 8 * 1024 * 1024

# Two imported KS files were previously sanitised; retain their exact audited bytes.
PRESERVED_OVERRIDES = frozenset({
    "common/ks-planner.h",
    "tests/test-ks-planner.cpp",
})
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


def git(*args: str, cwd: Path | None = None) -> str:
    process = subprocess.run(
        ["git", *(["-C", str(cwd)] if cwd is not None else []), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if process.returncode != 0:
        raise RuntimeError("Git operation failed; inspect repository access and source revision")
    return process.stdout.decode("utf-8", "replace").strip()


def inspect_source(path: Path, revision: str, archive: Path) -> None:
    actual = git("rev-parse", "--verify", revision + "^{commit}", cwd=path)
    if actual != revision:
        raise RuntimeError("Native source revision did not resolve to the pinned commit")
    paths = sorted(SOURCE_DIRS | SOURCE_ROOT_FILES)
    git("archive", "--format=tar", "--output=" + str(archive),
        revision, *paths, cwd=path)


def safe_source_path(name: str) -> str | None:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise RuntimeError("Native archive contains an unsafe path")
    if len(relative.parts) == 1:
        return name if name in SOURCE_ROOT_FILES else None
    return name if relative.parts[0] in SOURCE_DIRS else None


def audit_text(name: str, value: bytes) -> None:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Native source is not UTF-8: {name}") from exc
    for line_number, line in enumerate(text.splitlines(), 1):
        if any(check.search(line) for check in PRIVACY_CHECKS):
            # Only the file/line is reported; never echo sensitive content.
            raise RuntimeError(f"Source privacy review required: {name}:{line_number}")


def prepare_files(archive: Path) -> tuple[dict[str, tuple[bytes, int]], int]:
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
            if PurePosixPath(name).suffix.lower() in SKIP_SUFFIXES:
                ignored += 1
                continue
            if item.size > MAX_FILE_BYTES:
                raise RuntimeError(f"Oversized native source file: {name}")
            handle = source.extractfile(item)
            if handle is None:
                raise RuntimeError(f"Could not read native source file: {name}")
            content = handle.read(MAX_FILE_BYTES + 1)
            if b"\x00" in content:
                ignored += 1
                continue
            if name in PRESERVED_OVERRIDES:
                override = DESTINATION / name
                if not override.is_file():
                    raise RuntimeError(f"Audited native override is missing: {name}")
                content = override.read_bytes()
            audit_text(name, content)
            total += len(content)
            if len(chosen) >= MAX_SOURCE_FILES or total > MAX_SOURCE_BYTES:
                raise RuntimeError("Native source import exceeded fixed resource limits")
            chosen[name] = (content, 0o755 if item.mode & 0o100 else 0o644)
    missing = REQUIRED - set(chosen)
    if missing:
        raise RuntimeError("Native source build inputs are missing: " + ", ".join(sorted(missing)))
    return chosen, ignored


def assert_clean_checkout() -> None:
    if Path(git("rev-parse", "--show-toplevel", cwd=ROOT)).resolve() != ROOT.resolve():
        raise RuntimeError("Run this script in an unmodified Twarok checkout")
    if git("status", "--porcelain", "--untracked-files=all", cwd=ROOT):
        raise RuntimeError("Twarok checkout is not clean; refusing to replace native source")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and import portable native source")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--source", type=Path, help="Existing authenticated Git checkout")
    choice.add_argument("--remote", help="Authenticated Git URL (no inline credentials)")
    parser.add_argument("--revision", required=True, help="Exact 40-character source commit")
    parser.add_argument("--apply", action="store_true", help="Replace engine/native after validation")
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.revision) is None:
        parser.error("--revision requires a full lowercase Git commit ID")
    if args.remote:
        parsed = urlsplit(args.remote)
        if parsed.username is not None or parsed.password is not None:
            parser.error("Supply authentication through Git credentials, never in the URL")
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
        inspect_source(repository, args.revision, archive)
        files, skipped = prepare_files(archive)

    names = sorted(files)
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(hashlib.sha256(files[name][0]).digest())
    summary = {
        "schema": "twarok.native_source_snapshot.v2",
        "status": "native_source_imported_build_unverified" if args.apply else "validated_dry_run",
        "source_commit": args.revision,
        "imported_file_count": len(names),
        "imported_bytes": sum(len(files[name][0]) for name in names),
        "ignored_archive_entries": skipped,
        "content_manifest_sha256": digest.hexdigest(),
        "source_path_prefix": "engine/native",
        "preserved_privacy_overrides": sorted(PRESERVED_OVERRIDES),
        "hardware_execution": "NOT_RUN",
    }
    if not args.apply:
        print(json.dumps(summary, indent=2))
        print("Dry-run only; pass --apply on a clean checkout after reviewing results")
        return 0

    ENGINE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-import-", dir=ENGINE) as work:
        scratch = Path(work)
        stage = scratch / "new"
        old = scratch / "previous"
        stage.mkdir()
        for name in names:
            data, mode = files[name]
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(mode)
        DESTINATION.rename(old)
        try:
            stage.rename(DESTINATION)
            MANIFEST.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except Exception:
            if DESTINATION.exists():
                shutil.rmtree(DESTINATION)
            old.rename(DESTINATION)
            raise
    print(json.dumps(summary, indent=2))
    print("Native source replaced; run native CPU compilation and source audits before a release")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, tarfile.TarError) as error:
        print(f"Native source import blocked: {error}", file=sys.stderr)
        sys.exit(1)
