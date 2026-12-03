#!/usr/bin/env python3
"""Verify a private, source-only Twarok bundle without cross-repository credentials.

The pinned KS source repository produces native-source.tar.gz and
source-bundle-manifest.json only after hosted audits. This tool independently
checks every original SHA, sanitised SHA, path, mode, byte count and privacy rule
against Twarok's own native source lock. Dry-run is the default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

from import_native_engine import (
    DESTINATION, LOCK, MAX_FILE_BYTES, MAX_SOURCE_BYTES,
    MAX_SOURCE_FILES, ROOT, assert_clean_checkout, audit_text, blob_sha,
    load_lock, replace_source,
)


def inspect_bundle(folder: Path, lock: dict) -> tuple[dict[str, tuple[bytes, int]], dict]:
    archive = folder / "native-source.tar.gz"
    manifest_path = folder / "source-bundle-manifest.json"
    if not archive.is_file() or not manifest_path.is_file():
        raise ValueError("Expected sanitised source archive and its manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "twarok.native_transfer_bundle.v1":
        raise ValueError("Unknown native source bundle format")
    if manifest.get("source_commit") != lock.get("source_commit"):
        raise ValueError("Native source bundle commit disagrees with independent source lock")
    if manifest.get("source_tree") != lock.get("source_tree_sha"):
        raise ValueError("Native source bundle Git tree disagrees with source lock")
    pinned = {entry[0]: entry for entry in lock["files"]}
    if len(pinned) != lock["source_files_count"] or len(pinned) > MAX_SOURCE_FILES:
        raise ValueError("Native source lock has invalid source count")
    documented = manifest.get("files")
    if not isinstance(documented, list) or len(documented) != len(pinned):
        raise ValueError("Native source bundle manifest is missing entries")
    expected = {}
    for entry in documented:
        if not isinstance(entry, list) or len(entry) != 5:
            raise ValueError("Malformed source bundle manifest entry")
        name, original_sha, sanitised_sha, length, mode = entry
        if not isinstance(name, str) or name not in pinned or name in expected:
            raise ValueError("Unexpected or duplicate source bundle path")
        original = pinned[name]
        if original_sha != original[1] or mode != original[3]:
            raise ValueError(f"Bundle source identity or mode diverges from pinned fork: {name}")
        approved_sha = lock.get("functional_overrides", {}).get(name, lock["audited_overrides"].get(name, original_sha))
        if sanitised_sha != approved_sha:
            raise ValueError(f"Bundle native content is neither original nor approved override: {name}")
        if not isinstance(length, int) or not 0 <= length <= MAX_FILE_BYTES:
            raise ValueError(f"Bundle file length invalid: {name}")
        expected[name] = (sanitised_sha, length, mode)
    if set(expected) != set(pinned):
        raise ValueError("Bundle manifest is not the complete pinned source inventory")
    if manifest.get("file_count") != len(pinned):
        raise ValueError("Bundle declared file count differs")
    if manifest.get("source_bytes") != lock["source_files_bytes"]:
        raise ValueError("Bundle original source bytes differ")
    if manifest.get("privacy_redactions") != lock["audited_overrides"]:
        raise ValueError("Unapproved or missing native privacy overrides")
    if manifest.get("functional_overrides", {}) != lock.get("functional_overrides", {}):
        raise ValueError("Unapproved or missing native functional overrides")

    selected: dict[str, tuple[bytes, int]] = {}
    running_size = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = member.name
            posix = PurePosixPath(name)
            if (not isinstance(name, str) or posix.is_absolute() or
                    ".." in posix.parts or name not in expected or
                    name in selected or not member.isfile() or
                    member.issym() or member.islnk()):
                raise ValueError("Unsafe, unpinned or duplicate native source entry")
            safe_sha, length, mode = expected[name]
            if member.size != length:
                raise ValueError(f"Bundle source file length mismatch: {name}")
            actual_mode = "100755" if member.mode & 0o100 else "100644"
            if actual_mode != mode:
                raise ValueError(f"Bundle source executable mode mismatch: {name}")
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"Bundle source bytes unavailable: {name}")
            content = source.read(MAX_FILE_BYTES + 1)
            if len(content) != length or blob_sha(content) != safe_sha:
                raise ValueError(f"Bundle source hash mismatch: {name}")
            audit_text(name, content)
            running_size += len(content)
            if running_size > MAX_SOURCE_BYTES:
                raise ValueError("Bundle exceeds native source size limit")
            selected[name] = (content, 0o755 if mode == "100755" else 0o644)
    if len(selected) != len(expected) or set(selected) != set(expected):
        raise ValueError("Bundle missing required native source")
    if manifest.get("bundle_file_bytes") != running_size:
        raise ValueError("Bundle total native content length changed")

    digest = hashlib.sha256()
    for name in sorted(selected):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(selected[name][0]).digest())
    if digest.hexdigest() != manifest.get("content_manifest_sha256"):
        raise ValueError("Native source bundle digest mismatch")
    return selected, {
        "schema": "twarok.native_source_snapshot.v2",
        "status": "native_source_imported_build_unverified",
        "source_repository": lock["source_repository"],
        "source_commit": lock["source_commit"],
        "source_tree_sha": lock["source_tree_sha"],
        "source_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "imported_file_count": len(selected),
        "original_source_blobs_verified": len(selected),
        "imported_bytes": running_size,
        "ignored_archive_entries": 0,
        "content_manifest_sha256": digest.hexdigest(),
        "source_path_prefix": "engine/native",
        "preserved_privacy_overrides": sorted(lock["audited_overrides"]),
        "preserved_functional_overrides": sorted(lock.get("functional_overrides", {})),
        "native_build": "NOT_RUN",
        "hardware_execution": "NOT_RUN",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify source-side native bundle independently")
    parser.add_argument("--bundle", type=Path, required=True, help="Directory containing private bundle files")
    parser.add_argument("--apply", action="store_true", help="Replace native source only in a clean checkout")
    args = parser.parse_args()
    lock = load_lock()
    if args.apply:
        assert_clean_checkout()
    selected, status = inspect_bundle(args.bundle.resolve(), lock)
    if args.apply:
        replace_source(selected, status)
        print(json.dumps(status, indent=2))
        print("Full pinned source imported. CPU compilation and behaviour remain separate gates.")
    else:
        status["status"] = "validated_dry_run"
        print(json.dumps(status, indent=2))
        print("Dry-run verified complete source bundle without modifying the checkout.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, tarfile.TarError) as exc:
        print(f"Native transfer bundle rejected: {exc}", file=sys.stderr)
        sys.exit(1)
