#!/usr/bin/env python3
"""Offline, model-free native source integrity and parity acceptance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from import_native_engine import audit_text, blob_sha, load_lock

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "engine"
DESTINATION = BASE / "native"
MANIFEST = BASE / "source-manifest.json"
LOCK = BASE / "source-lock.json"


def pinned_source_bytes(name: str, payload: bytes, expected_sha: str) -> bytes:
    """Accept exact source or its Windows checkout CRLF projection only."""
    if blob_sha(payload) == expected_sha:
        return payload
    # Git for Windows may check out LF blobs as CRLF. Require the
    # normalised bytes to match the exact pinned Git object SHA.
    if b"\r\n" in payload:
        canonical = payload.replace(b"\r\n", b"\n")
        if blob_sha(canonical) == expected_sha:
            return canonical
    raise ValueError(f"Source bytes differ from locked fork: {name}")


def source_lock_hash_matches(payload: bytes, expected_sha: str) -> bool:
    """Account only for Git's exact LF/CRLF checkout projection of the JSON lock."""
    if not isinstance(expected_sha, str):
        return False
    canonical = payload.replace(b"\r\n", b"\n")
    return any(
        hashlib.sha256(version).hexdigest() == expected_sha
        for version in (canonical, canonical.replace(b"\n", b"\r\n"))
    )


def verify() -> dict:
    lock = load_lock()
    source = {entry[0]: entry for entry in lock["files"]}
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    count = data.get("imported_file_count")
    if not isinstance(count, int) or not 1 <= count <= len(source):
        raise ValueError("Native file count is missing or exceeds the pinned source lock")
    files = sorted(path for path in DESTINATION.rglob("*") if path.is_file())
    if len(files) != count or any(path.is_symlink() for path in DESTINATION.rglob("*")):
        raise ValueError("Native source file inventory differs from manifest or contains symlinks")
    relative = {path.relative_to(DESTINATION).as_posix(): path for path in files}
    if len(relative) != count or not set(relative).issubset(source):
        raise ValueError("Native source includes unpinned paths")
    if data.get("source_commit") != lock["source_commit"]:
        raise ValueError("Native source commit differs from the pinned source lock")

    if data.get("schema") == "twarok.native_source_snapshot.v1":
        recorded = data.get("files")
        if not isinstance(recorded, list) or len(recorded) != count:
            raise ValueError("Partial source manifest is malformed")
        if set(relative) != {entry["path"] for entry in recorded}:
            raise ValueError("Partial source inventory differs from tracked files")
        overrides = {entry["path"] for entry in data.get("changed_from_upstream", [])}
        if overrides != set(lock["audited_overrides"]):
            raise ValueError("Partial source privacy override list changed")
        verified = 0
        for entry in recorded:
            name = entry["path"]
            data_bytes = relative[name].read_bytes()
            audit_text(name, data_bytes)
            if source[name][1] != entry["source_blob_sha"]:
                raise ValueError(f"Partial source manifest disagrees with locked fork: {name}")
            expected_sha = lock["audited_overrides"].get(name, source[name][1])
            pinned_source_bytes(name, data_bytes, expected_sha)
            verified += name not in overrides
        return {
            "schema": "twarok.source_integrity_check.v2",
            "status": "PASS",
            "source_status": data["status"],
            "source_commit": data["source_commit"],
            "imported_file_count": count,
            "locked_native_source_file_count": len(source),
            "byte_identical_source_blobs": verified,
            "documented_privacy_overrides": len(overrides),
            "source_complete": False,
            "native_build": "NOT_RUN",
        }

    if data.get("schema") != "twarok.native_source_snapshot.v2":
        raise ValueError("Unsupported native source manifest schema")
    if count != len(source) or set(relative) != set(source):
        raise ValueError("Full native source inventory not equal to locked fork")
    if not source_lock_hash_matches(LOCK.read_bytes(), data.get("source_lock_sha256")):
        raise ValueError("Full native source lock hash changed after import")
    digest = hashlib.sha256()
    total = 0
    for name in sorted(relative):
        payload = relative[name].read_bytes()
        audit_text(name, payload)
        expected_sha = lock["audited_overrides"].get(name, source[name][1])
        payload = pinned_source_bytes(name, payload, expected_sha)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(payload).digest())
        total += len(payload)
    if digest.hexdigest() != data.get("content_manifest_sha256") or total != data.get("imported_bytes"):
        raise ValueError("Full native source content hash differs from import manifest")
    return {
        "schema": "twarok.source_integrity_check.v2",
        "status": "PASS",
        "source_status": data["status"],
        "source_commit": data["source_commit"],
        "imported_file_count": count,
        "source_digest_verified": True,
        "pinned_original_or_audited_override_verified": count,
        "source_complete": True,
        "native_build": "NOT_RUN",
    }


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Native source integrity check failed: {exc}", file=sys.stderr)
        sys.exit(1)
