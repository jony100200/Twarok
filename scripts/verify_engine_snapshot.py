#!/usr/bin/env python3
"""Offline integrity and privacy acceptance for Twarok's native source snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from import_native_engine import audit_text

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "engine"
DESTINATION = BASE / "native"
MANIFEST = BASE / "source-manifest.json"


def git_blob_sha(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def verify() -> dict:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recorded = data.get("imported_file_count")
    if not isinstance(recorded, int) or not (1 <= recorded <= 8_000):
        raise ValueError("Native import file count is missing or outside its safety bound")
    files = sorted(path for path in DESTINATION.rglob("*") if path.is_file())
    if len(files) != recorded or any(path.is_symlink() for path in DESTINATION.rglob("*")):
        raise ValueError("Native source file inventory differs from manifest or has symlinks")

    if data.get("schema") == "twarok.native_source_snapshot.v1":
        expected = data.get("files")
        if not isinstance(expected, list) or len(expected) != recorded:
            raise ValueError("Invalid pinned source inventory")
        relative = {(path.relative_to(DESTINATION)).as_posix(): path for path in files}
        overrides = {item["path"] for item in data.get("changed_from_upstream", [])}
        if len(relative) != recorded or set(relative) != {entry["path"] for entry in expected}:
            raise ValueError("Imported source paths have changed unexpectedly")
        verified = 0
        for entry in expected:
            path = relative[entry["path"]]
            payload = path.read_bytes()
            audit_text(entry["path"], payload)
            if entry["path"] in overrides:
                continue
            if git_blob_sha(payload) != entry["source_blob_sha"]:
                raise ValueError(f"Native source blob changed unexpectedly: {entry['path']}")
            verified += 1
        return {
            "schema": "twarok.source_integrity_check.v1",
            "status": "PASS",
            "source_status": data["status"],
            "source_commit": data["source_commit"],
            "imported_file_count": recorded,
            "byte_identical_source_blobs": verified,
            "documented_privacy_overrides": len(overrides),
            "native_build": "NOT_RUN",
        }

    if data.get("schema") != "twarok.native_source_snapshot.v2":
        raise ValueError("Unsupported native source manifest format")
    digest = hashlib.sha256()
    total = 0
    for path in files:
        relative = path.relative_to(DESTINATION).as_posix()
        contents = path.read_bytes()
        audit_text(relative, contents)
        digest.update(relative.encode("utf-8") + b"\x00")
        digest.update(hashlib.sha256(contents).digest())
        total += len(contents)
    if digest.hexdigest() != data.get("content_manifest_sha256") or total != data.get("imported_bytes"):
        raise ValueError("Full native source snapshot digest differs from the manifest")
    return {
        "schema": "twarok.source_integrity_check.v1",
        "status": "PASS",
        "source_status": data["status"],
        "source_commit": data["source_commit"],
        "imported_file_count": recorded,
        "source_digest_verified": True,
        "native_build": "NOT_RUN",
    }


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Native source integrity check failed: {exc}", file=sys.stderr)
        sys.exit(1)
