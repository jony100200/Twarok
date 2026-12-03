#!/usr/bin/env python3
"""Regenerate engine/source-lock.json for a new pinned KS native source commit.

The lock is the only input `import_native_engine.py` trusts, so moving the pin
means rebuilding the file inventory from the Git tree of the new revision with
exactly the selection rules the importer enforces. Nothing under engine/native
is touched here; run `import_native_engine.py --source ... --revision ... --apply`
afterwards. The two audited privacy overrides are re-derived from the new blobs
and must hash to the pinned replacement blobs, otherwise the relock is refused.

Usage:
  python scripts/relock_native_engine.py --source PATH_TO_KS_CHECKOUT --revision SHA [--write]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_native_engine import (  # noqa: E402
    LOCK, MAX_FILE_BYTES, MAX_SOURCE_BYTES, MAX_SOURCE_FILES, REQUIRED,
    SKIP_SUFFIXES, blob_sha, load_lock, safe_source_path,
)

PRIVATE_EXAMPLE_PATHS = frozenset({"tools/ui/.env.example"})
# Byte-exact privacy replacements audited in the KS fork (ci/twarok_pack_native.py).
AUDITED_REPLACEMENTS = {
    "common/ks-planner.h": (
        64,
        "// (a measured Linux helper link, with observed 1000Mb/s wired throughput), so",
    ),
    "tests/test-ks-planner.cpp": (
        456,
        '        { "node-linux-worker", "192.0.2.74", 8080, 0.8, 102.0e6, 24ull * GB, 32ull * GB, true }',
    ),
}


def git(*args: str, cwd: Path) -> bytes:
    done = subprocess.run(["git", "-C", str(cwd), *args], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=False)
    if done.returncode:
        raise RuntimeError("git " + " ".join(args) + ": " + done.stderr.decode(errors="replace").strip())
    return done.stdout


def redacted_blob(original: bytes, line_number: int, replacement: str) -> bytes:
    lines = original.decode("utf-8").splitlines(keepends=True)
    index = line_number - 1
    if index >= len(lines) or not lines[index].endswith("\n"):
        raise RuntimeError("audited replacement line is absent in the new revision")
    lines[index] = replacement + "\n"
    return "".join(lines).encode("utf-8")


def build_lock(source: Path, revision: str, previous: dict) -> dict:
    if previous.get("functional_overrides"):
        raise RuntimeError("Reconcile pinned local functional changes before advancing the upstream pin")
    commit = git("rev-parse", "--verify", revision + "^{commit}", cwd=source).decode().strip()
    tree = git("rev-parse", "--verify", revision + "^{tree}", cwd=source).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("revision did not resolve to a commit")
    files: list[list] = []
    excluded = {"outside native build source": 0, "non-source binary or media": 0,
                "private configuration examples": 0}
    total_blobs = 0
    total_bytes = 0
    for row in git("ls-tree", "--full-tree", "-rlz", commit, cwd=source).split(b"\0"):
        if not row:
            continue
        meta, name_bytes = row.split(b"\t", 1)
        mode, kind, sha, raw_size = meta.decode("ascii").split()
        if kind != "blob":
            continue
        total_blobs += 1
        name = name_bytes.decode("utf-8")
        if name in PRIVATE_EXAMPLE_PATHS:
            excluded["private configuration examples"] += 1
            continue
        if safe_source_path(name) is None:
            excluded["outside native build source"] += 1
            continue
        if PurePosixPath(name).suffix.lower() in SKIP_SUFFIXES:
            excluded["non-source binary or media"] += 1
            continue
        size = int(raw_size)
        if size > MAX_FILE_BYTES:
            raise RuntimeError(f"source file exceeds the importer limit: {name}")
        if mode not in ("100644", "100755"):
            raise RuntimeError(f"unsupported file mode for {name}: {mode}")
        files.append([name, sha, size, mode])
        total_bytes += size
    files.sort()
    names = {entry[0] for entry in files}
    missing = REQUIRED - names
    if missing:
        raise RuntimeError("required build inputs missing: " + ", ".join(sorted(missing)))
    if len(files) > MAX_SOURCE_FILES or total_bytes > MAX_SOURCE_BYTES:
        raise RuntimeError("selection exceeds the importer's fixed bounds")

    overrides = {}
    for name, (line_number, replacement) in AUDITED_REPLACEMENTS.items():
        if name not in names:
            raise RuntimeError(f"audited override target is no longer in the selection: {name}")
        original = git("cat-file", "blob", f"{commit}:{name}", cwd=source)
        sha = blob_sha(redacted_blob(original, line_number, replacement))
        if sha != previous["audited_overrides"][name]:
            raise RuntimeError(
                f"redacted {name} no longer hashes to the audited override; re-audit required"
            )
        overrides[name] = sha

    return {
        "schema": previous["schema"],
        "source_repository": previous["source_repository"],
        "source_commit": commit,
        "source_tree_sha": tree,
        "source_total_blobs": total_blobs,
        "policy": previous["policy"],
        "source_files_count": len(files),
        "source_files_bytes": total_bytes,
        "excluded_blobs_by_reason": excluded,
        "audited_overrides": overrides,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate the pinned native source lock")
    parser.add_argument("--source", type=Path, required=True, help="KS fork Git checkout")
    parser.add_argument("--revision", required=True, help="new 40-character source commit")
    parser.add_argument("--write", action="store_true", help="replace engine/source-lock.json")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full 40-character commit id")
    previous = load_lock()
    lock = build_lock(args.source.resolve(), args.revision, previous)
    summary = {
        "previous_commit": previous["source_commit"],
        "new_commit": lock["source_commit"],
        "files": lock["source_files_count"],
        "bytes": lock["source_files_bytes"],
        "files_delta": lock["source_files_count"] - previous["source_files_count"],
        "lock_sha256": hashlib.sha256(
            (json.dumps(lock, indent=2) + "\n").encode("utf-8")
        ).hexdigest(),
        "written": bool(args.write),
    }
    if args.write:
        LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        load_lock()  # must still satisfy the importer's own validation
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"relock refused: {error}", file=sys.stderr)
        raise SystemExit(1)
