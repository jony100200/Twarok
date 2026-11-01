#!/usr/bin/env python3
"""Model-free parity report: audited source inventory versus Twarok's native tree."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from import_native_engine import DESTINATION, load_lock
from verify_engine_snapshot import verify


def report() -> dict:
    lock = load_lock()
    evidence = verify()
    files = {entry[0] for entry in lock["files"]}
    imported = {path.relative_to(DESTINATION).as_posix()
                for path in DESTINATION.rglob("*") if path.is_file()}
    missing = files - imported
    extra = imported - files
    overrides = set(lock["audited_overrides"]) & imported
    exact = len(imported) - len(overrides)
    complete = not missing and not extra and evidence["source_complete"]
    return {
        "schema": "twarok.native_parity_report.v1",
        "source_commit": lock["source_commit"],
        "source_scope": "portable native inference source and build inputs",
        "source_parity": "PASS" if complete else "INCOMPLETE",
        "native_build_parity": "NOT_RUN",
        "model_output_parity": "NOT_RUN",
        "intel_sycl_parity": "NOT_RUN",
        "cuda_parity": "NOT_RUN",
        "vulkan_parity": "NOT_RUN",
        "native_source_expected": len(files),
        "native_source_imported": len(imported),
        "native_source_byte_identical": exact,
        "audited_privacy_overrides": len(overrides),
        "native_source_missing": len(missing),
        "native_source_extra": len(extra),
        "source_digest_verification": evidence["status"],
        "engine_standalone_build_ready": complete,
    }


if __name__ == "__main__":
    try:
        result = report()
        print(json.dumps(result, indent=2))
        if "--require-complete" in sys.argv and result["source_parity"] != "PASS":
            sys.exit(1)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
        print(f"Native parity report blocked: {error}", file=sys.stderr)
        sys.exit(2)
