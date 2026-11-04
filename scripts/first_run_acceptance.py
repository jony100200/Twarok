"""Model-free first-run check of an extracted Twarok release bundle.

This is a *bootstrap* check, not the G3 first-token acceptance test.
It verifies the archive, extracts to a disposable folder, and runs only:
  twarok --help
  llama-server --version
It never loads GGUF weights, starts a serving listener or downloads anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable

from package_release import verify_bundle

_OUTPUT_LIMIT = 1000


def scrubbed_env(bin_dir: Path, target: str) -> dict[str, str]:
    """Remove local AI SDK search paths that could hide missing bundle DLLs."""
    env = dict(os.environ)
    for key in list(env):
        upper = key.upper()
        if (upper.startswith(("ONEAPI_", "SYCL_", "CUDA_", "UR_", "LD_", "DYLD_", "PYTHON"))
                or upper in {"VIRTUAL_ENV", "CONDA_PREFIX", "MKLROOT", "I_MPI_ROOT"}):
            env.pop(key, None)
    if target.startswith("windows"):
        win_root = env.get("SystemRoot") or env.get("WINDIR")
        if not win_root:
            raise ValueError("Cannot identify Windows system directory for isolated PATH")
        env["PATH"] = ";".join([str(bin_dir), str(Path(win_root) / "System32"), win_root])
    else:
        env["PATH"] = "/usr/bin:/bin"
        env["LD_LIBRARY_PATH"] = str(bin_dir)
    return env


def host_target() -> str:
    if os.name == "nt" and platform.machine().lower() in {"amd64", "x86_64"}:
        return "windows-x86_64"
    if sys.platform.startswith("linux") and platform.machine().lower() in {"amd64", "x86_64"}:
        return "linux-x86_64"
    raise RuntimeError("This check supports Windows and Linux x86_64 only")


def bootstrap(
    bundle: Path,
    timeout_seconds: float = 20.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict:
    """Return an evidence receipt; fail safely on any missing dependency or timeout.

    The injected runner exists only for model-free deterministic unit tests.
    """
    started = time.monotonic()
    result = {
        "schema": "twarok.bootstrap_acceptance.v1",
        "archive": bundle.name,
        "archive_sha256": None,
        "platform": None,
        "variant": None,
        "revision": None,
        "model_free": True,
        "first_token_verified": False,
        "steps": [],
        "verdict": "FAIL",
    }
    try:
        if not 0 < timeout_seconds <= 120:
            raise ValueError("Timeout must be greater than zero and at most 120 seconds")
        manifest = verify_bundle(bundle)
        target = host_target()
        if manifest["platform"] != target:
            raise ValueError(f"Bundle is for {manifest['platform']}; host is {target}")
        result["platform"] = target
        result["variant"] = manifest.get("variant", "cpu")
        result["revision"] = manifest["source_revision"]
        checksum = hashlib.sha256()
        with bundle.open("rb") as input_file:
            for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
                checksum.update(chunk)
        result["archive_sha256"] = checksum.hexdigest()

        with tempfile.TemporaryDirectory(prefix="twarok-bootstrap-") as directory:
            stage = Path(directory)
            # The packager's verifier rejects symlinks, traversal, duplicate names,
            # missing files and unmatched hashes before this extraction.
            with zipfile.ZipFile(bundle) as archive:
                archive.extractall(stage)
            bin_dir = stage / "bin"
            suffix = ".exe" if target.startswith("windows") else ""
            commands = [
                ("host_help", bin_dir / ("twarok" + suffix), "--help"),
                ("engine_version", bin_dir / ("llama-server" + suffix), "--version"),
            ]
            env = scrubbed_env(bin_dir, target)
            for label, exe, argument in commands:
                if not exe.is_file():
                    raise ValueError(f"Expected executable is missing: {exe.name}")
                t0 = time.monotonic()
                try:
                    process = runner(
                        [str(exe), argument],
                        cwd=str(stage),
                        env=env,
                        timeout=timeout_seconds,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        errors="replace",
                        check=False,
                    )
                    step = {
                        "step": label,
                        "exit_code": process.returncode,
                        "seconds": round(time.monotonic() - t0, 3),
                        "stdout": (process.stdout or "")[:_OUTPUT_LIMIT],
                        "stderr": (process.stderr or "")[:_OUTPUT_LIMIT],
                        "status": "PASS" if process.returncode == 0 else "FAIL",
                    }
                    result["steps"].append(step)
                    if process.returncode != 0:
                        raise RuntimeError(f"{label} returned exit code {process.returncode}; check bundled DLLs and runtime dependencies")
                    if not ((process.stdout or "").strip() or (process.stderr or "").strip()):
                        step["status"] = "FAIL"
                        raise RuntimeError(f"{label} exited successfully but printed no version/help text")
                except subprocess.TimeoutExpired as exc:
                    result["steps"].append({"step": label, "status": "FAIL", "seconds": round(time.monotonic() - t0, 3)})
                    raise RuntimeError(f"{label} exceeded {timeout_seconds:g}s") from exc
                except OSError as exc:
                    result["steps"].append({"step": label, "status": "FAIL", "seconds": round(time.monotonic() - t0, 3)})
                    raise RuntimeError(f"{label} could not start (missing runtime dependency or incompatible binary): {exc}") from exc
        result["verdict"] = "PASS"
        result["note"] = "Archive integrity and model-free bootstrap only. Not a fresh-machine or first-token acceptance."
    except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        result["error"] = str(exc)
        result["note"] = "Bootstrap failed. No model was loaded. Inspect the archive and engine dependencies."
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Twarok release archive to validate and unpack temporarily")
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    args = parser.parse_args()
    receipt = bootstrap(args.bundle, timeout_seconds=args.timeout_seconds)
    print(json.dumps(receipt, sort_keys=True, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
