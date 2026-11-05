"""First-run check of an extracted Twarok release bundle.

By default this is a *bootstrap* check: it verifies the archive, extracts to a
disposable folder, and runs only
  twarok --help
  llama-server --version
without loading GGUF weights, starting a serving listener or downloading anything.

With `--model PATH --execute-model` it continues into the G3 first-token gate:
the bundle's own `twarok smoke --execute` starts the bundle's own engine on the
given model in the same scrubbed environment, generates once directly and once
through the gateway, requires the two outputs to match, and (for a GPU backend)
requires GPU evidence. The receipt then carries `first_token_verified: true`.
Nothing about the model but its size reaches the receipt.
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
_BACKENDS = ("cpu", "vulkan", "sycl", "cuda")


def first_token_command(
    bin_dir: Path,
    suffix: str,
    model: Path,
    backend: str,
    device: str | None,
    gpu_layers: int | None,
    max_model_mib: int,
    model_id: str,
) -> list[str]:
    """The bundle's own smoke invocation for the first-token gate.

    One run, the arithmetic workload (direct and gateway outputs must match), a
    small context, and the strict GPU-evidence gate whenever a GPU backend is
    asked for, so a bundle that silently fell back to the CPU fails here.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}")
    layers = gpu_layers if gpu_layers is not None else (0 if backend == "cpu" else 99)
    command = [
        str(bin_dir / ("twarok" + suffix)), "smoke",
        "--server", str(bin_dir / ("llama-server" + suffix)),
        "--model", str(model),
        "--model-id", model_id,
        "--backend", backend,
        "--gpu-layers", str(layers),
        "--context-size", "2048",
        "--max-model-mib", str(max_model_mib),
        "--runs", "1",
        "--execute",
    ]
    if device:
        command += ["--device", device]
    if backend != "cpu":
        command.append("--require-gpu-evidence")
    return command


def first_token_summary(receipt: dict) -> dict:
    """The part of a smoke receipt the release evidence keeps."""
    offload = receipt.get("native_gpu_offload") or {}
    process_memory = receipt.get("gpu_process_memory") or {}
    return {
        "schema": receipt.get("schema"),
        "backend_kind": receipt.get("backend_kind"),
        "model_bytes": receipt.get("model_bytes"),
        "startup_ms": receipt.get("startup_ms"),
        "all_output_pairs_match": receipt.get("all_output_pairs_match"),
        "positive_gpu_offload_reported": offload.get("positive_gpu_offload_reported"),
        "positive_gpu_allocation_measured": process_memory.get("positive_gpu_allocation_measured"),
        "native_process_stopped": receipt.get("native_process_stopped"),
    }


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
    model: Path | None = None,
    model_timeout_seconds: float = 300.0,
    backend: str = "cpu",
    device: str | None = None,
    gpu_layers: int | None = None,
    max_model_mib: int = 4096,
    model_id: str = "first-token-gate",
) -> dict:
    """Return an evidence receipt; fail safely on any missing dependency or timeout.

    With `model` set, the bootstrap steps are followed by the first-token gate
    (see the module docstring). The injected runner exists only for
    deterministic unit tests.
    """
    started = time.monotonic()
    result = {
        "schema": "twarok.bootstrap_acceptance.v1",
        "archive": bundle.name,
        "archive_sha256": None,
        "platform": None,
        "variant": None,
        "revision": None,
        "model_free": model is None,
        "first_token_verified": False,
        "steps": [],
        "verdict": "FAIL",
    }
    try:
        if not 0 < timeout_seconds <= 120:
            raise ValueError("Timeout must be greater than zero and at most 120 seconds")
        if model is not None:
            if not 0 < model_timeout_seconds <= 1800:
                raise ValueError("Model timeout must be greater than zero and at most 1800 seconds")
            if not model.is_file():
                raise ValueError("Model file not found")
            if backend not in _BACKENDS:
                raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}")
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
                if os.name != "nt":
                    for info in archive.infolist():
                        mode = (info.external_attr >> 16) & 0o777
                        if mode & 0o111:
                            target_file = stage / info.filename
                            if target_file.is_file():
                                target_file.chmod(target_file.stat().st_mode | mode)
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
            if model is not None:
                command = first_token_command(bin_dir, suffix, model, backend, device, gpu_layers, max_model_mib, model_id)
                t0 = time.monotonic()
                step = {"step": "first_token", "status": "FAIL", "backend": backend}
                result["steps"].append(step)
                try:
                    process = runner(
                        command,
                        cwd=str(stage),
                        env=env,
                        timeout=model_timeout_seconds,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        errors="replace",
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    step["seconds"] = round(time.monotonic() - t0, 3)
                    raise RuntimeError(f"first_token exceeded {model_timeout_seconds:g}s") from exc
                except OSError as exc:
                    step["seconds"] = round(time.monotonic() - t0, 3)
                    raise RuntimeError(f"first_token could not start: {exc}") from exc
                step["seconds"] = round(time.monotonic() - t0, 3)
                step["exit_code"] = process.returncode
                step["stderr"] = (process.stderr or "")[-_OUTPUT_LIMIT:]
                if process.returncode != 0:
                    raise RuntimeError(f"first_token: smoke returned exit code {process.returncode}; see the step's stderr")
                try:
                    receipt = json.loads(process.stdout or "")
                except json.JSONDecodeError as exc:
                    raise RuntimeError("first_token: smoke printed no JSON receipt") from exc
                summary = first_token_summary(receipt)
                step["smoke"] = summary
                if summary["schema"] != "twarok.managed_smoke.v1":
                    raise RuntimeError("first_token: unexpected smoke receipt schema")
                if summary["all_output_pairs_match"] is not True:
                    raise RuntimeError("first_token: direct and gateway outputs did not match")
                if backend != "cpu" and not (summary["positive_gpu_offload_reported"] or summary["positive_gpu_allocation_measured"]):
                    raise RuntimeError("first_token: no GPU evidence for a GPU backend")
                step["status"] = "PASS"
                result["first_token_verified"] = True
        result["verdict"] = "PASS"
        if model is None:
            result["note"] = "Archive integrity and model-free bootstrap only. Not a fresh-machine or first-token acceptance."
        else:
            result["note"] = ("Archive integrity, bootstrap and first token: the bundle's own engine served the model once directly and "
                              "once through the gateway with matching output. Fresh-machine evidence only when run on one.")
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
    gate = parser.add_argument_group("first-token gate (opt-in; loads a model with the bundle's own engine)")
    gate.add_argument("--model", type=Path, help="GGUF to serve once; nothing about it but its size is recorded")
    gate.add_argument("--execute-model", action="store_true", help="required with --model: confirms a model may be loaded")
    gate.add_argument("--backend", choices=_BACKENDS, default="cpu")
    gate.add_argument("--device", help="engine device id, e.g. Vulkan0")
    gate.add_argument("--gpu-layers", type=int, help="default: 0 for cpu, 99 otherwise")
    gate.add_argument("--max-model-mib", type=int, default=4096)
    gate.add_argument("--model-timeout-seconds", type=float, default=300.0)
    args = parser.parse_args()
    if args.model is not None and not args.execute_model:
        parser.error("--model loads a model with the bundle's engine; add --execute-model to confirm")
    receipt = bootstrap(
        args.bundle,
        timeout_seconds=args.timeout_seconds,
        model=args.model,
        model_timeout_seconds=args.model_timeout_seconds,
        backend=args.backend,
        device=args.device,
        gpu_layers=args.gpu_layers,
        max_model_mib=args.max_model_mib,
    )
    print(json.dumps(receipt, sort_keys=True, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
