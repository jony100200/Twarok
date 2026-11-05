"""Release bootstrap tests: never execute a model or start a server (the first-token gate is driven by a fake runner)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from first_run_acceptance import bootstrap, first_token_command, scrubbed_env
from package_release import inventory, write_bundle


class FirstRunAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="twarok-first-run-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        native = self.root / "native"
        native.mkdir()
        host = self.root / "twarok.exe"
        host.write_bytes(b"MZ-HOST")
        (native / "llama-server.exe").write_bytes(b"MZ-SERVER")
        (native / "ggml.dll").write_bytes(b"MZ-GGML")
        items = inventory(host, native, "windows-x86_64", "a" * 40, "0.1.0")
        self.bundle = self.root / "test.zip"
        write_bundle(items, self.bundle)

    def run_mock(self, returncode: int = 0):
        calls: list[tuple] = []

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            label = "twarok" if args[0].endswith("twarok.exe") else "llama-server"
            return subprocess.CompletedProcess(args, returncode, f"{label} OK", "")

        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            with mock.patch.dict(os.environ, {"SystemRoot": "C:\\Windows",
                                             "PATH": "C:\\third-party-sdk\\bin",
                                             "ONEAPI_ROOT": "C:\\third-party-sdk"}):
                receipt = bootstrap(self.bundle, runner=fake_run)
        return receipt, calls

    def smoke_receipt(self, **overrides) -> dict:
        receipt = {"schema": "twarok.managed_smoke.v1", "backend_kind": "vulkan", "model_bytes": 590_000_000,
                   "startup_ms": 1200, "all_output_pairs_match": True, "native_process_stopped": True,
                   "native_gpu_offload": {"positive_gpu_offload_reported": True},
                   "gpu_process_memory": {"positive_gpu_allocation_measured": False}}
        receipt.update(overrides)
        return receipt

    def run_gate(self, receipt: dict, backend: str = "vulkan", returncode: int = 0):
        model = self.root / "tiny.gguf"
        model.write_bytes(b"GGUF")
        calls: list[list[str]] = []

        def fake_run(args, **kwargs):
            calls.append(list(args))
            if "smoke" in args:
                return subprocess.CompletedProcess(args, returncode, json.dumps(receipt), "smoke stderr")
            return subprocess.CompletedProcess(args, 0, "OK", "")

        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            with mock.patch.dict(os.environ, {"SystemRoot": "C:\\Windows", "PATH": "C:\\x"}):
                out = bootstrap(self.bundle, runner=fake_run, model=model, backend=backend, device="Vulkan0")
        return out, calls

    def test_first_token_gate_passes_on_a_matching_receipt_with_gpu_evidence(self):
        receipt, calls = self.run_gate(self.smoke_receipt())
        self.assertEqual(receipt["verdict"], "PASS", receipt)
        self.assertTrue(receipt["first_token_verified"])
        self.assertFalse(receipt["model_free"])
        smoke = calls[-1]
        self.assertEqual(smoke[1], "smoke")
        self.assertIn("--require-gpu-evidence", smoke)
        self.assertIn("--execute", smoke)
        self.assertEqual(smoke[smoke.index("--gpu-layers") + 1], "99")
        self.assertEqual(smoke[smoke.index("--device") + 1], "Vulkan0")
        step = receipt["steps"][-1]
        self.assertEqual(step["status"], "PASS")
        self.assertNotIn("tiny.gguf", json.dumps(receipt))

    def test_first_token_gate_fails_without_gpu_evidence_on_a_gpu_backend(self):
        receipt, _ = self.run_gate(self.smoke_receipt(native_gpu_offload={"positive_gpu_offload_reported": False}))
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertFalse(receipt["first_token_verified"])
        self.assertIn("no GPU evidence", receipt["error"])

    def test_first_token_gate_fails_on_mismatched_outputs_or_nonzero_exit(self):
        receipt, _ = self.run_gate(self.smoke_receipt(all_output_pairs_match=False))
        self.assertIn("did not match", receipt["error"])
        receipt, _ = self.run_gate(self.smoke_receipt(), returncode=3)
        self.assertIn("exit code 3", receipt["error"])
        self.assertEqual(receipt["steps"][-1]["stderr"], "smoke stderr")

    def test_cpu_gate_needs_no_gpu_evidence_and_offloads_nothing(self):
        cpu = self.smoke_receipt(backend_kind="cpu", native_gpu_offload={}, gpu_process_memory={})
        receipt, calls = self.run_gate(cpu, backend="cpu")
        self.assertEqual(receipt["verdict"], "PASS", receipt)
        self.assertNotIn("--require-gpu-evidence", calls[-1])
        self.assertEqual(calls[-1][calls[-1].index("--gpu-layers") + 1], "0")

    def test_first_token_command_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            first_token_command(self.root, ".exe", self.root / "m.gguf", "metal", None, None, 4096, "x")

    def test_verified_bundle_bootstraps_both_executables_without_model(self):
        receipt, calls = self.run_mock()
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(receipt["platform"], "windows-x86_64")
        self.assertEqual(receipt["variant"], "cpu")
        self.assertEqual(len(receipt["archive_sha256"]), 64)
        self.assertEqual([s["step"] for s in receipt["steps"]],
                         ["host_help", "engine_version"])
        self.assertTrue(receipt["model_free"])
        self.assertFalse(receipt["first_token_verified"])
        self.assertEqual(len(calls), 2)
        self.assertEqual([args[1] for args, _ in calls], ["--help", "--version"])
        for args, kwargs in calls:
            self.assertEqual(kwargs["timeout"], 20.0)
            self.assertNotIn("third-party-sdk", kwargs["env"]["PATH"])
            self.assertNotIn("ONEAPI_ROOT", kwargs["env"])
            self.assertEqual(kwargs["cwd"], str(Path(args[0]).parent.parent))
        self.assertEqual(list(self.root.glob("twarok-bootstrap-*")), [])

    def test_nonzero_exit_is_a_release_failure(self):
        receipt, calls = self.run_mock(returncode=-1073741515)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertEqual(len(calls), 1)
        self.assertIn("runtime dependencies", receipt["error"])
        self.assertFalse(receipt["first_token_verified"])

    def test_timeout_is_bounded_and_reported(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])
        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            with mock.patch.dict(os.environ, {"SystemRoot": "C:\\Windows"}):
                receipt = bootstrap(self.bundle, timeout_seconds=0.25, runner=hung)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("exceeded", receipt["error"])
        self.assertEqual(receipt["steps"][0]["step"], "host_help")

    def test_os_dependency_failure_is_reported(self):
        def missing(*args, **kwargs):
            raise FileNotFoundError("missing side-by-side runtime DLL")
        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            with mock.patch.dict(os.environ, {"SystemRoot": "C:\\Windows"}):
                receipt = bootstrap(self.bundle, runner=missing)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("missing runtime dependency", receipt["error"])

    def test_empty_help_output_is_a_failure(self):
        def silent(args, **kwargs):
            return subprocess.CompletedProcess(args, 0, "", "")
        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            with mock.patch.dict(os.environ, {"SystemRoot": "C:\\Windows"}):
                receipt = bootstrap(self.bundle, runner=silent)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("printed no version/help text", receipt["error"])

    def test_linux_bundle_uses_native_names_and_side_by_side_libs(self):
        native = self.root / "linux-native"
        native.mkdir()
        host = self.root / "twarok"
        host.write_bytes(b"ELF-HOST")
        (native / "llama-server").write_bytes(b"ELF-SERVER")
        (native / "libggml-cpu.so.0").write_bytes(b"ELF-CPU")
        items = inventory(host, native, "linux-x86_64", "a" * 40, "0.1.0")
        bundle = self.root / "linux.zip"
        write_bundle(items, bundle)
        invocations = []
        def fake(args, **kwargs):
            invocations.append((args, kwargs))
            return subprocess.CompletedProcess(args, 0, "version 1", "")
        with mock.patch("first_run_acceptance.host_target", return_value="linux-x86_64"):
            receipt = bootstrap(bundle, runner=fake)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(len(invocations), 2)
        self.assertTrue(invocations[0][0][0].endswith("twarok"))
        self.assertTrue(invocations[1][0][0].endswith("llama-server"))
        self.assertEqual(
            invocations[0][1]["env"]["LD_LIBRARY_PATH"],
            str(Path(invocations[0][0][0]).parent),
        )

    def test_archive_tamper_fails_before_execution(self):
        broken = self.root / "broken.zip"
        with zipfile.ZipFile(self.bundle) as original, zipfile.ZipFile(broken, "w") as new:
            for item in original.infolist():
                data = original.read(item.filename)
                if item.filename == "bin/twarok.exe":
                    data = b"TAMPER" + data
                new.writestr(item, data)
        with mock.patch("first_run_acceptance.host_target", return_value="windows-x86_64"):
            receipt = bootstrap(broken, runner=lambda *a, **kw: self.fail("must not run"))
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("mismatch", receipt["error"])
        self.assertEqual(receipt["steps"], [])

    def test_platform_mismatch_fails_before_execution(self):
        with mock.patch("first_run_acceptance.host_target", return_value="linux-x86_64"):
            receipt = bootstrap(self.bundle, runner=lambda *a, **kw: self.fail("must not run"))
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("host is linux-x86_64", receipt["error"])

    def test_invalid_timeout_fails(self):
        receipt = bootstrap(self.bundle, timeout_seconds=0)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("at most 120", receipt["error"])

    def test_scrubbed_linux_environment_uses_only_bundle_libraries(self):
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/my-sdk", "PATH": "/my-sdk/bin",
                                         "PYTHONPATH": "/tmp/injected"}):
            env = scrubbed_env(Path("/bundle/bin"), "linux-x86_64")
        self.assertEqual(env["LD_LIBRARY_PATH"], str(Path("/bundle/bin")))
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        self.assertNotIn("PYTHONPATH", env)


if __name__ == "__main__":
    unittest.main()
