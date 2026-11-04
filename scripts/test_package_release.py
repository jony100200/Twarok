"""Offline release packaging acceptance. Uses dummy executables, never weights."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_release import digest, inventory, verify_bundle, write_bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="twarok-bundle-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.native = self.root / "native"
        self.native.mkdir()
        self.host = self.root / "twarok.exe"
        self.host.write_bytes(b"MZ" + bytes(range(16)))
        (self.native / "llama-server.exe").write_bytes(b"MZ-LLAMA-SERVER")
        (self.native / "ggml.dll").write_bytes(b"MZ-GGML")
        (self.native / "llama-common.dll").write_bytes(b"MZ-COMMON")
        (self.native / "libggml-cpu.dll").write_bytes(b"MZ-CPU")
        (self.native / "private.gguf").write_bytes(b"DO_NOT_PACKAGE")
        (self.native / "secret.env").write_bytes(b"DO_NOT_PACKAGE")
        self.runtime = self.root / "runtime"
        self.runtime.mkdir()
        (self.runtime / "sycl9.dll").write_bytes(b"MZ-SYCL9")
        (self.runtime / "mkl_sycl_blas.6.dll").write_bytes(b"MZ-MKL")
        (self.runtime / "evil.dll").write_bytes(b"MZ-EVIL")
        self.extra_runtime = self.root / "runtime-extra"
        self.extra_runtime.mkdir()
        (self.extra_runtime / "dnnl.dll").write_bytes(b"MZ-DNNL")
        self.rev = "a" * 40

    def items(self):
        return inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0")

    def runtime_items(self, *libs: str):
        return inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0",
                         runtime_dirs=[self.runtime, self.extra_runtime], runtime_libs=list(libs))

    def test_reproducible_bundle_and_allowlisted_inventory(self):
        items = self.items()
        self.assertEqual(
            set(items),
            {"bin/twarok.exe", "bin/llama-server.exe", "bin/ggml.dll",
             "bin/llama-common.dll", "bin/libggml-cpu.dll", "MANIFEST.json", "README.txt"},
        )
        archive = self.root / "release.zip"
        first = write_bundle(items, archive)
        self.assertIn("Vendor runtime libraries included: none", items["README.txt"].decode("utf-8"))
        self.assertEqual(verify_bundle(archive)["source_revision"], self.rev)
        second = write_bundle(items, self.root / "release-again.zip")
        self.assertEqual(first, second)

    def test_changed_component_detected_after_build(self):
        archive = self.root / "release.zip"
        write_bundle(self.items(), archive)
        wrong = self.root / "altered.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(wrong, "w") as target:
            for file in source.infolist():
                data = source.read(file.filename)
                if file.filename == "bin/twarok.exe":
                    data += b"tamper"
                target.writestr(file, data)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_bundle(wrong)

    def test_missing_server_fails_before_archive(self):
        (self.native / "llama-server.exe").unlink()
        with self.assertRaisesRegex(ValueError, "Missing regular"):
            self.items()

    def test_existing_archive_not_overwritten(self):
        archive = self.root / "release.zip"
        write_bundle(self.items(), archive)
        before = archive.read_bytes()
        with self.assertRaises(FileExistsError):
            write_bundle(self.items(), archive)
        self.assertEqual(before, archive.read_bytes())

    def test_rejects_unsafe_archive_name(self):
        items = self.items()
        items["../escape.txt"] = b"bad"
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            write_bundle(items, self.root / "bad.zip")
        self.assertFalse((self.root / "bad.zip").exists())

    def test_rejects_extra_unlisted_files(self):
        archive = self.root / "release.zip"
        write_bundle(self.items(), archive)
        wrong = self.root / "extra.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(wrong, "w") as target:
            for file in source.infolist():
                target.writestr(file, source.read(file.filename))
            target.writestr("bin/injected.dll", b"not approved")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify_bundle(wrong)

    def test_bad_revision_or_platform_fails(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            inventory(self.host, self.native, "windows-x86_64", "bad", "0.1.0")
        with self.assertRaisesRegex(ValueError, "Unsupported platform"):
            inventory(self.host, self.native, "unknown", self.rev, "0.1.0")

    def test_wrong_host_name_fails(self):
        bad = self.root / "not-twarok.exe"
        bad.write_bytes(b"MZ")
        with self.assertRaisesRegex(ValueError, "selected platform"):
            inventory(bad, self.native, "windows-x86_64", self.rev, "0.1.0")

    def test_linux_layout_and_archive_verification(self):
        linux_host = self.root / "twarok"
        linux_host.write_bytes(b"ELF-HOST")
        (self.native / "llama-server").write_bytes(b"ELF-NATIVE")
        (self.native / "libggml-cpu.so.0").write_bytes(b"ELF-CPU")
        items = inventory(linux_host, self.native, "linux-x86_64", self.rev, "0.1.0")
        self.assertIn("bin/libggml-cpu.so.0", items)
        archive = self.root / "linux.zip"
        write_bundle(items, archive)
        self.assertEqual(verify_bundle(archive)["platform"], "linux-x86_64")

    def test_symlink_archive_member_is_refused(self):
        archive = self.root / "release.zip"
        write_bundle(self.items(), archive)
        wrong = self.root / "symlink.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(wrong, "w") as target:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename == "bin/twarok.exe":
                    info.external_attr = 0o120777 << 16
                    info.create_system = 3
                target.writestr(info, data)
        with self.assertRaisesRegex(ValueError, "non-regular"):
            verify_bundle(wrong)

    def test_variant_recorded_and_verified(self):
        items = inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0",
                          variant="vulkan")
        self.assertIn("(windows-x86_64, vulkan engine)", items["README.txt"].decode("utf-8"))
        archive = self.root / "vulkan.zip"
        write_bundle(items, archive)
        self.assertEqual(verify_bundle(archive)["variant"], "vulkan")
        # Default stays cpu; a manifest without the field verifies as cpu.
        self.assertEqual(json.loads(self.items()["MANIFEST.json"])["variant"], "cpu")
        with self.assertRaises(ValueError):
            inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0", variant="metal")

    def test_tampered_variant_refused(self):
        items = inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0",
                          variant="sycl")
        manifest = json.loads(items["MANIFEST.json"])
        manifest["variant"] = "rocm"
        items["MANIFEST.json"] = json.dumps(manifest).encode("utf-8")
        archive = self.root / "tampered-variant.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for name, data in items.items():
                z.writestr(name, data)
        with self.assertRaises(ValueError):
            verify_bundle(archive)

    def test_level_zero_adapter_dependencies_are_approved_runtime_names(self):
        (self.runtime / "umf.dll").write_bytes(b"MZ-UMF")
        (self.runtime / "libhwloc-15.dll").write_bytes(b"MZ-HWLOC")
        items = self.runtime_items("umf.dll", "libhwloc-15.dll")
        self.assertIn("bin/umf.dll", items)
        self.assertIn("bin/libhwloc-15.dll", items)
        with self.assertRaises(ValueError):
            self.runtime_items("hwloc.dll")

    def test_runtime_libraries_bundled_and_verified(self):
        items = self.runtime_items("sycl9.dll", "dnnl.dll", "mkl_sycl_blas.6.dll")
        self.assertIn("bin/sycl9.dll", items)
        self.assertEqual(items["bin/dnnl.dll"], b"MZ-DNNL")
        self.assertIn("bin/mkl_sycl_blas.6.dll", items)
        self.assertNotIn("bin/tbb12.dll", items)
        self.assertIn(
            "Vendor runtime libraries included: dnnl.dll, mkl_sycl_blas.6.dll, sycl9.dll",
            items["README.txt"].decode("utf-8"),
        )
        archive = self.root / "runtime.zip"
        write_bundle(items, archive)
        manifest = verify_bundle(archive)
        self.assertEqual(
            [entry["name"] for entry in manifest["runtime_libraries"]],
            ["dnnl.dll", "mkl_sycl_blas.6.dll", "sycl9.dll"],
        )
        self.assertEqual(
            set(manifest["runtime_libraries"][0]),
            {"name", "sha256", "bytes"},
        )
        self.assertEqual(manifest["runtime_libraries"][0]["sha256"], digest(b"MZ-DNNL"))
        self.assertEqual(
            digest(archive.read_bytes()),
            write_bundle(items, self.root / "runtime-again.zip"),
        )

    def test_disallowed_runtime_library_name_refused(self):
        self.assertNotIn("bin/evil.dll", self.runtime_items("sycl9.dll"))
        with self.assertRaisesRegex(ValueError, "Unapproved vendor runtime library name"):
            self.runtime_items("evil.dll")
        with self.assertRaisesRegex(ValueError, "Unapproved vendor runtime library name"):
            self.runtime_items("kernel32.dll")
        with self.assertRaisesRegex(ValueError, "Duplicate vendor runtime library request"):
            self.runtime_items("sycl9.dll", "SYCL9.DLL")

    def test_requested_runtime_library_missing_refused(self):
        with self.assertRaisesRegex(ValueError, "not found in any runtime directory"):
            self.runtime_items("tbb12.dll")
        missing = self.root / "absent-runtime"
        with self.assertRaisesRegex(ValueError, "Missing vendor runtime directory"):
            inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0",
                      runtime_dirs=[missing], runtime_libs=["sycl9.dll"])

    def test_runtime_library_in_two_directories_refused(self):
        (self.extra_runtime / "sycl9.dll").write_bytes(b"MZ-OTHER")
        with self.assertRaisesRegex(ValueError, "multiple runtime directories"):
            self.runtime_items("sycl9.dll")

    def test_unlisted_runtime_library_in_archive_refused(self):
        archive = self.root / "runtime.zip"
        write_bundle(self.runtime_items("sycl9.dll"), archive)
        wrong = self.root / "unlisted-runtime.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(wrong, "w") as target:
            for info in source.infolist():
                target.writestr(info, source.read(info.filename))
            target.writestr("bin/tbb12.dll", b"not recorded")
        with self.assertRaisesRegex(ValueError, "not recorded in the manifest"):
            verify_bundle(wrong)

    def test_manifest_runtime_library_without_file_refused(self):
        archive = self.root / "runtime.zip"
        write_bundle(self.runtime_items("sycl9.dll", "dnnl.dll"), archive)
        wrong = self.root / "missing-runtime.zip"
        with zipfile.ZipFile(archive) as source:
            manifest = json.loads(source.read("MANIFEST.json"))
            manifest["files"] = [e for e in manifest["files"] if e["path"] != "bin/dnnl.dll"]
            with zipfile.ZipFile(wrong, "w") as target:
                for info in source.infolist():
                    if info.filename == "bin/dnnl.dll":
                        continue
                    data = source.read(info.filename)
                    if info.filename == "MANIFEST.json":
                        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
                    target.writestr(info, data)
        with self.assertRaisesRegex(ValueError, "missing from the release"):
            verify_bundle(wrong)

    def test_runtime_library_manifest_digest_mismatch_refused(self):
        archive = self.root / "runtime.zip"
        write_bundle(self.runtime_items("sycl9.dll"), archive)
        wrong = self.root / "bad-runtime-digest.zip"
        with zipfile.ZipFile(archive) as source:
            manifest = json.loads(source.read("MANIFEST.json"))
            manifest["runtime_libraries"][0]["sha256"] = "0" * 64
            with zipfile.ZipFile(wrong, "w") as target:
                for info in source.infolist():
                    data = source.read(info.filename)
                    if info.filename == "MANIFEST.json":
                        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
                    target.writestr(info, data)
        with self.assertRaisesRegex(ValueError, "Runtime library digest mismatch"):
            verify_bundle(wrong)


if __name__ == "__main__":
    unittest.main()
