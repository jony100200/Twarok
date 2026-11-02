"""Offline release packaging acceptance. Uses dummy executables, never weights."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_release import inventory, verify_bundle, write_bundle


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
        self.rev = "a" * 40

    def items(self):
        return inventory(self.host, self.native, "windows-x86_64", self.rev, "0.1.0")

    def test_reproducible_bundle_and_allowlisted_inventory(self):
        items = self.items()
        self.assertEqual(
            set(items),
            {"bin/twarok.exe", "bin/llama-server.exe", "bin/ggml.dll",
             "bin/llama-common.dll", "bin/libggml-cpu.dll", "MANIFEST.json", "README.txt"},
        )
        archive = self.root / "release.zip"
        first = write_bundle(items, archive)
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


if __name__ == "__main__":
    unittest.main()
