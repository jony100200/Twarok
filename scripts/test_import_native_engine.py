"""Model-free, network-free tests for the portable native source importer."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

MODULE_PATH = Path(__file__).resolve().with_name("import_native_engine.py")
SPEC = importlib.util.spec_from_file_location("twarok_native_import", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
importer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(importer)


def make_archive(path: Path, files: dict[str, bytes], *, symlink: bool = False) -> None:
    with tarfile.open(path, "w:") as archive:
        for name, payload in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
        if symlink:
            entry = tarfile.TarInfo("src/link.cpp")
            entry.type = tarfile.SYMTYPE
            entry.linkname = "../outside.cpp"
            archive.addfile(entry)


class PortableSourceImportTests(unittest.TestCase):
    def test_path_selection_and_traversal_refusal(self) -> None:
        self.assertEqual(importer.safe_source_path("common/ks-planner.cpp"), "common/ks-planner.cpp")
        self.assertEqual(importer.safe_source_path("CMakeLists.txt"), "CMakeLists.txt")
        self.assertIsNone(importer.safe_source_path(".github/workflows/secret.yml"))
        self.assertIsNone(importer.safe_source_path("models/model.gguf"))
        with self.assertRaises(RuntimeError):
            importer.safe_source_path("../private.txt")
        with self.assertRaises(RuntimeError):
            importer.safe_source_path("/outside/private.txt")

    def test_privacy_gate_refuses_private_hosts_without_echoing_values(self) -> None:
        for data in [b"host 192.168.1.25", b"location C:\\Users\\private", b"/home/someone/config"]:
            with self.subTest(value=data):
                with self.assertRaises(RuntimeError) as problem:
                    importer.audit_text("src/example.cpp", data)
                self.assertIn("src/example.cpp:1", str(problem.exception))
                self.assertNotIn(data.decode(), str(problem.exception))
        importer.audit_text("src/test.cpp", b"peer 192.0.2.74")

    def test_required_sources_and_binary_fixtures_are_separated(self) -> None:
        files = {name: b"// representative source\n" for name in importer.REQUIRED}
        files["src/example.cpp"] = b"int answer() { return 42; }\n"
        files["tools/ui/test.mp4"] = b"media fixtures are not part of the native source"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "input.tar"
            make_archive(archive, files)
            selected, skipped = importer.prepare_files(archive)
        self.assertIn("src/example.cpp", selected)
        self.assertNotIn("tools/ui/test.mp4", selected)
        self.assertGreaterEqual(skipped, 1)

    def test_missing_required_source_and_symlinks_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "input.tar"
            make_archive(archive, {"src/only.cpp": b"int main() { return 0; }"})
            with self.assertRaisesRegex(RuntimeError, "build inputs are missing"):
                importer.prepare_files(archive)
            make_archive(archive, {name: b"// source\n" for name in importer.REQUIRED}, symlink=True)
            with self.assertRaisesRegex(RuntimeError, "unsupported link"):
                importer.prepare_files(archive)


if __name__ == "__main__":
    unittest.main()
