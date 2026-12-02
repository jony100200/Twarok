"""Model-free, network-free tests for the portable native source importer."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import subprocess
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
    def test_pinned_archive_ignores_windows_autocrlf(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            repo = root / "source"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "core.autocrlf", "true"],
                check=True,
            )
            paths = (importer.SOURCE_ROOT_FILES | importer.SOURCE_BUILD_SCRIPTS)
            for name in paths:
                target = repo / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"first line\nsecond line\n")
            for name in importer.SOURCE_DIRS:
                target = repo / name / "fixture.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"fixture\n")
            subprocess.run(
                ["git", "-C", str(repo), "add", "-A"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=Test",
                 "-c", "user.email=test@example.invalid",
                 "commit", "-qm", "Fixture"], check=True,
            )
            sha = importer.git("rev-parse", "HEAD", cwd=repo)
            tree = importer.git("rev-parse", "HEAD^{tree}", cwd=repo)
            archive = root / "source.tar"
            importer.inspect_source(repo, sha, archive, tree)
            with tarfile.open(archive, "r:") as source:
                archived = source.extractfile("AUTHORS")
                self.assertIsNotNone(archived)
                self.assertEqual(archived.read(), b"first line\nsecond line\n")

    def test_path_selection_and_traversal_refusal(self) -> None:
        self.assertEqual(importer.safe_source_path("common/ks-planner.cpp"), "common/ks-planner.cpp")
        self.assertEqual(importer.safe_source_path("CMakeLists.txt"), "CMakeLists.txt")
        self.assertIsNone(importer.safe_source_path(".github/workflows/secret.yml"))
        self.assertIsNone(importer.safe_source_path("models/model.gguf"))
        with self.assertRaises(RuntimeError):
            importer.safe_source_path("../private.txt")
        with self.assertRaises(RuntimeError):
            importer.safe_source_path("/outside/private.txt")

    def test_server_cidr_comment_does_not_exempt_private_hosts(self) -> None:
        name = "tools/server/server-common.cpp"
        importer.audit_text(name, b"guard(); // 192.168.0.0/16")
        with self.assertRaisesRegex(RuntimeError, "privacy review required"):
            importer.audit_text(name, b'connect("192.168.3.7"); // 192.168.0.0/16')
        with self.assertRaisesRegex(RuntimeError, "privacy review required"):
            importer.audit_text("other.cpp", b"// 192.168.0.0/16")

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



class ExactSourceParityTests(unittest.TestCase):
    def test_lock_contains_complete_portable_engine_and_all_backends(self) -> None:
        lock = importer.load_lock()
        paths = {entry[0] for entry in lock["files"]}
        self.assertEqual(len(paths), lock["source_files_count"])
        self.assertEqual(lock["source_commit"], "2f72f584a37fdc201aa34b168672b51da2ef0547")
        self.assertGreater(len(paths), 3_000)
        self.assertTrue(importer.REQUIRED.issubset(paths))
        self.assertTrue(any(name.startswith("ggml/src/ggml-sycl/") for name in paths))
        self.assertTrue(any(name.startswith("ggml/src/ggml-cuda/") for name in paths))
        self.assertTrue(any(name.startswith("ggml/src/ggml-vulkan/") for name in paths))
        self.assertTrue(any(name.startswith("ggml/src/ggml-cpu/") for name in paths))
        self.assertTrue(any(name.startswith("tools/server/") for name in paths))
        self.assertNotIn("tools/ui/.env.example", paths)
        self.assertFalse(any(name.startswith(("docs/", "models/", ".github/")) for name in paths))

    def test_pinned_git_blobs_are_checked_before_import(self) -> None:
        files = {name: b"// source\n" for name in importer.REQUIRED}
        files["src/custom.cpp"] = b"int custom() { return 42; }\n"
        lock = {
            "files": [
                [name, importer.blob_sha(value), len(value), "100644"]
                for name, value in sorted(files.items())
            ],
            "audited_overrides": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "source.tar"
            make_archive(archive, files)
            selected, ignored = importer.prepare_files(archive, lock)
            self.assertEqual(len(selected), len(files))
            self.assertGreaterEqual(ignored, 0)
            corrupted = dict(files)
            corrupted["src/custom.cpp"] = b"int custom() { return 0; }\n"
            make_archive(archive, corrupted)
            with self.assertRaisesRegex(RuntimeError, "Pinned source bytes differ"):
                importer.prepare_files(archive, lock)

    def test_missing_pinned_sources_are_rejected(self) -> None:
        files = {name: b"// source\n" for name in importer.REQUIRED}
        lock = {
            "files": [
                [name, importer.blob_sha(value), len(value), "100644"]
                for name, value in files.items()
            ],
            "audited_overrides": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "source.tar"
            make_archive(archive, {name: value for name, value in files.items() if name != "include/llama.h"})
            with self.assertRaisesRegex(RuntimeError, "Native build inputs are missing"):
                importer.prepare_files(archive, lock)

    def test_unlisted_source_file_cannot_sneak_into_import(self) -> None:
        files = {name: b"// source\n" for name in importer.REQUIRED}
        lock = {
            "files": [
                [name, importer.blob_sha(value), len(value), "100644"]
                for name, value in files.items()
            ],
            "audited_overrides": {},
        }
        extra = dict(files)
        extra["src/unreviewed.cpp"] = b"int surprise() { return 1; }\n"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "source.tar"
            make_archive(archive, extra)
            selected, ignored = importer.prepare_files(archive, lock)
            self.assertEqual(set(selected), set(files))
            self.assertGreaterEqual(ignored, 1)



class PinnedFixturePrivacyTests(unittest.TestCase):
    def test_reviewed_example_in_locked_source_path_is_accepted(self) -> None:
        importer.audit_text(
            "tools/server/README.md",
            b'    api_key = "sk-no-key-required"\n',
        )
        importer.audit_text(
            "tools/ui/src/lib/utils/url.ts",
            b" *   '192.168.1.1'               -> null\n",
        )

    def test_same_value_in_unknown_source_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "privacy review required"):
            importer.audit_text(
                "src/unknown.cpp",
                b'api_key = "sk-no-key-required"\n',
            )
        with self.assertRaisesRegex(RuntimeError, "privacy review required"):
            importer.audit_text(
                "src/unknown.cpp",
                b"private host 192.168.1.1\n",
            )

    def test_unreviewed_machine_ip_in_reviewed_fixture_file_still_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "privacy review required"):
            importer.audit_text(
                "tools/ui/src/lib/utils/url.ts",
                b"home IP is 192.168.42.17\n",
            )


if __name__ == "__main__":
    unittest.main()
