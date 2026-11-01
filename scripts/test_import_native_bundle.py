"""Offline tests for private source bundle import without cloud credentials."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from import_native_engine import blob_sha
from import_native_bundle import inspect_bundle


class PrivateSourceBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.files = {
            "include/llama.h": b"// header\n",
            "src/example.cpp": b"int answer = 42;\n",
        }
        self.lock = {
            "source_repository": "example/private-native",
            "source_commit": "a" * 40,
            "source_tree_sha": "b" * 40,
            "source_files_count": 2,
            "source_files_bytes": sum(len(x) for x in self.files.values()),
            "audited_overrides": {},
            "files": [
                [path, blob_sha(value), len(value), "100644"]
                for path, value in sorted(self.files.items())
            ],
        }

    def write_bundle(self, contents: dict[str, bytes] | None = None, name_override: str | None = None) -> None:
        contents = contents or self.files
        digest = hashlib.sha256()
        for path, data in sorted(self.files.items()):
            digest.update(path.encode() + b"\0")
            digest.update(hashlib.sha256(data).digest())
        manifest = {
            "schema": "twarok.native_transfer_bundle.v1",
            "source_commit": self.lock["source_commit"],
            "source_tree": self.lock["source_tree_sha"],
            "file_count": 2,
            "source_bytes": self.lock["source_files_bytes"],
            "bundle_file_bytes": sum(len(x) for x in self.files.values()),
            "privacy_redactions": {},
            "content_manifest_sha256": digest.hexdigest(),
            "files": [
                [path, blob_sha(data), blob_sha(data), len(data), "100644"]
                for path, data in sorted(self.files.items())
            ],
        }
        (self.folder / "source-bundle-manifest.json").write_text(json.dumps(manifest))
        with tarfile.open(self.folder / "native-source.tar.gz", "w:gz") as tar:
            for index, (path, data) in enumerate(sorted(contents.items())):
                file_name = name_override if index == 0 and name_override else path
                info = tarfile.TarInfo(file_name)
                info.mode = 0o644
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    def test_verified_complete_source_bundle(self) -> None:
        self.write_bundle()
        files, status = inspect_bundle(self.folder, self.lock)
        self.assertEqual(set(files), set(self.files))
        self.assertEqual(status["imported_file_count"], 2)
        self.assertEqual(status["status"], "native_source_imported_build_unverified")

    def test_reject_mutated_source_even_with_valid_manifest(self) -> None:
        modified = dict(self.files)
        modified["src/example.cpp"] = b"int answer = 43;\n"
        self.write_bundle(modified)
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            inspect_bundle(self.folder, self.lock)

    def test_reject_archive_path_traversal(self) -> None:
        self.write_bundle(name_override="../unsafe.h")
        with self.assertRaisesRegex(ValueError, "Unsafe, unpinned"):
            inspect_bundle(self.folder, self.lock)

    def test_reject_incomplete_bundle(self) -> None:
        self.write_bundle({"include/llama.h": self.files["include/llama.h"]})
        with self.assertRaisesRegex(ValueError, "missing required"):
            inspect_bundle(self.folder, self.lock)

    def test_reject_unapproved_override(self) -> None:
        self.write_bundle()
        manifest_path = self.folder / "source-bundle-manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0][2] = "f" * 40
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "neither original nor approved override"):
            inspect_bundle(self.folder, self.lock)


if __name__ == "__main__":
    unittest.main()
