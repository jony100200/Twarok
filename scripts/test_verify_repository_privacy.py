"""Offline privacy guardrails for repository files and public documentation."""
import unittest
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_repository_privacy import (
    PINNED_NATIVE_NPMRC, ROOT, approved_native_npmrc,
    private_path, guide_findings,
)


class RepositoryPrivacyTests(unittest.TestCase):
    def test_only_exact_pinned_native_npmrc_is_exempt(self):
        self.assertTrue(private_path(PINNED_NATIVE_NPMRC))
        if (ROOT / PINNED_NATIVE_NPMRC).is_file():
            self.assertTrue(approved_native_npmrc(ROOT, PINNED_NATIVE_NPMRC))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / PINNED_NATIVE_NPMRC
            target.parent.mkdir(parents=True)
            target.write_text("engine-strict=true\n_authToken=unsafe\n")
            self.assertFalse(approved_native_npmrc(root, PINNED_NATIVE_NPMRC))
            self.assertFalse(approved_native_npmrc(root, "other/.npmrc"))

    def test_rejects_private_local_files(self):
        for path in (
            "UpStream/.claude/settings.local.json", "settings.local.json", ".env",
            "local_settings.py", "configs/credentials.json", "data/.env.production",
            ".ssh/id_rsa", "work/.venv/lib/foo.py", "certs/server.pem",
        ):
            with self.subTest(path=path):
                self.assertTrue(private_path(path))

    def test_preserves_safe_source_and_configuration(self):
        for path in (
            "engine/native/common/ks-planner.cpp", "engine/source-lock.json",
            "Cargo.lock", "Cargo.toml", ".env.example", ".env.sample",
            "scripts/test_verify_repository_privacy.py", "assets/brand/logo.png",
        ):
            with self.subTest(path=path):
                self.assertFalse(private_path(path))

    def test_rejects_personal_guide_paths_without_leaking_values(self):
        cases = (
            ("some example path C:\\Example\\Models", "windows_absolute_path"),
            ("a developer path /home/example/private", "user_home_path"),
            ("ssh to 192.168.7.42", "private_lan_address"),
            ("ssh to 172.16.2.20", "private_lan_address"),
            ("ssh to 10.2.3.4", "private_lan_address"),
        )
        for sample, expected in cases:
            with self.subTest(rule=expected):
                self.assertIn(expected, guide_findings(sample))
                self.assertNotIn(sample, guide_findings(sample))

    def test_preserves_portable_documentation_examples(self):
        samples = (
            "twarok --model path/to/model.gguf", "127.0.0.1:8080",
            "model path: /tmp/test.gguf", "example address 192.0.2.74",
            "host: localhost; upstream port: 8098",
        )
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual([], guide_findings(sample))


if __name__ == "__main__":
    unittest.main()
