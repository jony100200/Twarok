"""Offline native source parity report consistency tests."""
import unittest

from engine_parity import report
from import_native_engine import blob_sha
from verify_engine_snapshot import pinned_source_bytes


class EngineParityTests(unittest.TestCase):
    def test_windows_checkout_crlf_only_with_exact_pinned_blob(self) -> None:
        original = b"line one\nline two\n"
        expected = blob_sha(original)
        self.assertEqual(pinned_source_bytes("sample.cpp", original, expected), original)
        self.assertEqual(
            pinned_source_bytes("sample.cpp", original.replace(b"\n", b"\r\n"), expected),
            original,
        )
        with self.assertRaisesRegex(ValueError, "Source bytes differ"):
            pinned_source_bytes("sample.cpp", b"changed\r\nline two\r\n", expected)

    def test_source_totals_and_runtime_gates_are_honest(self) -> None:
        value = report()
        self.assertEqual(
            value["native_source_expected"],
            value["native_source_imported"] + value["native_source_missing"],
        )
        self.assertEqual(value["native_source_extra"], 0)
        self.assertEqual(
            value["native_source_imported"],
            value["native_source_byte_identical"] + value["audited_privacy_overrides"],
        )
        self.assertIn(value["source_parity"], ("PASS", "INCOMPLETE"))
        self.assertEqual(value["model_output_parity"], "NOT_RUN")
        self.assertEqual(value["intel_sycl_parity"], "NOT_RUN")
        self.assertEqual(value["native_build_parity"], "NOT_RUN")
        self.assertEqual(
            value["engine_standalone_build_ready"], value["source_parity"] == "PASS",
        )


if __name__ == "__main__":
    unittest.main()
