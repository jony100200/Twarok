"""Grader and gate behaviour of quality_eval.py, without a model or a server."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality_eval as qe  # noqa: E402


def row(pid: str, run: int, ok: bool, sha: str, label: str = "a", version: str = "v1") -> dict:
    return {"schema": qe.RECEIPT_SCHEMA, "label": label, "set_version": version, "id": pid, "run": run,
            "pass": ok, "output_sha256": sha, "category": "code", "note": ""}


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="twarok-quality-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def compare(self, ref, other, **flags) -> int:
        args = argparse.Namespace(reference=ref, other=other, allow_fail=flags.get("allow_fail", False),
                                  require_hash=flags.get("require_hash", False))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return qe.compare(args)

    def test_identical_passing_receipts_pass_the_gate(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, True, "x"), row("b", 1, True, "y")])
        other = write(self.root / "oth.jsonl", [row("a", 1, True, "x", "b"), row("b", 1, True, "y", "b")])
        self.assertEqual(self.compare(ref, other, require_hash=True), 0)

    def test_missing_prompt_in_other_fails_even_when_overlap_passes(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, True, "x"), row("b", 1, True, "y")])
        other = write(self.root / "oth.jsonl", [row("a", 1, True, "x", "b")])
        self.assertEqual(self.compare(ref, other), 1)

    def test_hash_mismatch_fails_only_when_parity_is_required(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, True, "x")])
        other = write(self.root / "oth.jsonl", [row("a", 1, True, "z", "b")])
        self.assertEqual(self.compare(ref, other), 0)
        self.assertEqual(self.compare(ref, other, require_hash=True), 1)

    def test_failing_prompt_fails_the_gate_unless_allowed(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, False, "x")])
        other = write(self.root / "oth.jsonl", [row("a", 1, True, "x", "b")])
        self.assertEqual(self.compare(ref, other), 1)
        self.assertEqual(self.compare(ref, other, allow_fail=True), 0)

    def test_duplicate_receipt_rows_are_refused(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, True, "x"), row("a", 1, True, "x")])
        with self.assertRaises(SystemExit):
            qe.load_receipts(ref)

    def test_prompt_set_version_mismatch_fails(self):
        ref = write(self.root / "ref.jsonl", [row("a", 1, True, "x", version="v1")])
        other = write(self.root / "oth.jsonl", [row("a", 1, True, "x", "b", version="v2")])
        self.assertEqual(self.compare(ref, other), 1)


class GraderTests(unittest.TestCase):
    def test_code_prompts_are_skipped_unless_execution_is_opted_in(self):
        qe.EXEC_UNTRUSTED["enabled"] = False
        ok, note = qe.grade({"type": "python_tests", "function": "f", "cases": [[[1], 1]]},
                            "```python\ndef f(x):\n    return x\n```", [])
        self.assertFalse(ok)
        self.assertIn("SKIPPED", note)

    def test_final_answer_accepts_boundary_but_not_prefix(self):
        check = {"type": "final_answer", "accept": ["no"]}
        self.assertTrue(qe.grade(check, "Reasoning...\nFinal answer: No (counterexample above).", [])[0])
        self.assertFalse(qe.grade(check, "Final answer: none", [])[0])
        self.assertFalse(qe.grade({"type": "final_answer", "accept": ["12:15"]}, "Final answer: 13:15", [])[0])

    def test_bengali_ratio_ignores_the_answer_label(self):
        check = {"type": "contains_any", "any": ["শাপলা"], "min": 1, "script": "bengali", "script_ratio": 0.8}
        self.assertTrue(qe.grade(check, "Final answer: শাপলা", [])[0])

    def test_tool_call_grading_matches_name_and_arguments(self):
        check = {"type": "tool_call", "name": "get_weather", "arguments": {"city": "Dhaka", "unit": "celsius"}}
        call = [{"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                                    "arguments": json.dumps({"city": "dhaka", "unit": "celsius"})}}]
        self.assertTrue(qe.grade(check, "", call)[0])
        self.assertFalse(qe.grade(check, "", [])[0])
        self.assertFalse(qe.grade({"type": "no_tool_call", "contains_any": ["56"]}, "56", call)[0])


if __name__ == "__main__":
    unittest.main()
