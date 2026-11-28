"""Twarok G2 quality gate: run a prompt set against an OpenAI-compatible
chat endpoint and grade every answer deterministically, without an LLM judge.

    python scripts/quality_eval.py run --server http://127.0.0.1:8081 \
        --model-id local-agent --label ornith-cache-on \
        --prompt-set docs/quality/prompt_set_v1.json --out receipts.jsonl --runs 2
    python scripts/quality_eval.py compare ref.jsonl other.jsonl

`run` writes one JSON line per (prompt, run) with the verdict and the SHA-256
of the raw answer, then prints a per-category summary. `compare` prints, per
prompt, whether both files pass and whether their answer hashes agree, which
is the parity evidence for cache-on vs cache-off and KS vs stock.

Code prompts execute MODEL-GENERATED PYTHON. It runs in a separate `python -I`
process with a timeout and a scrubbed environment, but that is NOT a sandbox:
the code can read and write the host filesystem and open network connections.
Run code prompts only on a machine you are willing to expose to the model's
output, and only with --exec-untrusted; without it they are graded SKIPPED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

SCHEMA = "twarok.quality_prompt_set.v1"
EXEC_UNTRUSTED = {"enabled": False}
RECEIPT_SCHEMA = "twarok.quality_receipt.v1"
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
FINAL = re.compile(r"final answer\s*[:：]\s*(.+)", re.IGNORECASE)
BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
HARNESS = r"""
import json, sys, importlib.util
spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
function = getattr(module, sys.argv[2])
cases = json.loads(sys.argv[3])
results = []
for args, expected in cases:
    try:
        got = function(*args)
        results.append(got == expected)
    except Exception:
        results.append(False)
print(json.dumps(results))
"""


def load_prompt_set(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError("Unknown prompt set schema")
    ids = [p["id"] for p in data["prompts"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt ids")
    return data


def normalise_answer(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(BENGALI_DIGITS)
    text = text.strip().strip("*`\"'").strip().rstrip(".。।").strip().lower()
    return re.sub(r"\s+", " ", text)


def final_answer(text: str) -> str | None:
    matches = FINAL.findall(text)
    if matches:
        return normalise_answer(matches[-1].splitlines()[0])
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return normalise_answer(lines[-1]) if lines else None


LABEL_WORDS = re.compile(r"final answer|answer|উত্তর", re.IGNORECASE)


def bengali_ratio(text: str) -> float:
    """Share of letters in the Bengali block, ignoring the requested
    'Final answer' label so the label itself cannot fail a Bengali reply."""
    text = LABEL_WORDS.sub(" ", text)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    bengali = sum(1 for c in letters if "ঀ" <= c <= "৿")
    return bengali / len(letters)


def run_python_tests(code: str, function: str, cases: list, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="twarok-quality-") as tmp:
        candidate = Path(tmp) / "candidate.py"
        candidate.write_text(code, encoding="utf-8")
        harness = Path(tmp) / "harness.py"
        harness.write_text(HARNESS, encoding="utf-8")
        try:
            env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                   "TEMP": tmp, "TMP": tmp}
            proc = subprocess.run(
                [sys.executable, "-I", str(harness), str(candidate), function, json.dumps(cases)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode != 0:
            return False, (proc.stderr.strip().splitlines() or ["error"])[-1][:200]
        try:
            results = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return False, "harness produced no result"
        return all(results), f"{sum(results)}/{len(results)} cases"


def match_argument(expected, got) -> bool:
    if isinstance(expected, dict) and ("contains" in expected or "starts_with" in expected):
        if not isinstance(got, str):
            return False
        if "contains" in expected and expected["contains"].lower() not in got.lower():
            return False
        if "starts_with" in expected and not got.startswith(expected["starts_with"]):
            return False
        return True
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return float(expected) == float(got)
    if isinstance(expected, (int, float)) and isinstance(got, str):
        try:
            return float(expected) == float(got)
        except ValueError:
            return False
    if isinstance(expected, str) and isinstance(got, str):
        return expected.casefold() == got.casefold()
    return expected == got


def grade(check: dict, content: str, tool_calls: list) -> tuple[bool, str]:
    # forbid_any: text that must not appear anywhere in the answer (e.g. a corrupted digit), checked first
    bad = [w for w in check.get("forbid_any", []) if w in content]
    if bad:
        return False, f"forbidden text {bad!r}"
    kind = check["type"]
    if kind == "python_tests":
        if not EXEC_UNTRUSTED["enabled"]:
            return False, "SKIPPED: model-generated code not executed (pass --exec-untrusted on an isolated machine)"
        blocks = CODE_BLOCK.findall(content)
        code = blocks[0] if blocks else content
        return run_python_tests(code, check["function"], check["cases"])
    if kind == "final_answer":
        got = final_answer(content)
        accepted = {normalise_answer(a) for a in check["accept"]}
        # "no (counterexample: ...)" and "12:15." count; "13:15" and "none" do not.
        ok = got is not None and any(
            got == a or re.match(re.escape(a) + r"(?![\w:])", got) for a in accepted)
        return ok, f"got {got!r}"
    if kind == "contains_any":
        hits = [w for w in check["any"] if w in content]
        ratio = bengali_ratio(content) if check.get("script") == "bengali" else 1.0
        ok = len(hits) >= check.get("min", 1) and ratio >= check.get("script_ratio", 0.0)
        return ok, f"{len(hits)} hits, script ratio {ratio:.2f}"
    if kind == "tool_call":
        if not tool_calls:
            return False, "no tool call"
        call = tool_calls[0].get("function", {})
        if call.get("name") != check["name"]:
            return False, f"called {call.get('name')!r}"
        raw = call.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except ValueError:
            return False, "arguments not JSON"
        bad = [k for k, v in check["arguments"].items() if not match_argument(v, args.get(k))]
        return not bad, ("arguments ok" if not bad else f"mismatch {bad}")
    if kind == "no_tool_call":
        if tool_calls:
            return False, "unexpected tool call"
        hits = [w for w in check.get("contains_any", []) if w in content]
        return len(hits) >= check.get("min", 1), f"{len(hits)} hits"
    raise ValueError(f"Unknown check type: {kind}")


def ask(server: str, model_id: str, settings: dict, prompt: dict, timeout: float) -> tuple[str, list, dict]:
    body = {
        "model": model_id,
        "messages": [{"role": "system", "content": settings["system"]},
                     {"role": "user", "content": prompt["prompt"]}],
        "temperature": settings.get("temperature", 0.0),
        "seed": settings.get("seed", 42),
        "max_tokens": prompt.get("max_tokens", settings.get("max_tokens", 512)),
        "stream": False,
    }
    if prompt.get("tools"):
        body["tools"] = prompt["tools"]
        body["tool_choice"] = "auto"
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    message = payload["choices"][0]["message"]
    return message.get("content") or "", message.get("tool_calls") or [], payload.get("usage") or {}


def run(args: argparse.Namespace) -> int:
    data = load_prompt_set(args.prompt_set)
    rows = []
    capture = args.capture.open("a", encoding="utf-8") if getattr(args, "capture", None) else None
    with args.out.open("a", encoding="utf-8") as out:
        for prompt in data["prompts"]:
            for run_index in range(1, args.runs + 1):
                started = time.perf_counter()
                try:
                    content, tool_calls, usage = ask(args.server, args.model_id, data["settings"], prompt, args.timeout)
                except Exception as exc:  # a server error is a failed answer, not the end of the run
                    content, tool_calls, usage = f"SERVER ERROR: {exc}", [], {}
                latency = time.perf_counter() - started
                ok, note = grade(prompt["check"], content, tool_calls)
                # The server assigns a random id to every tool call; hash the call itself
                # (name + arguments) so two configurations that made the same call compare equal.
                calls = [{k: v for k, v in c.items() if k != "id"} for c in tool_calls]
                raw = content if not tool_calls else content + "\n" + json.dumps(calls, sort_keys=True)
                row = {
                    "schema": RECEIPT_SCHEMA, "label": args.label, "set_version": data["version"],
                    "id": prompt["id"], "category": prompt["category"], "run": run_index,
                    "pass": ok, "note": note, "output_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    "latency_s": round(latency, 3),
                    "completion_tokens": usage.get("completion_tokens"),
                    "output_head": raw[:160],
                    "output_tail": raw[-160:],
                }
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if capture is not None:
                    # Full text for a private training-data store; receipts keep hashes only.
                    capture.write(json.dumps({
                        "schema": "twarok.quality_capture.v1", "label": args.label, "model_id": args.model_id,
                        "set_version": data["version"], "id": prompt["id"], "category": prompt["category"],
                        "run": run_index, "system": data["settings"]["system"], "prompt": prompt["prompt"],
                        "response": content, "tool_calls": calls, "pass": ok, "note": note,
                        "completion_tokens": usage.get("completion_tokens"), "latency_s": round(latency, 3),
                        "timestamp_epoch_s": int(time.time()),
                    }, ensure_ascii=False) + "\n")
                    capture.flush()
                print(f"{'PASS' if ok else 'FAIL'} {prompt['id']:10s} run {run_index} {latency:6.2f}s  {note}")
    if capture is not None:
        capture.close()
    print_summary(rows)
    return 0


def print_summary(rows: list[dict]) -> None:
    by_category: dict[str, list[dict]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    print("\ncategory      pass/total  deterministic")
    for category, items in sorted(by_category.items()):
        passed = sum(1 for r in items if r["pass"])
        hashes: dict[str, set] = {}
        for r in items:
            hashes.setdefault(r["id"], set()).add(r["output_sha256"])
        stable = sum(1 for h in hashes.values() if len(h) == 1)
        print(f"{category:12s}  {passed:3d}/{len(items):<6d}  {stable}/{len(hashes)} prompts repeat-stable")


def load_receipts(path: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            key = (row["id"], row["run"])
            if key in rows:
                raise SystemExit(f"duplicate receipt row {key} in {path}")
            rows[key] = row
    return rows


def compare(args: argparse.Namespace) -> int:
    """Prompt-by-prompt comparison of two receipt files. Exit code is the gate:
    0 only when both files cover the same prompts and runs, every row in both
    passes (unless --allow-fail), and, with --require-hash, every answer hash
    matches. Anything missing or extra is a failure, never ignored."""
    ref = load_receipts(args.reference)
    other = load_receipts(args.other)
    problems: list[str] = []
    if not ref or not other:
        problems.append("a receipt file is empty")
    if set(ref) != set(other):
        missing = sorted(set(ref) - set(other))
        extra = sorted(set(other) - set(ref))
        problems.append(f"prompt/run sets differ: missing in other {missing[:5]}, extra in other {extra[:5]}")
    versions = {r.get("set_version") for r in list(ref.values()) + list(other.values())}
    if len(versions) > 1:
        problems.append(f"prompt set versions differ: {sorted(v for v in versions if v)}")
    keys = sorted(set(ref) & set(other))
    same = passes_ref = passes_other = 0
    print(f"{'prompt':12s} run  ref   other  hash")
    for key in keys:
        a, b = ref[key], other[key]
        match = a["output_sha256"] == b["output_sha256"]
        same += match
        passes_ref += bool(a["pass"])
        passes_other += bool(b["pass"])
        print(f"{key[0]:12s} {key[1]:3d}  {'PASS' if a['pass'] else 'FAIL'}  {'PASS' if b['pass'] else 'FAIL'}   {'same' if match else 'DIFF'}")
        if not args.allow_fail and not (a["pass"] and b["pass"]):
            problems.append(f"{key[0]} run {key[1]} fails in {'ref' if not a['pass'] else 'other'}")
        if args.require_hash and not match:
            problems.append(f"{key[0]} run {key[1]} answers differ")
    if keys:
        print(f"\n{ref[keys[0]]['label']}: {passes_ref}/{len(keys)} pass; {other[keys[0]]['label']}: "
              f"{passes_other}/{len(keys)} pass; identical answers {same}/{len(keys)}")
    if problems:
        print(f"\nGATE FAIL ({len(problems)}):", file=sys.stderr)
        for line in problems[:20]:
            print("  " + line, file=sys.stderr)
        return 1
    print("\nGATE PASS")
    return 0


def main() -> int:
    # Windows consoles default to a legacy code page; the Bengali prompts and
    # answers must print without aborting the run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run", help="Ask every prompt and grade the answers")
    runner.add_argument("--server", required=True, help="Base URL of an OpenAI-compatible server")
    runner.add_argument("--model-id", required=True)
    runner.add_argument("--label", required=True, help="Configuration name recorded in each receipt row")
    runner.add_argument("--prompt-set", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True, help="JSONL receipts (appended)")
    runner.add_argument("--runs", type=int, default=1)
    runner.add_argument("--timeout", type=float, default=300.0)
    runner.add_argument("--capture", type=Path,
                        help="also append the full prompt and response of every run to this private JSONL (not a receipt)")
    runner.add_argument("--exec-untrusted", action="store_true",
                        help="execute model-generated Python for code prompts (NOT sandboxed; isolated machine only)")
    comparer = sub.add_parser("compare", help="Compare two receipt files prompt by prompt")
    comparer.add_argument("reference", type=Path)
    comparer.add_argument("other", type=Path)
    comparer.add_argument("--allow-fail", action="store_true", help="report failures without failing the gate")
    comparer.add_argument("--require-hash", action="store_true", help="also require identical answer hashes (parity gate)")
    args = parser.parse_args()
    if args.command == "run":
        EXEC_UNTRUSTED["enabled"] = bool(args.exec_untrusted)
        return run(args)
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
