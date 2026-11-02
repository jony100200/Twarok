#!/usr/bin/env python3
"""Reject machine-local files and personal paths from tracked Twarok sources."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

PRIVATE_NAMES = frozenset({
    ".env", "settings.local.json", "local_settings.py", "credentials.json",
    "secrets.json", "id_rsa", "id_ed25519", "known_hosts", ".netrc",
    ".npmrc", ".pypirc", "cookies.txt", "token.json", "tokens.json",
})
PRIVATE_DIRS = frozenset({
    ".ssh", ".aws", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".idea", ".vscode", ".cache",
})
PRIVATE_SUFFIXES = (".pem", ".p12", ".pfx", ".jks", ".keystore")
PUBLIC_GUIDES = ("README.md", "engine/README.md")
# Exact pinned public npm configuration (no registry URL or credentials).
# All other .npmrc files remain forbidden.
PINNED_NATIVE_NPMRC = "engine/native/tools/ui/.npmrc"
PINNED_NATIVE_NPMRC_SHA = "0a690322a452d2da8990615bc9823cda6cd055c9"
WINDOWS_ABSOLUTE = re.compile(r"(?<![a-zA-Z0-9_])[a-zA-Z]:[\\/]")
HOME_ABSOLUTE = re.compile(r"(?<![\w/])/(?:home|Users)/[^\s/<>]+")
PRIVATE_LAN = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"
)


def private_path(path: str) -> bool:
    """Report repository-relative tracked paths that should never be published."""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if not parts or any(p in ("..", "") for p in parts):
        return True
    names = tuple(part.lower() for part in parts)
    base = names[-1]
    if any(part in PRIVATE_DIRS for part in names[:-1]):
        return True
    if base in PRIVATE_NAMES or base.endswith(PRIVATE_SUFFIXES):
        return True
    if base.startswith(".env.") and base not in (".env.example", ".env.sample"):
        return True
    if base in ("settings.local.yaml", "settings.local.yml", "settings.local.toml"):
        return True
    return False


def guide_findings(text: str) -> list[str]:
    """Return rule names only, never raw private values."""
    return [name for name, pattern in (
        ("windows_absolute_path", WINDOWS_ABSOLUTE),
        ("user_home_path", HOME_ABSOLUTE),
        ("private_lan_address", PRIVATE_LAN),
    ) if pattern.search(text)]


def approved_native_npmrc(root: Path, path: str) -> bool:
    if path != PINNED_NATIVE_NPMRC:
        return False
    try:
        content = (root / path).read_bytes()
    except OSError:
        return False
    for payload in (content, content.replace(b"\r\n", b"\n")):
        digest = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        if digest == PINNED_NATIVE_NPMRC_SHA:
            return True
    return False


def tracked_paths(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return [raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw]


def verify(root: Path = ROOT) -> list[str]:
    failures = [
        f"tracked_private_path:{path}" for path in tracked_paths(root)
        if private_path(path) and not approved_native_npmrc(root, path)
    ]
    for rel in PUBLIC_GUIDES:
        guide = root / rel
        if guide.is_file():
            for rule in guide_findings(guide.read_text(encoding="utf-8")):
                failures.append(f"public_guide:{rel}:{rule}")
    return failures


if __name__ == "__main__":
    try:
        errors = verify()
        if errors:
            print("Repository privacy gate FAILED (file/rule identifiers only):", file=sys.stderr)
            for item in errors:
                print(item, file=sys.stderr)
            raise SystemExit(1)
        print("Repository privacy gate PASS: tracked paths and public guide patterns verified")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Repository privacy gate could not run: {type(error).__name__}", file=sys.stderr)
        raise SystemExit(2) from error
