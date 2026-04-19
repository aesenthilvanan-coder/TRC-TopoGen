#!/usr/bin/env python3
"""Scan repository text files for obvious secret-like strings (CI / pre-push guard).

Uses ``git ls-files`` when inside a git work tree; otherwise walks the project root
with the same ignore rules as typical local development (outputs, venv, egg-info).
Exits with code 1 if any pattern matches.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Extensions to scan (skip large binaries and checkpoints).
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ipynb",
    ".sh",
    ".txt",
    ".cfg",
    ".ini",
    ".in",
    ".rst",
}

IGNORE_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "htmlcov",
    "build",
    "dist",
    "wandb",
    "runs",
    "outputs",
    "artifacts",
    "node_modules",
}

PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[a-zA-Z0-9]{24,}"), "OpenAI-style API key token"),
    (re.compile(r"ghp_[a-zA-Z0-9]{36,}"), "GitHub personal access token"),
    (re.compile(r"gho_[a-zA-Z0-9]{36,}"), "GitHub OAuth token"),
    (re.compile(r"github_pat_[a-zA-Z0-9_]{20,}"), "GitHub fine-grained PAT"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(r"xox[baprs]-[a-zA-Z0-9-]{10,}"), "Slack token"),
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*=\s*['\"][^'\"]{12,}['\"]"), "assignment of a long secret-like string"),
]


def _git_tracked_files(root: Path) -> list[Path] | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"],
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    rels = [p.decode("utf-8", errors="replace") for p in out.split(b"\0") if p]
    return [root / r for r in rels]


def _walk_files(root: Path) -> list[Path]:
    paths: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in IGNORE_DIR_NAMES for part in p.parts):
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pt", ".pth", ".ckpt", ".parquet", ".feather", ".zip", ".gz"}:
            continue
        if p.suffix.lower() in TEXT_SUFFIXES or p.name in {".env", "Dockerfile"}:
            paths.append(p)
    return paths


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    files = _git_tracked_files(root)
    if files is None:
        files = _walk_files(root)
    hits: list[str] = []
    for path in sorted(files):
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf not in TEXT_SUFFIXES and path.name not in {".env", "Dockerfile"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for pat, label in PATTERNS:
            if pat.search(text):
                hits.append(f"{path.relative_to(root)}: matched {label}")
                break
    if hits:
        print("audit_secret_patterns: possible secrets or high-risk literals:\n", file=sys.stderr)
        for h in hits:
            print(h, file=sys.stderr)
        return 1
    print("audit_secret_patterns: no blocked patterns found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
