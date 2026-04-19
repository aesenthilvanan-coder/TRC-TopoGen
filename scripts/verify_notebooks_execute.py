"""Execute spec notebooks end-to-end (nbconvert). Fails if Jupyter is missing and --strict is set.

Usage::

    export PYTHONPATH=src
    python scripts/verify_notebooks_execute.py
    python scripts/verify_notebooks_execute.py --strict
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from trc_topogen.utils.engineering_spec_audit import SPEC_NOTEBOOKS


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute engineering-spec notebooks via nbconvert.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if jupyter is not installed.")
    parser.add_argument("--timeout", type=int, default=300, help="ExecutePreprocessor.timeout (seconds).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if shutil.which("jupyter") is None:
        msg = "jupyter executable not found; install notebook stack or use conda env."
        if args.strict:
            print(f"FAIL: {msg}", file=sys.stderr)
            return 1
        print(f"WARN: {msg}", file=sys.stderr)
        return 0

    out_dir = root / "outputs" / "notebook_execute_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for rel in SPEC_NOTEBOOKS:
        nb = root / rel
        if not nb.is_file():
            print(f"FAIL: missing {rel}", file=sys.stderr)
            failures += 1
            continue
        print(f"==> executing {rel}")
        proc = subprocess.run(
            [
                "jupyter",
                "nbconvert",
                "--execute",
                "--to",
                "html",
                f"--ExecutePreprocessor.timeout={int(args.timeout)}",
                "--output-dir",
                str(out_dir),
                str(nb),
            ],
            cwd=str(root),
            check=False,
        )
        if proc.returncode != 0:
            print(f"FAIL: {rel} exit {proc.returncode}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
