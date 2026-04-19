"""CLI smoke tests for verify_platform_spec."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_verify_platform_spec_base_only_exits_zero() -> None:
    env = os.environ.copy()
    env.pop("TRC_TOPOGEN_EXPERIMENT", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_platform_spec.py"), "--base-only"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_verify_platform_spec_merged_via_trc_env_var() -> None:
    env = os.environ.copy()
    env["TRC_TOPOGEN_EXPERIMENT"] = "mvp_top1"
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_platform_spec.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "merged experiment config: mvp_top1" in proc.stdout


def test_verify_platform_spec_mvp_top1_merged() -> None:
    env = os.environ.copy()
    env.pop("TRC_TOPOGEN_EXPERIMENT", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_platform_spec.py"), "--experiment", "mvp_top1"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "merged experiment config: mvp_top1" in proc.stdout
