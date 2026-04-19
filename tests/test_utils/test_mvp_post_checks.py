"""MVP post-check helpers (Part 22)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trc_topogen.utils.mvp_post_checks import (
    check_rl_mean_reward_improved,
    check_unique_valid_smiles,
    latest_rl_reward_csv,
    resolve_candidates_parquet,
    run_mvp_post_checks,
)


def test_check_rl_last_mode(tmp_path: Path) -> None:
    p = tmp_path / "reward_history.csv"
    pd.DataFrame({"reward_mean": [0.1, 0.2, 0.15]}).to_csv(p, index=False)
    ok, msg = check_rl_mean_reward_improved(p, mode="last")
    assert ok, msg
    assert "last=" in msg


def test_check_rl_last_mode_fails(tmp_path: Path) -> None:
    p = tmp_path / "reward_history.csv"
    pd.DataFrame({"reward_mean": [0.5, 0.4, 0.3]}).to_csv(p, index=False)
    ok, msg = check_rl_mean_reward_improved(p, mode="last")
    assert not ok


def test_check_rl_best_mode(tmp_path: Path) -> None:
    p = tmp_path / "reward_history.csv"
    pd.DataFrame({"reward_mean": [0.1, 0.5, 0.2]}).to_csv(p, index=False)
    ok, msg = check_rl_mean_reward_improved(p, mode="best")
    assert ok, msg


def test_check_unique_valid_smiles(tmp_path: Path) -> None:
    p = tmp_path / "c.parquet"
    smiles = ["CCO"] * 50 + ["CCN"] * 50 + ["C1CC"] * 10
    pd.DataFrame({"smiles": smiles}).to_parquet(p, index=False)
    ok, msg = check_unique_valid_smiles(p, min_unique_valid=2)
    assert ok, msg


def test_latest_rl_reward_csv_prefers_newest(tmp_path: Path) -> None:
    import os

    root = tmp_path
    old = root / "outputs" / "rl_optimization" / "run_a"
    new = root / "outputs" / "rl_optimization" / "run_b"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    p_old = old / "reward_history.csv"
    p_new = new / "reward_history.csv"
    pd.DataFrame({"reward_mean": [0.1, 0.2]}).to_csv(p_old, index=False)
    pd.DataFrame({"reward_mean": [0.1, 0.3]}).to_csv(p_new, index=False)
    os.utime(p_old, (100, 100))
    os.utime(p_new, (200, 200))
    found = latest_rl_reward_csv(root)
    assert found is not None
    assert found.parent.name == "run_b"


def test_resolve_candidates_parquet(tmp_path: Path) -> None:
    root = tmp_path
    gen = root / "data" / "processed" / "candidates"
    gen.mkdir(parents=True)
    p = gen / "generated_candidates.parquet"
    pd.DataFrame({"smiles": ["CCO"] * 120}).to_parquet(p, index=False)
    assert resolve_candidates_parquet(root) == p


def test_run_mvp_post_checks_passes(tmp_path: Path) -> None:
    root = tmp_path
    rl = root / "outputs" / "rl_optimization" / "x"
    rl.mkdir(parents=True)
    pd.DataFrame({"reward_mean": [0.1, 0.2, 0.25]}).to_csv(rl / "reward_history.csv", index=False)
    cand = root / "data" / "processed" / "candidates"
    cand.mkdir(parents=True)
    smiles = ["C" * (4 + (i % 20)) for i in range(150)]
    pd.DataFrame({"smiles": smiles}).to_parquet(cand / "generated_candidates.parquet", index=False)
    assert run_mvp_post_checks(root, min_unique_valid=10, rl_mode="last") == 0
