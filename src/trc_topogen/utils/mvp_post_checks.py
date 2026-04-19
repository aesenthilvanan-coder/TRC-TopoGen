"""Post-run MVP acceptance helpers (engineering spec Part 22 steps 8–9)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from trc_topogen.chemistry.validity import is_valid_smiles


def latest_rl_reward_csv(root: Path) -> Path | None:
    """Newest ``outputs/rl_optimization/*/reward_history.csv``, or flat file if present."""
    base = root / "outputs" / "rl_optimization"
    if not base.is_dir():
        return None
    candidates = list(base.glob("*/reward_history.csv"))
    if not candidates:
        flat = base / "reward_history.csv"
        return flat if flat.is_file() else None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def resolve_candidates_parquet(root: Path) -> Path | None:
    """Prefer filtered pipeline output paths used after generation."""
    for rel in (
        "data/processed/candidates/generated_candidates.parquet",
        "data/processed/candidates/rl_candidates.parquet",
    ):
        p = root / rel
        if p.is_file():
            return p
    return None


def run_mvp_post_checks(
    root: Path,
    *,
    min_unique_valid: int = 100,
    rl_mode: str = "last",
    full_part22_data: bool = False,
    config: Any | None = None,
    min_top1_actives: int = 500,
    min_activity_auroc: float = 0.70,
    min_bias_proxy_auroc: float = 0.60,
    require_docked_parquet: bool = False,
    min_dock_success_rate: float = 0.25,
    require_ranked_parquet: bool = False,
    print_fn=print,
    err_print=print,
) -> int:
    """Run Part 22 post-checks; return 0 if all pass, else 1.

    Set ``full_part22_data=True`` and pass merged ``config`` to also enforce TOP1 actives,
    activity val AUROC, bias proxy AUROC (from on-disk artifacts), and optional docking/ranking gates.
    """
    code = 0
    if full_part22_data and config is not None:
        from trc_topogen.utils.mvp_part22_data import run_mvp_part22_data_gates

        dc = run_mvp_part22_data_gates(
            root,
            config,
            min_top1_actives=min_top1_actives,
            min_activity_auroc=min_activity_auroc,
            min_bias_proxy_auroc=min_bias_proxy_auroc,
            require_docked_parquet=require_docked_parquet,
            min_dock_success_rate=min_dock_success_rate,
            require_ranked=require_ranked_parquet,
            print_fn=print_fn,
            err_print=err_print,
        )
        if dc != 0:
            code = 1
    elif full_part22_data and config is None:
        err_print("FAIL: full_part22_data requires config (load_config(experiment=...))", file=sys.stderr)
        code = 1
    hist = latest_rl_reward_csv(root)
    if hist is None:
        err_print("WARN: no RL reward_history.csv under outputs/rl_optimization/", file=sys.stderr)
        code = 1
    else:
        ok, msg = check_rl_mean_reward_improved(hist, mode=rl_mode)
        print_fn(f"post_check rl_reward: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1
    gen = resolve_candidates_parquet(root)
    if gen is None:
        err_print(
            "WARN: no generated_candidates.parquet or rl_candidates.parquet under data/processed/candidates/",
            file=sys.stderr,
        )
        code = 1
    else:
        ok, msg = check_unique_valid_smiles(gen, min_unique_valid=min_unique_valid)
        print_fn(f"post_check candidates: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1
    return code


def check_rl_mean_reward_improved(
    history_csv: Path,
    *,
    mode: str = "last",
) -> tuple[bool, str]:
    """Part 22 step 8: mean total reward should exceed iteration 1 (``last``) or any peak (``best``)."""
    if not history_csv.is_file():
        return False, f"RL reward history not found: {history_csv}"
    df = pd.read_csv(history_csv)
    if "reward_mean" not in df.columns or df.empty:
        return False, "reward_history.csv missing reward_mean column or is empty"
    first = float(df["reward_mean"].iloc[0])
    last = float(df["reward_mean"].iloc[-1])
    best = float(df["reward_mean"].max())
    mode = str(mode).lower()
    if mode == "best":
        if best <= first:
            return False, f"best mean reward did not exceed iteration 1 (first={first:.6f} best={best:.6f})"
    else:
        if last <= first:
            return False, f"final mean reward did not exceed iteration 1 (first={first:.6f} last={last:.6f})"
    return True, f"reward_mean first={first:.6f} last={last:.6f} max={best:.6f} (mode={mode})"


def check_unique_valid_smiles(
    parquet_path: Path,
    *,
    min_unique_valid: int = 100,
) -> tuple[bool, str]:
    """Part 22 step 9: at least ``min_unique_valid`` unique valid molecules from generation."""
    if not parquet_path.is_file():
        return False, f"candidates parquet not found: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    if "smiles" not in df.columns:
        return False, "parquet missing smiles column"
    smiles = df["smiles"].astype(str).tolist()
    uniq = sorted(set(smiles))
    valid = [s for s in uniq if is_valid_smiles(s)]
    n = len(valid)
    if n < min_unique_valid:
        return False, f"unique valid SMILES={n} < required {min_unique_valid}"
    return True, f"unique_valid_smiles={n} (required>={min_unique_valid})"
