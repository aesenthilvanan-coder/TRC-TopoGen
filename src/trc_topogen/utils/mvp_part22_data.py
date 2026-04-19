"""On-disk Part 22 MVP gates (TOP1 actives, predictor metrics, docking/ranking smoke).

Use after training / generation / optional docking. Complements :mod:`trc_topogen.utils.mvp_post_checks`
(RL reward + unique valid SMILES).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd


def _latest_activity_metrics(root: Path) -> Path | None:
    base = root / "outputs" / "activity_predictor"
    flat = base / "activity_predictor_best.metrics.json"
    if flat.is_file():
        return flat
    if not base.is_dir():
        return None
    matches = sorted(base.rglob("activity_predictor_best.metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def check_top1_training_actives(root: Path, *, min_actives: int = 500) -> tuple[bool, str]:
    """Part 22 step 1: TOP1 training actives must meet minimum count."""
    train_p = root / "data/processed/compounds/train.parquet"
    if not train_p.is_file():
        return False, f"Missing {train_p}"
    df = pd.read_parquet(train_p)
    if "target_name" not in df.columns or "activity_class" not in df.columns:
        return False, "train.parquet missing target_name or activity_class"
    top1 = df[df["target_name"].astype(str).str.upper() == "TOP1"]
    n = int((top1["activity_class"] == 1).sum())
    if n < min_actives:
        return False, f"TOP1 training actives={n} < required {min_actives}"
    return True, f"TOP1 training actives={n} (required>={min_actives})"


def check_activity_val_auroc_disk(root: Path, *, min_auroc: float = 0.70) -> tuple[bool, str]:
    """TOP1 classification MVP: best val AUROC from saved activity metrics JSON."""
    p = _latest_activity_metrics(root)
    if p is None:
        return False, "no outputs/**/activity_predictor_best.metrics.json found"
    data = json.loads(p.read_text(encoding="utf-8"))
    val = data.get("val") or {}
    auc = val.get("compute_auroc")
    if auc is None:
        return False, f"activity metrics at {p} missing val.compute_auroc"
    aucf = float(auc)
    if aucf < float(min_auroc):
        return False, f"activity val AUROC={aucf:.4f} < required {min_auroc}"
    return True, f"activity val AUROC={aucf:.4f} (required>={min_auroc}) from {p.relative_to(root)}"


def check_bias_proxy_auroc_disk(root: Path, *, min_auroc: float = 0.60) -> tuple[bool, str]:
    """TOP1 MVP: bias proxy AUROC from ``outputs/bias_predictor/bias_val_metrics.json`` (written by train_bias_predictor)."""
    p = root / "outputs" / "bias_predictor" / "bias_val_metrics.json"
    if not p.is_file():
        return False, f"missing {p} (re-run train_bias_predictor.py after upgrade)"
    data = json.loads(p.read_text(encoding="utf-8"))
    bpa = data.get("bias_proxy_auroc")
    if bpa is None:
        return False, f"{p} missing bias_proxy_auroc (degenerate val labels?)"
    v = float(bpa)
    if v < float(min_auroc):
        return False, f"bias_proxy_auroc={v:.4f} < required {min_auroc}"
    return True, f"bias_proxy_auroc={v:.4f} (required>={min_auroc})"


def check_docked_success_rate(
    root: Path,
    *,
    min_rate: float = 0.25,
    parquet_rel: str = "data/processed/candidates/docked_candidates.parquet",
) -> tuple[bool, str]:
    """If docking output exists, require a minimum successful pose fraction."""
    p = root / parquet_rel
    if not p.is_file():
        return True, f"docking check skipped (no {parquet_rel})"
    df = pd.read_parquet(p)
    if "dock_success" not in df.columns:
        return True, "docked_candidates.parquet has no dock_success column; skip rate check"
    rate = float(df["dock_success"].astype(bool).mean())
    if rate < float(min_rate):
        return False, f"dock_success rate={rate:.3f} < required {min_rate}"
    return True, f"dock_success rate={rate:.3f} (required>={min_rate})"


def check_ranked_candidates_nonempty(root: Path) -> tuple[bool, str]:
    """Ranking step produced a non-empty table."""
    p = root / "data/processed/candidates/ranked_candidates.parquet"
    if not p.is_file():
        return True, "ranking check skipped (no ranked_candidates.parquet)"
    df = pd.read_parquet(p)
    if df.empty:
        return False, "ranked_candidates.parquet is empty"
    return True, f"ranked_candidates rows={len(df)}"


def run_mvp_part22_data_gates(
    root: Path,
    config: object,
    *,
    min_top1_actives: int = 500,
    min_activity_auroc: float = 0.70,
    min_bias_proxy_auroc: float = 0.60,
    require_docked_parquet: bool = False,
    min_dock_success_rate: float = 0.25,
    require_ranked: bool = False,
    print_fn=print,
    err_print=print,
) -> int:
    """Return 0 if all applicable Part 22 data gates pass."""
    code = 0
    exp = getattr(config, "experiment", None)
    target = getattr(exp, "target", None) if exp is not None else None
    target_s = str(target).upper() if target is not None else ""

    if target_s == "TOP1":
        ok, msg = check_top1_training_actives(root, min_actives=min_top1_actives)
        print_fn(f"part22_data top1_actives: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1

        task = str(config.model.activity_predictor.task)
        if task == "classification":
            ok, msg = check_activity_val_auroc_disk(root, min_auroc=min_activity_auroc)
            print_fn(f"part22_data activity_auroc: {msg}")
            if not ok:
                err_print(f"FAIL: {msg}", file=sys.stderr)
                code = 1

        ok, msg = check_bias_proxy_auroc_disk(root, min_auroc=min_bias_proxy_auroc)
        print_fn(f"part22_data bias_proxy_auroc: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1
    else:
        print_fn(f"part22_data: experiment.target={target!r} is not TOP1; skipping TOP1 actives / AUROC / bias gates")

    if require_docked_parquet:
        ok, msg = check_docked_success_rate(root, min_rate=min_dock_success_rate)
        print_fn(f"part22_data docking: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1

    if require_ranked:
        ok, msg = check_ranked_candidates_nonempty(root)
        print_fn(f"part22_data ranking: {msg}")
        if not ok:
            err_print(f"FAIL: {msg}", file=sys.stderr)
            code = 1

    return code
