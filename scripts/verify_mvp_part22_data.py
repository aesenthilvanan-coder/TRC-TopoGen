"""Part 22 on-disk acceptance: TOP1 actives, activity/bias AUROC artifacts, RL reward, candidates, optional docking/rank.

Run from ``trc_topogen`` root after training + generation (and optionally docking/ranking)::

    export PYTHONPATH=src
    export TRC_TOPOGEN_EXPERIMENT=mvp_top1
    python scripts/verify_mvp_part22_data.py
    python scripts/verify_mvp_part22_data.py --require-docked --require-ranked
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from trc_topogen.utils.config import load_config
from trc_topogen.utils.mvp_post_checks import run_mvp_post_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Part 22 MVP data + generation gates (TOP1 / AUROC / RL / SMILES).")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Merge configs/experiment/<name>.yaml (defaults to $TRC_TOPOGEN_EXPERIMENT).",
    )
    parser.add_argument("--base-only", action="store_true", help="Load base configs only (no experiment merge).")
    parser.add_argument("--mvp-min-unique-valid", type=int, default=100)
    parser.add_argument("--rl-reward-mode", choices=("last", "best"), default="last")
    parser.add_argument("--min-top1-actives", type=int, default=500)
    parser.add_argument("--min-activity-auroc", type=float, default=0.70)
    parser.add_argument("--min-bias-proxy-auroc", type=float, default=0.60)
    parser.add_argument("--require-docked", action="store_true", help="Require docked_candidates.parquet pass rate.")
    parser.add_argument("--min-dock-success-rate", type=float, default=0.25)
    parser.add_argument("--require-ranked", action="store_true", help="Require non-empty ranked_candidates.parquet.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.base_only:
        exp = None
    else:
        raw = args.experiment or os.environ.get("TRC_TOPOGEN_EXPERIMENT")
        exp = str(raw).strip() if raw else None
        exp = exp or None
    try:
        config = load_config(experiment=exp) if exp else load_config()
    except Exception as exc:
        print(f"FAIL: config load: {exc}", file=sys.stderr)
        return 2
    if exp:
        print(f"INFO: merged experiment config: {exp}")

    return run_mvp_post_checks(
        root,
        min_unique_valid=int(args.mvp_min_unique_valid),
        rl_mode=str(args.rl_reward_mode),
        full_part22_data=True,
        config=config,
        min_top1_actives=int(args.min_top1_actives),
        min_activity_auroc=float(args.min_activity_auroc),
        min_bias_proxy_auroc=float(args.min_bias_proxy_auroc),
        require_docked_parquet=bool(args.require_docked),
        min_dock_success_rate=float(args.min_dock_success_rate),
        require_ranked_parquet=bool(args.require_ranked),
    )


if __name__ == "__main__":
    sys.exit(main())
