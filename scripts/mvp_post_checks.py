"""Part 22 MVP post-checks (RL reward trend + unique valid SMILES count).

Run from ``trc_topogen`` root after ``run_rl_optimization`` and ``generate_candidates``::

    export PYTHONPATH=src
    python scripts/mvp_post_checks.py
    python scripts/mvp_post_checks.py --full-part22
    python scripts/mvp_post_checks.py --rl-reward-mode best --mvp-min-unique-valid 100

``--full-part22`` requires ``TRC_TOPOGEN_EXPERIMENT`` (or ``--experiment``) and on-disk training/metrics
artifacts; see also ``scripts/verify_mvp_part22_data.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from trc_topogen.utils.config import load_config
from trc_topogen.utils.mvp_post_checks import run_mvp_post_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Part 22 MVP post-checks (requires prior pipeline outputs).")
    parser.add_argument(
        "--mvp-min-unique-valid",
        type=int,
        default=100,
        help="Minimum unique valid SMILES (Part 22 step 9).",
    )
    parser.add_argument(
        "--rl-reward-mode",
        choices=("last", "best"),
        default="last",
        help="Compare final mean reward (last) or peak (best) to iteration 1.",
    )
    parser.add_argument(
        "--full-part22",
        action="store_true",
        help="Also enforce TOP1 actives, activity/bias AUROC (requires TRC_TOPOGEN_EXPERIMENT or --experiment).",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Config experiment name (overrides TRC_TOPOGEN_EXPERIMENT for merged config).",
    )
    parser.add_argument("--base-only", action="store_true", help="Do not merge experiment YAML when loading config.")
    parser.add_argument("--min-top1-actives", type=int, default=500)
    parser.add_argument("--min-activity-auroc", type=float, default=0.70)
    parser.add_argument("--min-bias-proxy-auroc", type=float, default=0.60)
    parser.add_argument("--require-docked", action="store_true")
    parser.add_argument("--min-dock-success-rate", type=float, default=0.25)
    parser.add_argument("--require-ranked", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.base_only:
        exp = None
    else:
        raw = args.experiment or os.environ.get("TRC_TOPOGEN_EXPERIMENT")
        exp = str(raw).strip() if raw else None
        exp = exp or None
    config = None
    if args.full_part22:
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
        full_part22_data=bool(args.full_part22),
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
