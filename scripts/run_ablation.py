"""Run ablation experiments: manifest subprocesses or bootstrap metric comparison (spec Part 24 §9)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from trc_topogen.evaluation.ablation_runner import AblationRunner
from trc_topogen.utils.script_helpers import bootstrap_run


def _run_manifest(manifest_path: Path, logger) -> int:
    cfg = OmegaConf.load(manifest_path)
    experiment = str(cfg.get("experiment", os.environ.get("TRC_TOPOGEN_EXPERIMENT", "")))
    if not experiment:
        logger.error("Manifest must set ``experiment`` (e.g. mvp_top1) or export TRC_TOPOGEN_EXPERIMENT.")
        return 1
    steps = cfg.get("steps")
    if not steps:
        logger.error("Manifest must contain a non-empty ``steps`` list.")
        return 1
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["TRC_TOPOGEN_EXPERIMENT"] = experiment
    env.setdefault("PYTHONPATH", str(root / "src"))
    failures = 0
    for step in steps:
        script = str(step.get("script") if not isinstance(step, str) else step).strip()
        if not script.endswith(".py"):
            script = f"{script}.py"
        script_path = root / "scripts" / Path(script).name
        if not script_path.exists():
            logger.error("Script not found: %s", script_path)
            failures += 1
            continue
        logger.info("Running %s with TRC_TOPOGEN_EXPERIMENT=%s", script_path.name, experiment)
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(root),
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            logger.error("Step failed (exit %d): %s", proc.returncode, script_path.name)
            failures += 1
    return 1 if failures else 0


def _run_bootstrap_compare(
    base_csv: Path,
    ablation_csv: Path,
    column: str,
    n_bootstrap: int,
    alpha: float,
    logger,
    out_json: Path | None,
) -> int:
    if not base_csv.exists() or not ablation_csv.exists():
        logger.error("CSV path missing: base=%s ablation=%s", base_csv, ablation_csv)
        return 1
    base_df = pd.read_csv(base_csv)
    abl_df = pd.read_csv(ablation_csv)
    if column not in base_df.columns or column not in abl_df.columns:
        logger.error("Metric column %r must exist in both CSVs. Base columns=%s Ablation columns=%s", column, list(base_df.columns), list(abl_df.columns))
        return 1
    a = base_df[column].dropna().astype(float).to_numpy()
    b = abl_df[column].dropna().astype(float).to_numpy()
    if a.size == 0 or b.size == 0:
        logger.error("No non-null scores for bootstrap in column %r.", column)
        return 1
    stats = AblationRunner.bootstrap_metric_difference(a, b, n_bootstrap=n_bootstrap, alpha=alpha)
    logger.info(
        "ablation_bootstrap column=%s n_base=%d n_ablation=%d difference_mean=%.6f ci=[%.6f,%.6f] p=%.6f significant=%s",
        column,
        int(a.size),
        int(b.size),
        stats["difference_mean"],
        stats["ci_lower"],
        stats["ci_upper"],
        stats["p_value"],
        stats["significant_p_lt_0_05"],
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({**stats, "column": column, "n_base": int(a.size), "n_ablation": int(b.size)}, indent=2), encoding="utf-8")
        logger.info("Wrote bootstrap summary to %s", out_json)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRC-TopoGen ablations (manifest) or bootstrap comparison.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="YAML file with ``experiment`` and ``steps`` (list of script names under scripts/).",
    )
    parser.add_argument(
        "--bootstrap-compare",
        nargs=2,
        metavar=("BASE_CSV", "ABLATION_CSV"),
        default=None,
        help="Compare a metric column between two CSVs with 1000-sample bootstrap CI (spec Part 24 §9).",
    )
    parser.add_argument("--metric-column", default="primary_metric", help="Numeric column name present in both CSVs.")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-alpha", type=float, default=0.05)
    parser.add_argument(
        "--bootstrap-out-json",
        type=Path,
        default=None,
        help="Optional path to write bootstrap statistics JSON.",
    )
    args, _unknown = parser.parse_known_args()

    _, _, logger = bootstrap_run("run_ablation")

    if args.bootstrap_compare is not None:
        base_p, abl_p = (Path(args.bootstrap_compare[0]), Path(args.bootstrap_compare[1]))
        code = _run_bootstrap_compare(
            base_p,
            abl_p,
            str(args.metric_column),
            int(args.bootstrap_samples),
            float(args.bootstrap_alpha),
            logger,
            args.bootstrap_out_json,
        )
        sys.exit(code)

    if args.manifest is not None:
        if not args.manifest.exists():
            logger.error("Manifest not found: %s", args.manifest)
            sys.exit(1)
        code = _run_manifest(args.manifest, logger)
        sys.exit(code)

    logger.error(
        "Provide --manifest PATH.yaml or --bootstrap-compare base.csv ablation.csv [--metric-column NAME].\n"
        "  python scripts/run_ablation.py --manifest configs/ablation_manifest.example.yaml\n"
        "  python scripts/run_ablation.py --bootstrap-compare base.csv ablation.csv --metric-column val_auroc"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
