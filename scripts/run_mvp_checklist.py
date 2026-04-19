"""Run or dry-run the Part 22 MVP pipeline sequence (engineering spec).

Usage (from ``trc_topogen`` root)::

    export TRC_TOPOGEN_EXPERIMENT=mvp_top1
    python scripts/run_mvp_checklist.py --dry-run
    python scripts/run_mvp_checklist.py
    python scripts/run_mvp_checklist.py --post-checks
    python scripts/run_mvp_checklist.py --continue-on-failure

Step 0 runs ``verify_platform_spec.py`` (passes ``--experiment`` when ``TRC_TOPOGEN_EXPERIMENT`` is set).
Optional ``--post-checks`` enforces Part 22 RL reward and candidate counts; add ``--full-part22`` for TOP1/AUROC gates.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trc_topogen.utils.config import load_config
from trc_topogen.utils.mvp_post_checks import run_mvp_post_checks


@dataclass(frozen=True)
class MVPStep:
    name: str
    script: str
    prereqs: tuple[str, ...] = ()


MVP_STEPS: tuple[MVPStep, ...] = (
    MVPStep("0_verify_spec", "verify_platform_spec.py", ()),
    MVPStep("1_build_compound_dataset", "build_compound_dataset.py", ()),
    MVPStep("2_preprocess_genomics", "preprocess_genomics.py", ("data/processed/compounds/train.parquet",)),
    MVPStep("3_build_trc_scores", "build_trc_scores.py", ("data/processed/genomic_windows/windows.parquet",)),
    MVPStep("4_train_activity_predictor", "train_activity_predictor.py", ("data/processed/compounds/train.parquet",)),
    MVPStep("5_train_bias_predictor", "train_bias_predictor.py", ("data/processed/trc_scores/bias_pairs_train.parquet",)),
    MVPStep("6_train_toxicity_predictor", "train_toxicity_predictor.py", ("data/processed/compounds/train.parquet",)),
    MVPStep("7_train_trap_predictor", "train_trap_predictor.py", ("data/processed/compounds/train.parquet",)),
    MVPStep("8_pretrain_generator", "pretrain_generator.py", ("data/processed/compounds/train.parquet",)),
    MVPStep("9_finetune_generator", "finetune_generator.py", ("data/processed/models/generator_pretrained.pt",)),
    MVPStep("10_run_rl_optimization", "run_rl_optimization.py", ("data/processed/models/generator_finetuned.pt",)),
    MVPStep("11_generate_candidates", "generate_candidates.py", ("data/processed/models/generator_finetuned.pt",)),
    MVPStep("12_filter_candidates", "filter_candidates.py", ()),
    MVPStep("13_rank_candidates", "rank_candidates.py", ("data/processed/candidates/filtered_candidates.parquet",)),
    MVPStep("14_export_dossier", "export_dossier.py", ("data/processed/candidates/ranked_candidates.parquet",)),
)


def _check_prereqs(root: Path, rels: tuple[str, ...]) -> list[str]:
    return [r for r in rels if not (root / r).exists()]


def _mvp_data_warnings(root: Path, strict: bool) -> list[str]:
    out: list[str] = []
    train_p = root / "data/processed/compounds/train.parquet"
    if train_p.exists():
        try:
            train = pd.read_parquet(train_p)
            if "target_name" in train.columns and "activity_class" in train.columns:
                top1 = train[train["target_name"].astype(str).str.upper() == "TOP1"]
                n_act = int((top1["activity_class"] == 1).sum())
                if n_act < 500:
                    msg = f"MVP Part 22: TOP1 training actives={n_act} (<500). Use full ChEMBL extract or relax for dev."
                    out.append(msg)
                    if strict:
                        print(f"FAIL(strict): {msg}", file=sys.stderr)
                        sys.exit(4)
        except Exception as exc:
            out.append(f"Could not count TOP1 actives: {exc}")
    return out


def _run_step(root: Path, step: MVPStep, env: dict[str, str], dry_run: bool) -> int:
    path = root / "scripts" / step.script
    if step.script == "verify_platform_spec.py":
        cmd = [sys.executable, str(path)]
        exp = os.environ.get("TRC_TOPOGEN_EXPERIMENT")
        if exp and str(exp).strip():
            cmd.extend(["--experiment", str(exp).strip()])
        if dry_run:
            print(f"DRY-RUN: {' '.join(cmd)}")
            return 0
        proc = subprocess.run(cmd, cwd=str(root), env=env, check=False)
        return int(proc.returncode)
    if dry_run:
        print(f"DRY-RUN: {sys.executable} {path}")
        return 0
    proc = subprocess.run([sys.executable, str(path)], cwd=str(root), env=env, check=False)
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Part 22 MVP checklist (sequential pipeline scripts).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands and static checks only.")
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Run all steps even if one fails (exit non-zero if any failed).",
    )
    parser.add_argument(
        "--strict-mvp-data",
        action="store_true",
        help="Fail if TOP1 training actives < 500 when train.parquet exists (spec Part 22 step 1).",
    )
    parser.add_argument(
        "--from-step",
        type=int,
        default=0,
        help="Skip steps with index < this (0 = verify, 1 = build_compound_dataset, ...).",
    )
    parser.add_argument(
        "--post-checks",
        action="store_true",
        help="After pipeline steps, enforce Part 22 RL reward trend and unique valid SMILES count.",
    )
    parser.add_argument(
        "--full-part22",
        action="store_true",
        help="With --post-checks, also enforce TOP1 actives + activity/bias AUROC (needs TRC_TOPOGEN_EXPERIMENT).",
    )
    parser.add_argument(
        "--mvp-min-unique-valid",
        type=int,
        default=100,
        help="Minimum unique valid SMILES for post-check (Part 22 step 9).",
    )
    parser.add_argument(
        "--rl-reward-mode",
        choices=("last", "best"),
        default="last",
        help="RL post-check: compare final iteration (last) or best batch (best) to iteration 1.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(root / "src"))

    for w in _mvp_data_warnings(root, args.strict_mvp_data):
        print(f"WARN: {w}")

    failures = 0
    for idx, step in enumerate(MVP_STEPS):
        if idx < int(args.from_step):
            continue
        missing = _check_prereqs(root, step.prereqs)
        if missing and not args.dry_run:
            print(f"SKIP/FAIL {step.name}: missing prerequisites: {missing}", file=sys.stderr)
            failures += 1
            if not args.continue_on_failure:
                return 1
            continue
        print(f"==> {step.name}: {step.script}")
        code = _run_step(root, step, env, args.dry_run)
        if code != 0 and not args.dry_run:
            print(f"FAIL {step.name}: exit {code}", file=sys.stderr)
            failures += 1
            if not args.continue_on_failure:
                return code
    if failures:
        return 1
    if args.dry_run and args.post_checks:
        print("DRY-RUN: --post-checks would run after steps (use without --dry-run after a full MVP run).")
    if args.post_checks and not args.dry_run:
        post_conf = None
        if args.full_part22:
            exp = os.environ.get("TRC_TOPOGEN_EXPERIMENT")
            exp = str(exp).strip() if exp else None
            exp = exp or None
            try:
                post_conf = load_config(experiment=exp) if exp else load_config()
            except Exception as exc:
                print(f"FAIL: post-check config load: {exc}", file=sys.stderr)
                return 2
            if exp:
                print(f"INFO: post-checks merged experiment: {exp}")
        pc = run_mvp_post_checks(
            root,
            min_unique_valid=int(args.mvp_min_unique_valid),
            rl_mode=str(args.rl_reward_mode),
            full_part22_data=bool(args.full_part22),
            config=post_conf,
        )
        if pc != 0:
            return pc
    print("OK: MVP checklist completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
