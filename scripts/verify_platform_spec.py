"""Static verification toward full engineering-spec compliance (Parts 22–24 helpers).

Run from the ``trc_topogen`` project root::

    python scripts/verify_platform_spec.py
    python scripts/verify_platform_spec.py --base-only
    python scripts/verify_platform_spec.py --experiment mvp_top1

By default, if ``TRC_TOPOGEN_EXPERIMENT`` is set in the environment, that experiment YAML is merged
before checks (same as training scripts). Use ``--base-only`` to validate only the base composed configs.

After a full MVP run, also run Part 22 numeric gates::

    python scripts/mvp_post_checks.py
    # or: python scripts/run_mvp_checklist.py --post-checks

Exits non-zero if critical policy checks fail. This does not replace end-to-end MVP runs on real data.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from trc_topogen.data.splits import ScaffoldLeakageError, scaffold_leakage_check_recommended, verify_scaffold_split_integrity
from trc_topogen.utils.config import load_config
from trc_topogen.utils.engineering_spec_audit import collect_layout_violations
from trc_topogen.utils.spec_codified_markers import collect_codified_marker_errors
from trc_topogen.utils.spec_policy_checks import (
    collect_activity_early_stopping_errors,
    collect_chembl_confidence_errors,
    collect_compound_source_file_warnings,
    collect_compound_split_artifact_warnings,
    collect_data_processing_bounds_errors,
    collect_conformer_generation_errors,
    collect_docking_asset_warnings,
    collect_docking_engine_errors,
    collect_docking_parallel_jobs_errors,
    collect_docking_vina_errors,
    collect_evaluation_reference_warnings,
    collect_evaluation_sample_size_errors,
    collect_experiment_top2a_consistency_warnings,
    collect_filter_hard_bounds_errors,
    collect_filters_scaffold_and_novelty_errors,
    collect_genomics_bin_size_errors,
    collect_genomics_blacklist_warnings,
    collect_genomics_mappability_errors,
    collect_generator_kl_anneal_errors,
    collect_processing_vs_filter_heavy_atom_warnings,
    collect_proxy_label_metadata_errors,
    collect_rescoring_weight_errors,
    collect_reward_asset_warnings,
    collect_reward_novelty_threshold_errors,
    collect_reward_threshold_errors,
    collect_rl_baseline_ema_errors,
    collect_rl_context_policy_errors,
    collect_rl_loop_errors,
    collect_rl_non_negative_coeff_errors,
    collect_rl_ppo_and_scaffold_errors,
    collect_split_fraction_errors,
    collect_split_strategy_errors,
    collect_target_encoder_errors,
    collect_temporal_split_year_errors,
    collect_toxicity_early_stopping_errors,
    collect_trap_early_stopping_errors,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static engineering-spec verification for TRC-TopoGen.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Merge configs/experiment/<name>.yaml (overrides TRC_TOPOGEN_EXPERIMENT when set).",
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Do not merge any experiment; validate base composed configs only.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    errors: list[str] = []
    warnings: list[str] = []

    if args.base_only:
        experiment: str | None = None
    else:
        raw = args.experiment or os.environ.get("TRC_TOPOGEN_EXPERIMENT")
        experiment = str(raw).strip() if raw else None
        experiment = experiment or None

    try:
        config = load_config(experiment=experiment) if experiment else load_config()
    except Exception as exc:
        print(f"FAIL: config load: {exc}", file=sys.stderr)
        return 2

    if experiment:
        print(f"INFO: merged experiment config: {experiment}")

    layout_errors, layout_warnings = collect_layout_violations(root)
    warnings.extend(layout_warnings)
    errors.extend(layout_errors)
    errors.extend(collect_codified_marker_errors(root))
    errors.extend(collect_chembl_confidence_errors(config))
    errors.extend(collect_split_strategy_errors(config))
    errors.extend(collect_split_fraction_errors(config))
    errors.extend(collect_temporal_split_year_errors(config))
    errors.extend(collect_activity_early_stopping_errors(config))
    errors.extend(collect_trap_early_stopping_errors(config))
    errors.extend(collect_toxicity_early_stopping_errors(config))
    errors.extend(collect_rl_loop_errors(config))
    errors.extend(collect_rl_baseline_ema_errors(config))
    errors.extend(collect_rl_context_policy_errors(root, config))
    errors.extend(collect_rl_non_negative_coeff_errors(config))
    errors.extend(collect_rl_ppo_and_scaffold_errors(config))
    errors.extend(collect_genomics_mappability_errors(config))
    errors.extend(collect_genomics_bin_size_errors(config))
    errors.extend(collect_filter_hard_bounds_errors(config))
    errors.extend(collect_filters_scaffold_and_novelty_errors(config))
    errors.extend(collect_data_processing_bounds_errors(config))
    errors.extend(collect_proxy_label_metadata_errors(root))
    errors.extend(collect_evaluation_sample_size_errors(config))
    errors.extend(collect_generator_kl_anneal_errors(config))
    errors.extend(collect_docking_parallel_jobs_errors(config))
    errors.extend(collect_docking_engine_errors(config))
    errors.extend(collect_docking_vina_errors(config))
    errors.extend(collect_conformer_generation_errors(config))
    errors.extend(collect_rescoring_weight_errors(config))
    errors.extend(collect_reward_novelty_threshold_errors(config))
    errors.extend(collect_reward_threshold_errors(config))
    errors.extend(collect_target_encoder_errors(config))
    warnings.extend(collect_docking_asset_warnings(root, config))
    warnings.extend(collect_reward_asset_warnings(root, config))
    warnings.extend(collect_evaluation_reference_warnings(root, config))
    warnings.extend(collect_genomics_blacklist_warnings(root, config))
    warnings.extend(collect_compound_source_file_warnings(root, config))
    warnings.extend(collect_experiment_top2a_consistency_warnings(config))
    warnings.extend(collect_processing_vs_filter_heavy_atom_warnings(config))
    warnings.extend(collect_compound_split_artifact_warnings(root))

    for tgt in ("top1_complex", "top2a_complex"):
        node = config.docking.get(tgt)
        if node is None:
            errors.append(f"docking.{tgt} missing")
            continue
        if not bool(node.get("dna_included", False)) and not bool(config.docking.get("allow_protein_only_receptor", False)):
            errors.append(f"docking.{tgt}.dna_included must be true unless docking.allow_protein_only_receptor=true")

    compounds = root / "data" / "processed" / "compounds"
    train_p = compounds / "train.parquet"
    split_strategy = str(config.data.splits.strategy)
    if train_p.exists():
        if not scaffold_leakage_check_recommended(split_strategy):
            warnings.append(
                f"data.splits.strategy={split_strategy}: skipping Murcko scaffold overlap check "
                "(not applicable to temporal splits)."
            )
        else:
            import pandas as pd

            try:
                train = pd.read_parquet(train_p)
                val = pd.read_parquet(compounds / "val.parquet")
                test = pd.read_parquet(compounds / "test.parquet")
                verify_scaffold_split_integrity(train, val, test)
            except ScaffoldLeakageError as exc:
                errors.append(f"scaffold leakage: {exc}")
            except Exception as exc:
                warnings.append(f"scaffold check skipped: {exc}")
    else:
        warnings.append("Compound splits not found; scaffold integrity not checked.")

    bias_train = root / "data" / "processed" / "trc_scores" / "bias_pairs_train.parquet"
    label_meta = root / "data" / "processed" / "trc_scores" / "label_generation_config.json"
    if bias_train.exists() and not label_meta.exists():
        errors.append("bias_pairs_train.parquet exists but label_generation_config.json is missing (proxy versioning).")

    for msg in warnings:
        print(f"WARN: {msg}")
    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1
    print(
        "OK: verify_platform_spec passed (layout + experiments + data/docking/reward/eval policy + "
        "optional scaffold/proxy checks + on-disk asset hints)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
