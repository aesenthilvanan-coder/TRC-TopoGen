"""Scaffold and temporal splitting with explicit anti-leakage integrity checks."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from trc_topogen.chemistry.scaffold import cluster_by_scaffold


class ScaffoldLeakageError(RuntimeError):
    """Raised when Murcko scaffolds overlap between train, validation, or test splits."""


def scaffold_leakage_check_recommended(strategy: str) -> bool:
    """Murcko overlap is meaningful for scaffold splits; temporal splits may repeat scaffolds across time."""
    return str(strategy).strip().lower() != "temporal_split"


class ProxyLabelLeakageError(RuntimeError):
    """Raised when proxy bias pair splits leak held-out compounds."""


def _write_split_id_artifact(output_dir: Path, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Persist split compound identifiers for downstream anti-leakage checks."""
    payload = {
        "train_compound_ids": train_df["compound_id"].astype(str).tolist(),
        "val_compound_ids": val_df["compound_id"].astype(str).tolist(),
        "test_compound_ids": test_df["compound_id"].astype(str).tolist(),
    }
    (output_dir / "split_ids.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def verify_scaffold_split_integrity(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Raise if any scaffold appears in more than one split."""
    train_scaffolds = set(train_df.get("murcko_scaffold", pd.Series(dtype=str)).dropna())
    val_scaffolds = set(val_df.get("murcko_scaffold", pd.Series(dtype=str)).dropna())
    test_scaffolds = set(test_df.get("murcko_scaffold", pd.Series(dtype=str)).dropna())
    if train_scaffolds & val_scaffolds or train_scaffolds & test_scaffolds or val_scaffolds & test_scaffolds:
        raise ScaffoldLeakageError("Scaffold overlap detected across splits.")


def verify_bias_pair_split_integrity(
    test_compounds: pd.DataFrame,
    train_pairs: pd.DataFrame,
    val_pairs: pd.DataFrame | None = None,
) -> None:
    """Raise if held-out test compounds leak into train or validation proxy pairs."""
    test_ids = set(test_compounds["compound_id"].astype(str))
    train_overlap = (
        set()
        if train_pairs is None or train_pairs.empty or "compound_id" not in train_pairs.columns
        else test_ids & set(train_pairs["compound_id"].astype(str))
    )
    val_overlap = (
        set()
        if val_pairs is None or val_pairs.empty or "compound_id" not in val_pairs.columns
        else test_ids & set(val_pairs["compound_id"].astype(str))
    )
    if train_overlap or val_overlap:
        raise ProxyLabelLeakageError("Proxy bias pair split leakage detected.")


def _assign_groups(
    scaffold_groups: list[tuple[str, pd.DataFrame]],
    config: DictConfig,
) -> dict[str, list[pd.DataFrame]]:
    split_cfg = config.data.splits
    target_sizes = {
        "train": split_cfg.train_frac,
        "val": split_cfg.val_frac,
        "test": split_cfg.test_frac,
    }
    total = sum(len(group) for _, group in scaffold_groups)
    desired_counts = {split: total * frac for split, frac in target_sizes.items()}
    assignments: dict[str, list[pd.DataFrame]] = defaultdict(list)
    current_counts = {split: 0 for split in desired_counts}

    for scaffold, group in scaffold_groups:
        if len(group) > desired_counts["test"] or len(group) > desired_counts["val"]:
            assignments["train"].append(group)
            current_counts["train"] += len(group)
            continue
        deficit = {
            split: desired_counts[split] - current_counts[split]
            for split in ["train", "val", "test"]
        }
        chosen = max(deficit, key=deficit.get)
        assignments[chosen].append(group)
        current_counts[chosen] += len(group)
    return assignments


def _actives_per_target(df: pd.DataFrame) -> dict[str, int]:
    active_df = df.loc[df["activity_class"] == 1]
    return active_df.groupby("target_name").size().to_dict()


def _rebalance_for_test_actives(
    groups: list[tuple[str, pd.DataFrame]],
    config: DictConfig,
) -> dict[str, list[pd.DataFrame]]:
    rng = random.Random(int(config.data.splits.random_seed))
    groups = list(groups)
    for _ in range(200):
        rng.shuffle(groups)
        ordered = sorted(groups, key=lambda item: len(item[1]), reverse=True)
        assignments = _assign_groups(ordered, config)
        test_df = pd.concat(assignments["test"], ignore_index=True) if assignments["test"] else pd.DataFrame()
        if test_df.empty:
            continue
        actives = _actives_per_target(test_df)
        if all(actives.get(target, 0) >= 20 for target in sorted(test_df["target_name"].unique())):
            return assignments
    return _assign_groups(sorted(groups, key=lambda item: len(item[1]), reverse=True), config)


def build_temporal_split(
    df: pd.DataFrame,
    config: DictConfig,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Build a timestamp-aware split if publication years are available."""
    temporal_cfg = config.data.splits.temporal
    df = df.copy()
    df["publication_year"] = pd.to_numeric(df["publication_year"], errors="coerce")
    train_df = df.loc[df["publication_year"] < temporal_cfg.train_before_year].copy()
    val_df = df.loc[
        df["publication_year"].between(temporal_cfg.train_before_year, temporal_cfg.val_end_year)
    ].copy()
    test_df = df.loc[df["publication_year"] > temporal_cfg.val_end_year].copy()
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df.to_parquet(output_dir / f"{split_name}.parquet", index=False)
    _write_split_id_artifact(output_dir, train_df, val_df, test_df)
    report = {
        "strategy": "temporal_split",
        "counts": {k: len(v) for k, v in {"train": train_df, "val": val_df, "test": test_df}.items()},
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"train": train_df, "val": val_df, "test": test_df}


def build_scaffold_split(
    df: pd.DataFrame,
    config: DictConfig,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Build a Murcko scaffold split with split-level integrity and reporting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if "murcko_scaffold" not in df.columns:
        df = cluster_by_scaffold(df)
    groups = [(scaffold, group.copy()) for scaffold, group in df.groupby("murcko_scaffold", dropna=False)]
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    if config.data.splits.strategy == "temporal_split":
        return build_temporal_split(df, config, output_dir)

    assignments = (
        _rebalance_for_test_actives(groups, config)
        if config.data.splits.ensure_test_has_actives
        else _assign_groups(groups, config)
    )
    splits = {
        split: pd.concat(assignments.get(split, []), ignore_index=True) if assignments.get(split, []) else pd.DataFrame(columns=df.columns)
        for split in ["train", "val", "test"]
    }
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    verify_scaffold_split_integrity(train_df, val_df, test_df)
    warnings = []
    if test_df.empty:
        warnings.append("test_split_empty")
    for target_name in sorted(df["target_name"].dropna().unique()):
        target_test_actives = int(((test_df["target_name"] == target_name) & (test_df["activity_class"] == 1)).sum()) if not test_df.empty else 0
        if target_test_actives < 20:
            warnings.append(f"low_test_actives_{target_name}:{target_test_actives}")

    for split_name, split_df in splits.items():
        split_df.to_parquet(output_dir / f"{split_name}.parquet", index=False)
    _write_split_id_artifact(output_dir, train_df, val_df, test_df)

    report = {
        "strategy": "scaffold_split",
        "num_compounds": {name: int(len(split_df)) for name, split_df in splits.items()},
        "num_scaffolds": {
            name: int(split_df["murcko_scaffold"].nunique()) if not split_df.empty else 0
            for name, split_df in splits.items()
        },
        "active_fraction_per_target": {
            name: (
                split_df.groupby("target_name")["activity_class"].mean().fillna(0.0).to_dict()
                if not split_df.empty
                else {}
            )
            for name, split_df in splits.items()
        },
        "scaffold_overlap_check_result": 0,
        "warnings": warnings,
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return splits
