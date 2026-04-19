"""Construct versioned proxy-supervision bias-pair files from compounds and genomic windows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from trc_topogen.data.splits import verify_bias_pair_split_integrity
from trc_topogen.genomics.trc_scorer import TRCScorer
from trc_topogen.utils.script_helpers import bootstrap_run, load_compound_splits, load_windows


def _get_proxy_base_values(row: pd.Series) -> tuple[float, float]:
    if int(row.get("activity_class", -1)) == 0:
        return 0.1, 0.1
    mechanistic = str(row.get("mechanistic_class", "unknown"))
    if mechanistic == "poison":
        return 0.9, 0.5
    if mechanistic == "catalytic_inhibitor":
        return 0.4, 0.4
    return 0.8, 0.3


def _build_proxy_pairs_for_split(
    split_df: pd.DataFrame,
    hotspot_windows: pd.DataFrame,
    neutral_windows: pd.DataFrame,
    k: int = 5,
    eps: float = 1e-6,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for _, compound in split_df.iterrows():
        proxy_hotspot_trap_prob_base, proxy_neutral_trap_prob_base = _get_proxy_base_values(compound)
        hotspot_sample = hotspot_windows.iloc[
            rng.choice(len(hotspot_windows), size=min(k, len(hotspot_windows)), replace=len(hotspot_windows) < k)
        ] if not hotspot_windows.empty else hotspot_windows
        neutral_sample = neutral_windows.iloc[
            rng.choice(len(neutral_windows), size=min(k, len(neutral_windows)), replace=len(neutral_windows) < k)
        ] if not neutral_windows.empty else neutral_windows
        for proxy_window_class, window_frame in [("hotspot", hotspot_sample), ("neutral", neutral_sample)]:
            for window in window_frame.itertuples(index=False):
                proxy_hotspot_trap_prob = proxy_hotspot_trap_prob_base * (0.7 + 0.3 * float(window.trc_score))
                proxy_neutral_trap_prob = proxy_neutral_trap_prob_base * (0.7 + 0.3 * (1.0 - float(window.trc_score)))
                proxy_bias_ratio = float(np.log((proxy_hotspot_trap_prob + eps) / (proxy_neutral_trap_prob + eps)))
                proxy_sample_weight = (float(compound.get("confidence", 0)) / 10.0) * (1.0 - float(window.trc_score_uncertainty))
                if proxy_sample_weight < 0.01:
                    continue
                rows.append(
                    {
                        "compound_id": compound["compound_id"],
                        "window_id": window.window_id,
                        "target_name": compound["target_name"],
                        "proxy_window_class": proxy_window_class,
                        "proxy_hotspot_trap_prob_base": proxy_hotspot_trap_prob_base,
                        "proxy_neutral_trap_prob_base": proxy_neutral_trap_prob_base,
                        "proxy_hotspot_trap_prob": proxy_hotspot_trap_prob,
                        "proxy_neutral_trap_prob": proxy_neutral_trap_prob,
                        "proxy_bias_ratio": proxy_bias_ratio,
                        "proxy_sample_weight": proxy_sample_weight,
                        "proxy_label_version": "v1",
                        "proxy_trc_score_version": "v1",
                    }
                )
    columns = [
        "compound_id",
        "window_id",
        "target_name",
        "proxy_window_class",
        "proxy_hotspot_trap_prob_base",
        "proxy_neutral_trap_prob_base",
        "proxy_hotspot_trap_prob",
        "proxy_neutral_trap_prob",
        "proxy_bias_ratio",
        "proxy_sample_weight",
        "proxy_label_version",
        "proxy_trc_score_version",
    ]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    config, _, logger = bootstrap_run("build_trc_scores")
    splits = load_compound_splits()
    windows = load_windows()
    scorer = TRCScorer(config)
    if "trc_score" not in windows.columns:
        windows = scorer.compute_trc_scores(windows)
    hotspot_windows = windows.loc[windows["trc_score"] >= 0.75].copy()
    neutral_windows = windows.loc[windows["trc_score"] <= 0.25].copy()
    output_dir = Path("data/processed/trc_scores")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_pairs = _build_proxy_pairs_for_split(splits["train"], hotspot_windows, neutral_windows)
    val_pairs = _build_proxy_pairs_for_split(splits["val"], hotspot_windows, neutral_windows)
    test_pairs = _build_proxy_pairs_for_split(splits["test"], hotspot_windows, neutral_windows)
    verify_bias_pair_split_integrity(splits["test"], train_pairs, val_pairs)

    train_pairs.to_parquet(output_dir / "bias_pairs_train.parquet", index=False)
    val_pairs.to_parquet(output_dir / "bias_pairs_val.parquet", index=False)
    test_pairs.to_parquet(output_dir / "bias_pairs_test.parquet", index=False)

    cfg_hash = hashlib.sha256(
        json.dumps(OmegaConf.to_container(config.genomics, resolve=True), sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    chrom_key = "chrom" if "chrom" in hotspot_windows.columns else "chromosome"
    metadata = {
        "proxy_label_version": scorer.version,
        "config_hash": cfg_hash,
        "n_hotspot_windows": int(len(hotspot_windows)),
        "n_neutral_windows": int(len(neutral_windows)),
        "hotspot_windows_by_chromosome": hotspot_windows.groupby(chrom_key).size().to_dict(),
        "neutral_windows_by_chromosome": neutral_windows.groupby(chrom_key).size().to_dict(),
        "train_pairs": int(len(train_pairs)),
        "val_pairs": int(len(val_pairs)),
        "test_pairs": int(len(test_pairs)),
    }
    (output_dir / "label_generation_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved proxy bias pairs with metadata: %s", metadata)


if __name__ == "__main__":
    main()
