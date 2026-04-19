"""Build genomic windows, compute TRC scores, and save processed context features."""

from __future__ import annotations

from pathlib import Path

from trc_topogen.data.genomic_window_builder import build_genomic_windows
from trc_topogen.genomics.trc_scorer import TRCScorer
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("preprocess_genomics")
    output_dir = Path("data/processed/genomic_windows")
    df = build_genomic_windows(config, output_dir)
    scorer = TRCScorer(config)
    scorer.save_score_config(Path("data/processed/trc_scores/trc_score_config_v1.json"))
    summary = {
        "total_windows": len(df),
        "hotspot_count": int(df["trc_hotspot"].sum()),
        "neutral_count": int((df["trc_score"] <= 0.25).sum()),
        "mean_trc_score": float(df["trc_score"].mean()),
        "hotspot_fraction": float(df["trc_hotspot"].mean()),
    }
    logger.info("Genomics preprocessing summary: %s", summary)


if __name__ == "__main__":
    main()
