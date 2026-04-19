"""Part 22 on-disk data gates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from trc_topogen.utils.mvp_part22_data import run_mvp_part22_data_gates


def test_run_mvp_part22_data_gates_top1_passes(tmp_path: Path) -> None:
    root = tmp_path
    comp = root / "data" / "processed" / "compounds"
    comp.mkdir(parents=True)
    n = 600
    df = pd.DataFrame(
        {
            "target_name": ["TOP1"] * n,
            "activity_class": [1] * n,
        }
    )
    df.to_parquet(comp / "train.parquet", index=False)

    act = root / "outputs" / "activity_predictor"
    act.mkdir(parents=True)
    (act / "activity_predictor_best.metrics.json").write_text(
        json.dumps({"val": {"compute_auroc": 0.85}}),
        encoding="utf-8",
    )

    bias = root / "outputs" / "bias_predictor"
    bias.mkdir(parents=True)
    (bias / "bias_val_metrics.json").write_text(
        json.dumps({"bias_proxy_auroc": 0.75}),
        encoding="utf-8",
    )

    cfg = OmegaConf.create(
        {"experiment": {"target": "TOP1"}, "model": {"activity_predictor": {"task": "classification"}}}
    )
    assert (
        run_mvp_part22_data_gates(
            root,
            cfg,
            require_docked_parquet=False,
            require_ranked=False,
        )
        == 0
    )
