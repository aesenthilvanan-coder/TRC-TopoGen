"""Train the proxy-supervised genomic-context bias predictor."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from trc_topogen.data.datamodule import TRCTopoGenDataModule
from trc_topogen.evaluation.bias_metrics import compute_bias_metrics
from trc_topogen.models.predictors.bias_predictor import BiasPredictor
from trc_topogen.training.losses import bias_predictor_loss
from trc_topogen.training.scheduler import build_scheduler
from trc_topogen.training.trainer import Trainer
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("train_bias_predictor")
    dm = TRCTopoGenDataModule(config)
    dm.setup("fit")
    if dm.bias_train_dataset is None or dm.bias_val_dataset is None:
        logger.error(
            "Bias datasets are missing. Run preprocess_genomics.py and build_trc_scores.py first "
            "so data/processed/trc_scores/bias_pairs_{train,val}.parquet exist."
        )
        sys.exit(1)
    train_cap = getattr(getattr(config, "experiment", None), "bias_train_max_pairs", None)
    val_cap = getattr(getattr(config, "experiment", None), "bias_val_max_pairs", None)
    seed = int(config.training.seed)
    if train_cap is not None and len(dm.bias_train_dataset.pairs) > int(train_cap):
        dm.bias_train_dataset.pairs = dm.bias_train_dataset.pairs.sample(int(train_cap), random_state=seed).reset_index(drop=True)
        logger.info("Subsampled bias train pairs to %d rows.", len(dm.bias_train_dataset.pairs))
    if val_cap is not None and len(dm.bias_val_dataset.pairs) > int(val_cap):
        dm.bias_val_dataset.pairs = dm.bias_val_dataset.pairs.sample(int(val_cap), random_state=seed).reset_index(drop=True)
        logger.info("Subsampled bias val pairs to %d rows.", len(dm.bias_val_dataset.pairs))
    model = BiasPredictor(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.training.bias_predictor.lr), weight_decay=float(config.training.bias_predictor.weight_decay))
    scheduler = build_scheduler(
        optimizer,
        str(config.training.bias_predictor.scheduler),
        epochs=int(config.training.bias_predictor.epochs),
        warmup_epochs=int(config.training.bias_predictor.warmup_epochs),
        min_lr=float(config.training.bias_predictor.min_lr),
        lr=float(config.training.bias_predictor.lr),
    )
    trainer = Trainer(model, optimizer, scheduler, bias_predictor_loss, [], config, "bias_predictor", Path("outputs/bias_predictor"))
    trainer.fit(dm.bias_train_dataloader(), dm.bias_val_dataloader())
    model.eval()
    hotspot_true = []
    neutral_true = []
    ratio_true = []
    hotspot_pred = []
    neutral_pred = []
    ratio_pred = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for mol_graph, context, labels in dm.bias_val_dataloader():
            mol_graph = mol_graph.to(device)
            context = context.to(device)
            outputs = model(mol_graph, context, mol_graph.target_id)
            hotspot_true.append(labels[:, 0].cpu().numpy())
            neutral_true.append(labels[:, 1].cpu().numpy())
            ratio_true.append(labels[:, 2].cpu().numpy())
            hotspot_pred.append(outputs["hotspot_trap_prob"].cpu().numpy())
            neutral_pred.append(outputs["neutral_trap_prob"].cpu().numpy())
            ratio_pred.append(outputs["bias_ratio"].cpu().numpy())
    val_metrics = compute_bias_metrics(
        np.concatenate(hotspot_true),
        np.concatenate(hotspot_pred),
        np.concatenate(neutral_true),
        np.concatenate(neutral_pred),
        np.concatenate(ratio_true),
        np.concatenate(ratio_pred),
    )
    bias_metrics_path = Path("outputs/bias_predictor/bias_val_metrics.json")
    bias_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    bias_metrics_path.write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    logger.info("Wrote bias validation metrics for Part 22 audits: %s", bias_metrics_path)
    export_path = Path("data/processed/models/bias_predictor_best.pt")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    best_run_ckpt = Path("outputs/bias_predictor/bias_predictor_best.pt")
    if best_run_ckpt.exists():
        shutil.copyfile(best_run_ckpt, export_path)
    else:
        trainer.save_checkpoint(export_path, 0, {"status": "complete", "val_metrics": val_metrics})
    logger.info("Bias predictor validation metrics: %s", val_metrics)
    logger.info("Saved bias predictor checkpoint to %s", export_path)
    if getattr(getattr(config, "experiment", None), "target", None) == "TOP1":
        bpa = val_metrics.get("bias_proxy_auroc")
        if bpa is None:
            logger.warning("MVP bias AUROC proxy not computed (degenerate val labels); skipping bias AUROC gate.")
        elif float(bpa) < 0.60:
            logger.error("MVP failure: bias_proxy_auroc %.4f is below the required 0.60 threshold.", float(bpa))
            sys.exit(3)
        else:
            logger.info("MVP check passed: bias_proxy_auroc=%.4f", float(bpa))


if __name__ == "__main__":
    main()
