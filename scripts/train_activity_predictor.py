"""Train the molecular activity predictor."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

from trc_topogen.data.dataset import CompoundDataset
from trc_topogen.data.datamodule import TRCTopoGenDataModule
from trc_topogen.models.predictors.activity_predictor import ActivityPredictor
from trc_topogen.training.losses import activity_classification_loss, activity_regression_loss
from trc_topogen.training.metrics import compute_auroc, compute_rmse
from trc_topogen.training.scheduler import build_scheduler
from trc_topogen.training.trainer import Trainer
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("train_activity_predictor")
    dm = TRCTopoGenDataModule(config)
    dm.setup("fit")
    cap = getattr(getattr(config, "experiment", None), "activity_train_max_compounds", None)
    if cap is not None:
        cap = int(cap)
        if len(dm.train_df) > cap:
            dm.train_df = dm.train_df.sample(n=cap, random_state=int(config.training.seed)).reset_index(drop=True)
            dm.train_dataset = CompoundDataset(dm.train_df, config, dm.featurizer)
            logger.info(
                "Subsampled activity training to %d compounds (experiment.activity_train_max_compounds).",
                cap,
            )
    model = ActivityPredictor(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.training.activity_predictor.lr), weight_decay=float(config.training.activity_predictor.weight_decay))
    scheduler = build_scheduler(
        optimizer,
        str(config.training.activity_predictor.scheduler),
        epochs=int(config.training.activity_predictor.epochs),
        warmup_epochs=int(config.training.activity_predictor.warmup_epochs),
        min_lr=float(config.training.activity_predictor.min_lr),
        lr=float(config.training.activity_predictor.lr),
    )
    is_regression = str(config.model.activity_predictor.task) == "regression"
    loss_fn = activity_regression_loss if is_regression else activity_classification_loss
    metric_fns = [compute_rmse] if is_regression else [compute_auroc]
    trainer = Trainer(model, optimizer, scheduler, loss_fn, metric_fns, config, "activity_predictor", Path("outputs/activity_predictor"))
    history = trainer.fit(dm.train_dataloader(), dm.val_dataloader())
    export_path = Path("data/processed/models/activity_predictor_best.pt")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    best_run_ckpt = Path("outputs/activity_predictor/activity_predictor_best.pt")
    if best_run_ckpt.exists():
        shutil.copyfile(best_run_ckpt, export_path)
    else:
        trainer.save_checkpoint(export_path, 0, {"status": "complete"})
    logger.info("Saved activity predictor checkpoint with final validation history keys: %s", sorted(history.keys()))
    if not is_regression and getattr(getattr(config, "experiment", None), "target", None) == "TOP1":
        auroc_history = history.get("val_compute_auroc", [])
        if not auroc_history:
            logger.error("MVP failure: val_compute_auroc missing from training history.")
            sys.exit(3)
        # Early stopping tracks the best checkpoint; gate on best val AUROC, not the last epoch.
        final_auroc = max(float(x) for x in auroc_history)
        if final_auroc < 0.70:
            logger.error(
                "MVP failure: TOP1 val AUROC %.4f is below the required 0.70 threshold.",
                final_auroc,
            )
            sys.exit(3)
        logger.info("MVP check passed: TOP1 best val AUROC=%.4f", final_auroc)


if __name__ == "__main__":
    main()
