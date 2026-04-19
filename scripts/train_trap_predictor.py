"""Train cleavage-complex / trap propensity predictor from mechanistic class labels."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from trc_topogen.data.datamodule import TRCTopoGenDataModule
from trc_topogen.models.predictors.trap_predictor import TrapPredictor
from trc_topogen.training.losses import trap_classification_loss
from trc_topogen.training.metrics import compute_auroc
from trc_topogen.training.scheduler import build_scheduler
from trc_topogen.training.trainer import Trainer
from trc_topogen.utils.script_helpers import bootstrap_run


def _trap_class_from_mechanistic(mechanistic: str) -> int:
    """Binary trap proxy: poison or cleavage stabilizer -> 1; catalytic inhibitor -> 0; unknown -> -1 (masked)."""
    m = str(mechanistic).strip().lower().replace(" ", "_")
    if m in {"poison", "cleavage_stabilizer"}:
        return 1
    if m == "catalytic_inhibitor":
        return 0
    return -1


def _apply_trap_labels(dataset) -> None:
    labels = [_trap_class_from_mechanistic(dataset.df.iloc[i].get("mechanistic_class", "unknown")) for i in range(len(dataset.df))]
    dataset.df = dataset.df.copy()
    dataset.df["activity_class"] = labels


def main() -> None:
    config, _, logger = bootstrap_run("train_trap_predictor")
    dm = TRCTopoGenDataModule(config)
    dm.setup("fit")
    train_df = dm.train_dataset.df
    has_mech = any(_trap_class_from_mechanistic(train_df.iloc[i].get("mechanistic_class", "unknown")) >= 0 for i in range(len(train_df)))
    if has_mech:
        for ds in (dm.train_dataset, dm.val_dataset):
            _apply_trap_labels(ds)
        train_labels = dm.train_dataset.df["activity_class"]
        unknown_frac = float((train_labels < 0).mean())
        if unknown_frac > 0:
            logger.info(
                "Masking %.2f%% of training compounds with unknown mechanistic_class from trap loss.",
                100.0 * unknown_frac,
            )
    else:
        logger.warning(
            "No usable mechanistic_class labels; training trap predictor with a **weak proxy**: "
            "activity_class==1 (active) as positive cleavage/trap label. Curate mechanistic_class for real trap supervision."
        )
        for ds in (dm.train_dataset, dm.val_dataset):
            ds.df = ds.df.copy()
            ac = ds.df.get("activity_class", 0)
            ds.df["activity_class"] = (ac == 1).astype(int)

    model = TrapPredictor(config)
    tp_cfg = getattr(config.training, "trap_predictor", None) or config.training.activity_predictor
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(getattr(tp_cfg, "lr", config.training.activity_predictor.lr)),
        weight_decay=float(getattr(tp_cfg, "weight_decay", config.training.activity_predictor.weight_decay)),
    )
    scheduler = build_scheduler(
        optimizer,
        str(getattr(tp_cfg, "scheduler", "cosine_with_warmup")),
        epochs=int(getattr(tp_cfg, "epochs", config.training.activity_predictor.epochs)),
        warmup_epochs=int(getattr(tp_cfg, "warmup_epochs", config.training.activity_predictor.warmup_epochs)),
        min_lr=float(getattr(tp_cfg, "min_lr", config.training.activity_predictor.min_lr)),
        lr=float(getattr(tp_cfg, "lr", config.training.activity_predictor.lr)),
    )
    trainer = Trainer(
        model,
        optimizer,
        scheduler,
        trap_classification_loss,
        [compute_auroc],
        config,
        "trap_predictor",
        Path("outputs/trap_predictor"),
    )
    batch_size = int(getattr(tp_cfg, "batch_size", config.training.activity_predictor.batch_size))
    train_loader = DataLoader(
        dm.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config.training.num_workers),
        pin_memory=bool(config.training.pin_memory),
        persistent_workers=bool(config.training.persistent_workers),
        generator=torch.Generator().manual_seed(int(config.training.seed)),
    )
    val_loader = DataLoader(
        dm.val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.training.num_workers),
        pin_memory=bool(config.training.pin_memory),
        persistent_workers=bool(config.training.persistent_workers),
    )
    trainer.fit(train_loader, val_loader)
    export_path = Path("data/processed/models/trap_predictor_best.pt")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    best_run_ckpt = Path("outputs/trap_predictor/trap_predictor_best.pt")
    if best_run_ckpt.exists():
        shutil.copyfile(best_run_ckpt, export_path)
    else:
        trainer.save_checkpoint(export_path, 0, {"status": "complete"})
    logger.info("Saved trap predictor checkpoint to %s", export_path)


if __name__ == "__main__":
    main()
