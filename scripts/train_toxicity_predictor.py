"""Train a proxy toxicity predictor from chemistry-alert-derived labels."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.data.datamodule import TRCTopoGenDataModule
from trc_topogen.models.predictors.toxicity_predictor import ToxicityPredictor
from trc_topogen.training.losses import activity_classification_loss
from trc_topogen.training.scheduler import build_scheduler
from trc_topogen.training.trainer import Trainer
from trc_topogen.utils.script_helpers import bootstrap_run


def _proxy_toxicity_labels(dataset, chem_filter: ChemistryFilter) -> None:
    """Overwrite activity_class with a binary proxy: 1 = structural alert / soft-filter fail."""
    labels: list[int] = []
    for idx in range(len(dataset.df)):
        mol = dataset.featurizer.smiles_to_mol(dataset.df.iloc[idx]["canonical_smiles"])
        if mol is None:
            labels.append(1)
            continue
        passes_soft, _ = chem_filter.apply_soft_filters(mol)
        labels.append(0 if passes_soft else 1)
    dataset.df = dataset.df.copy()
    dataset.df["activity_class"] = labels


def main() -> None:
    config, _, logger = bootstrap_run("train_toxicity_predictor")
    dm = TRCTopoGenDataModule(config)
    dm.setup("fit")
    chem_filter = ChemistryFilter(config)
    for dataset in [dm.train_dataset, dm.val_dataset]:
        _proxy_toxicity_labels(dataset, chem_filter)
    model = ToxicityPredictor(config)
    tox_cfg = getattr(config.training, "toxicity_predictor", None) or config.training.activity_predictor
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(getattr(tox_cfg, "lr", config.training.activity_predictor.lr)),
        weight_decay=float(getattr(tox_cfg, "weight_decay", config.training.activity_predictor.weight_decay)),
    )
    epochs = int(getattr(tox_cfg, "epochs", 20))
    scheduler = build_scheduler(
        optimizer,
        str(getattr(tox_cfg, "scheduler", "cosine_with_warmup")),
        epochs=epochs,
        warmup_epochs=int(getattr(tox_cfg, "warmup_epochs", 2)),
        min_lr=float(getattr(tox_cfg, "min_lr", 1e-6)),
        lr=float(getattr(tox_cfg, "lr", config.training.activity_predictor.lr)),
    )
    trainer = Trainer(model, optimizer, scheduler, activity_classification_loss, [], config, "toxicity_predictor", Path("outputs/toxicity_predictor"))
    trainer.fit(dm.train_dataloader(), dm.val_dataloader())
    export_path = Path("data/processed/models/toxicity_predictor_best.pt")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    best_run_ckpt = Path("outputs/toxicity_predictor/toxicity_predictor_best.pt")
    if best_run_ckpt.exists():
        shutil.copyfile(best_run_ckpt, export_path)
    else:
        trainer.save_checkpoint(export_path, 0, {"status": "complete"})
    logger.info("Saved toxicity predictor checkpoint to %s", export_path)


if __name__ == "__main__":
    main()
