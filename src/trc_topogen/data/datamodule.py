"""A lightweight Lightning-style data module for TRC-TopoGen datasets and loaders."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.data.dataset import BiasDataset, CompoundDataset
from trc_topogen.data.splits import verify_bias_pair_split_integrity, verify_scaffold_split_integrity

_LOG = logging.getLogger(__name__)


def _bias_collate(batch):
    graphs, contexts, labels = zip(*batch)
    graph_batch = Batch.from_data_list(list(graphs))
    return graph_batch, torch.stack(list(contexts)), torch.stack(list(labels))


class TRCTopoGenDataModule:
    """Instantiate datasets and graph-aware dataloaders for each training stage."""

    def __init__(self, config: DictConfig):
        self.config = config
        self.root = Path(".")
        self.featurizer = MolecularFeaturizer(config)
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.bias_train_dataset = None
        self.bias_val_dataset = None

    def setup(self, stage: str) -> None:
        compounds_dir = self.root / "data" / "processed" / "compounds"
        windows_path = self.root / "data" / "processed" / "genomic_windows" / "windows.parquet"
        self.train_df = pd.read_parquet(compounds_dir / "train.parquet")
        self.val_df = pd.read_parquet(compounds_dir / "val.parquet")
        self.test_df = pd.read_parquet(compounds_dir / "test.parquet")
        if hasattr(self.config, "experiment") and getattr(self.config.experiment, "target", None):
            target = str(self.config.experiment.target)
            self.train_df = self.train_df[self.train_df["target_name"] == target].reset_index(drop=True)
            self.val_df = self.val_df[self.val_df["target_name"] == target].reset_index(drop=True)
            self.test_df = self.test_df[self.test_df["target_name"] == target].reset_index(drop=True)
        verify_scaffold_split_integrity(self.train_df, self.val_df, self.test_df)
        self._drop_low_confidence_activity_training_rows()
        self.train_dataset = CompoundDataset(self.train_df, self.config, self.featurizer)
        self.val_dataset = CompoundDataset(self.val_df, self.config, self.featurizer)
        self.test_dataset = CompoundDataset(self.test_df, self.config, self.featurizer)
        if windows_path.exists():
            window_df = pd.read_parquet(windows_path)
            bias_dir = self.root / "data" / "processed" / "trc_scores"
            train_pairs = bias_dir / "bias_pairs_train.parquet"
            val_pairs = bias_dir / "bias_pairs_val.parquet"
            if train_pairs.exists():
                train_pairs_df = pd.read_parquet(train_pairs)
                allowed_train = set(self.train_df["compound_id"].astype(str))
                train_pairs_df = train_pairs_df[train_pairs_df["compound_id"].astype(str).isin(allowed_train)].reset_index(
                    drop=True
                )
                self.bias_train_dataset = BiasDataset(
                    self.train_df,
                    window_df,
                    self.config,
                    self.featurizer,
                    train_pairs_df,
                )
            if val_pairs.exists():
                val_pairs_df = pd.read_parquet(val_pairs)
                allowed_val = set(self.val_df["compound_id"].astype(str))
                val_pairs_df = val_pairs_df[val_pairs_df["compound_id"].astype(str).isin(allowed_val)].reset_index(drop=True)
                self.bias_val_dataset = BiasDataset(
                    self.val_df,
                    window_df,
                    self.config,
                    self.featurizer,
                    val_pairs_df,
                )
                verify_bias_pair_split_integrity(self.test_df, train_pairs_df, val_pairs_df)

    def _drop_low_confidence_activity_training_rows(self) -> None:
        """Part 24 #3: do not train the activity predictor on ChEMBL rows with confidence < 7."""
        if "confidence" not in self.train_df.columns:
            return
        conf = pd.to_numeric(self.train_df["confidence"], errors="coerce").fillna(0.0)
        keep = conf >= 7.0
        dropped = int((~keep).sum())
        if dropped:
            _LOG.warning(
                "Dropped %d training compounds with ChEMBL confidence < 7 (activity predictor only; spec Part 24).",
                dropped,
            )
            self.train_df = self.train_df.loc[keep].reset_index(drop=True)

    def _generator(self) -> torch.Generator:
        generator = torch.Generator()
        generator.manual_seed(int(self.config.training.seed))
        return generator

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=int(self.config.training.activity_predictor.batch_size),
            shuffle=True,
            num_workers=int(self.config.training.num_workers),
            pin_memory=bool(self.config.training.pin_memory),
            persistent_workers=bool(self.config.training.persistent_workers),
            generator=self._generator(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=int(self.config.training.activity_predictor.batch_size),
            shuffle=False,
            num_workers=int(self.config.training.num_workers),
            pin_memory=bool(self.config.training.pin_memory),
            persistent_workers=bool(self.config.training.persistent_workers),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=int(self.config.training.activity_predictor.batch_size),
            shuffle=False,
            num_workers=int(self.config.training.num_workers),
            pin_memory=bool(self.config.training.pin_memory),
            persistent_workers=bool(self.config.training.persistent_workers),
        )

    def bias_train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.bias_train_dataset,
            batch_size=int(self.config.training.bias_predictor.batch_size),
            shuffle=True,
            num_workers=int(self.config.training.num_workers),
            pin_memory=bool(self.config.training.pin_memory),
            persistent_workers=bool(self.config.training.persistent_workers),
            generator=self._generator(),
            collate_fn=_bias_collate,
        )

    def bias_val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.bias_val_dataset,
            batch_size=int(self.config.training.bias_predictor.batch_size),
            shuffle=False,
            num_workers=int(self.config.training.num_workers),
            pin_memory=bool(self.config.training.pin_memory),
            persistent_workers=bool(self.config.training.persistent_workers),
            collate_fn=_bias_collate,
        )
