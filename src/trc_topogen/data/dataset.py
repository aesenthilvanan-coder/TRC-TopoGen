"""PyTorch dataset wrappers for compounds, proxy bias pairs, and generator training."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset
from torch_geometric.data import Data

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.genomics.window_featurizer import GENOMIC_FEATURE_COLUMNS


MECHANISTIC_CLASS_TO_ID = {
    "poison": 0,
    "catalytic_inhibitor": 1,
    "cleavage_stabilizer": 2,
    "unknown": 3,
}


class CompoundDataset(Dataset):
    """Wrap a compound dataframe and yield graph objects with descriptors and labels."""

    def __init__(self, df: pd.DataFrame, config: DictConfig, featurizer: MolecularFeaturizer):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.featurizer = featurizer
        self.target_map = dict(config.model.target_encoder.targets)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Data:
        row = self.df.iloc[idx]
        mol = self.featurizer.smiles_to_mol(row["canonical_smiles"])
        if mol is None:
            raise ValueError(f"Invalid molecule at index {idx}: {row['canonical_smiles']}")
        data = self.featurizer.mol_to_graph(mol)
        descriptors = self.featurizer.mol_to_descriptors(mol)
        fingerprint = self.featurizer.mol_to_fingerprint(mol)
        data.descriptors = torch.tensor(descriptors, dtype=torch.float32)
        data.fingerprint = torch.tensor(fingerprint, dtype=torch.float32)
        data.combined_features = torch.tensor(
            np.concatenate([fingerprint, descriptors]).astype(np.float32),
            dtype=torch.float32,
        )
        data.smiles = row["canonical_smiles"]
        data.target_id = torch.tensor(int(self.target_map[row["target_name"]]), dtype=torch.long)
        data.activity_class = torch.tensor(int(row.get("activity_class", -1)), dtype=torch.long)
        data.activity_value = torch.tensor(
            float(row["activity_value"]) if pd.notna(row["activity_value"]) else float("nan"),
            dtype=torch.float32,
        )
        data.mechanistic_class_id = torch.tensor(
            MECHANISTIC_CLASS_TO_ID.get(str(row.get("mechanistic_class", "unknown")), 3),
            dtype=torch.long,
        )
        data.compound_id = str(row["compound_id"])
        return data


class ProxyBiasDataset(Dataset):
    """Wrap proxy-supervised compound-window pairs for the bias predictor."""

    def __init__(
        self,
        compound_df: pd.DataFrame,
        window_df: pd.DataFrame,
        config: DictConfig,
        featurizer: MolecularFeaturizer,
        pairs: pd.DataFrame,
    ):
        self.compound_df = compound_df.set_index("compound_id")
        self.window_df = window_df.set_index("window_id")
        self.config = config
        self.featurizer = featurizer
        self.pairs = pairs.reset_index(drop=True)
        self._compound_dataset = CompoundDataset(compound_df.reset_index(drop=True), config, featurizer)
        self._compound_index = {compound_id: idx for idx, compound_id in enumerate(compound_df["compound_id"].tolist())}

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[Data, torch.Tensor, torch.Tensor]:
        pair = self.pairs.iloc[idx]
        window = self.window_df.loc[pair["window_id"]]
        mol_graph = self._compound_dataset[self._compound_index[str(pair["compound_id"])]]
        context_features = torch.tensor(
            window.reindex(GENOMIC_FEATURE_COLUMNS).fillna(0.0).values.astype(np.float32),
            dtype=torch.float32,
        )
        proxy_labels = torch.tensor(
            [
                float(pair["proxy_hotspot_trap_prob"]),
                float(pair["proxy_neutral_trap_prob"]),
                float(pair["proxy_bias_ratio"]),
            ],
            dtype=torch.float32,
        )
        mol_graph.proxy_sample_weight = torch.tensor(
            float(pair.get("proxy_sample_weight", pair.get("sample_weight", 1.0))),
            dtype=torch.float32,
        )
        return mol_graph, context_features, proxy_labels


class GeneratorDataset(Dataset):
    """Yield graph and optional condition vectors for generator training."""

    def __init__(
        self,
        df: pd.DataFrame,
        config: DictConfig,
        featurizer: MolecularFeaturizer,
        condition_encoder: Optional[Callable] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.featurizer = featurizer
        self.condition_encoder = condition_encoder

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        mol = self.featurizer.smiles_to_mol(row["canonical_smiles"])
        if mol is None:
            raise ValueError(f"Invalid molecule at index {idx}")
        graph = self.featurizer.mol_to_graph(mol)
        graph.smiles = row["canonical_smiles"]
        condition = None
        if self.condition_encoder is not None and "condition_vector" in row:
            condition = torch.tensor(row["condition_vector"], dtype=torch.float32)
        return {"graph": graph, "condition": condition, "smiles": row["canonical_smiles"]}


BiasDataset = ProxyBiasDataset
