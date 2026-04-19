"""Batch utilities compatible with a subset of PyG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch

from .data import Data


@dataclass
class Batch(Data):
    """A batched `Data` object created by concatenating graphs."""

    @property
    def num_graphs(self) -> int:
        """Number of graphs in the batch (PyTorch Geometric compatibility)."""
        if hasattr(self, "batch") and self.batch is not None and self.batch.numel() > 0:
            return int(self.batch.max().item()) + 1
        return 1

    @staticmethod
    def from_data_list(data_list: Iterable[Data]) -> "Batch":
        data_list = list(data_list)
        if len(data_list) == 0:
            raise ValueError("data_list must be non-empty.")

        xs: List[torch.Tensor] = []
        edge_indices: List[torch.Tensor] = []
        edge_attrs: List[torch.Tensor] = []
        batches: List[torch.Tensor] = []

        node_offset = 0
        for graph_idx, data in enumerate(data_list):
            x = data.x
            ei = data.edge_index
            ea = data.edge_attr
            if ei.numel() > 0:
                ei = ei + node_offset
            xs.append(x)
            edge_indices.append(ei)
            edge_attrs.append(ea)
            batches.append(torch.full((x.shape[0],), graph_idx, dtype=torch.long, device=x.device))
            node_offset += x.shape[0]

        x_cat = torch.cat(xs, dim=0)
        if any(ei.numel() > 0 for ei in edge_indices):
            edge_index_cat = torch.cat(edge_indices, dim=1)
        else:
            edge_index_cat = torch.empty((2, 0), dtype=torch.long, device=x_cat.device)
        if any(ea.numel() > 0 for ea in edge_attrs):
            edge_attr_cat = torch.cat(edge_attrs, dim=0)
        else:
            edge_attr_cat = torch.empty((0, data_list[0].edge_attr.shape[-1]), dtype=torch.float32, device=x_cat.device)
        batch_vec = torch.cat(batches, dim=0)

        batched = Batch(x=x_cat, edge_index=edge_index_cat, edge_attr=edge_attr_cat, batch=batch_vec)

        graph_tensor_keys = [
            "activity_class",
            "activity_value",
            "target_id",
            "mechanistic_class_id",
        ]
        for key in graph_tensor_keys:
            values = []
            for data in data_list:
                if hasattr(data, key):
                    tensor = getattr(data, key)
                    if torch.is_tensor(tensor):
                        values.append(tensor.view(1) if tensor.dim() == 0 else tensor)
            if values:
                setattr(batched, key, torch.cat(values, dim=0))

        smiles_list = [getattr(data, "smiles", None) for data in data_list]
        if any(smiles_list):
            batched.smiles = smiles_list

        compound_ids = [getattr(data, "compound_id", None) for data in data_list]
        if any(compound_ids):
            batched.compound_id = compound_ids

        return batched

