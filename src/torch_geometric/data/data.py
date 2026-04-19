"""Minimal graph `Data` container.

This mirrors the small portion of `torch_geometric.data.Data` used by TRC-TopoGen:
feature tensors, edge index/attr, and (for batching) a `batch` vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Data:
    """A minimal directed graph container."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "Data":
        """Move tensors to device."""
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        if self.batch is not None:
            self.batch = self.batch.to(device)
        return self

