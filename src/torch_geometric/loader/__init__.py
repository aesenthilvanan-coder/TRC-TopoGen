"""Minimal PyG-compatible `DataLoader` for graph batches.

When the official `torch-geometric` package is not installed, this provides a
default collate that stacks `torch_geometric.data.Data` objects into `Batch`.
"""

from __future__ import annotations

from typing import Callable, Iterable

from torch.utils.data import DataLoader as TorchDataLoader

from torch_geometric.data import Batch, Data


def _default_graph_collate(batch: Iterable[Data]) -> Batch:
    return Batch.from_data_list(list(batch))


class DataLoader(TorchDataLoader):
    """Graph-aware dataloader mirroring the subset of PyG's API used in this repo."""

    def __init__(self, dataset, batch_size: int = 1, shuffle: bool = False, collate_fn: Callable | None = None, **kwargs):
        if collate_fn is None:
            collate_fn = _default_graph_collate
        if int(kwargs.get("num_workers", 0) or 0) == 0:
            kwargs.pop("persistent_workers", None)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, **kwargs)
