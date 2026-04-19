"""Minimal `torch_geometric` compatibility layer.

This repository targets scientific reproducibility and ease of installation across platforms
including macOS arm64 where compiling the PyG C++/CUDA extensions may be inconvenient.

The real PyTorch Geometric project provides a very large, optimized API surface.
TRC-TopoGen only needs a small subset for its unit tests and reference models:

- `torch_geometric.data.Data`
- `torch_geometric.data.Batch`
- `torch_geometric.nn` layers/pooling used by our encoders

If you have the full PyG stack installed, you should remove this shim and depend on the
official `torch-geometric` package instead.
"""

from __future__ import annotations

from . import data, nn

__all__ = ["data", "nn"]

