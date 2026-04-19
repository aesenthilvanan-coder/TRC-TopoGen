"""Utilities to summarize fusion embeddings for downstream visualization."""

from __future__ import annotations

import pandas as pd
import torch


def fusion_embedding_dataframe(fused_emb: torch.Tensor, labels: list[str] | None = None) -> pd.DataFrame:
    """Convert fused embeddings into a tidy dataframe for plotting."""
    df = pd.DataFrame(fused_emb.detach().cpu().numpy())
    if labels is not None:
        df["label"] = labels
    return df
