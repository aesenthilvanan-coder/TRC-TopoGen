"""Train the context encoder as a feature autoencoder on genomic windows."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from trc_topogen.genomics.genomic_embedder import MLPContextEncoder
from trc_topogen.genomics.window_featurizer import GENOMIC_FEATURE_COLUMNS
from trc_topogen.utils.script_helpers import bootstrap_run, load_windows


def main() -> None:
    config, _, logger = bootstrap_run("train_context_encoder")
    windows = load_windows()
    X = torch.tensor(windows[GENOMIC_FEATURE_COLUMNS].fillna(0.0).values, dtype=torch.float32)
    dataset = TensorDataset(X)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    encoder = MLPContextEncoder(config)
    decoder = nn.Sequential(nn.Linear(config.model.context_encoder.output_dim, 128), nn.ReLU(), nn.Linear(128, len(GENOMIC_FEATURE_COLUMNS)))
    model = nn.Sequential(encoder, decoder)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(10):
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            recon = model(batch)
            loss = nn.functional.mse_loss(recon, batch)
            loss.backward()
            optimizer.step()
    Path("data/processed/models").mkdir(parents=True, exist_ok=True)
    torch.save({"encoder_state_dict": encoder.state_dict()}, "data/processed/models/context_encoder_best.pt")
    logger.info("Saved context encoder checkpoint.")


if __name__ == "__main__":
    main()
