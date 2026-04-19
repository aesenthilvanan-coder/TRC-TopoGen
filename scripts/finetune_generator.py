"""Finetune the generator on target-conditioned hotspot context vectors."""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.data.dataset import CompoundDataset
from trc_topogen.models.generators.factory import build_conditional_generator
from trc_topogen.training.losses import vae_loss
from trc_topogen.utils.script_helpers import bootstrap_run, load_compound_splits, load_windows


def _build_condition(config, windows):
    hotspot = windows.loc[windows["trc_hotspot"]] if "trc_hotspot" in windows.columns else windows.iloc[0:0]
    feature_cols = [c for c in list(config.genomics.trc_score.include_features) if c in windows.columns]
    if not feature_cols:
        feature_cols = [c for c in windows.columns if c not in {"window_id", "chromosome", "start", "end", "trc_hotspot", "trc_score"}]
    if not feature_cols:
        return torch.zeros(int(config.model.generator.condition_dim), dtype=torch.float32)
    base = hotspot[feature_cols].fillna(0.0).mean().values if not hotspot.empty else windows[feature_cols].fillna(0.0).mean().values
    vector = torch.zeros(int(config.model.generator.condition_dim), dtype=torch.float32)
    length = min(len(base), vector.numel())
    vector[:length] = torch.tensor(base[:length], dtype=torch.float32)
    return vector


def main() -> None:
    config, _, logger = bootstrap_run("finetune_generator")
    splits = load_compound_splits()
    windows = load_windows()
    train_df = splits["train"].loc[splits["train"]["target_name"] == getattr(config.experiment, "target", "TOP1")]
    featurizer = MolecularFeaturizer(config)
    dataset = CompoundDataset(train_df, config, featurizer)
    loader = DataLoader(dataset, batch_size=int(config.training.generator_finetune.batch_size), shuffle=True)
    model = build_conditional_generator(config)
    ckpt = Path("data/processed/models/generator_pretrained.pt")
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model_state_dict"], strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.training.generator_finetune.lr), weight_decay=float(config.training.generator_finetune.weight_decay))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    pad_id = model.vocab.pad_id
    edge_sw = float(config.model.generator.get("edge_supervision_weight", 1.0))
    condition_vec = _build_condition(config, windows).to(device)
    for epoch in range(int(config.training.generator_finetune.epochs)):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            condition = condition_vec.unsqueeze(0).repeat(batch.num_graphs, 1)
            outputs = model(batch, condition)
            loss, _ = vae_loss(
                outputs["recon_atom_types_logits"],
                outputs["recon_atom_types_target"],
                outputs["recon_edge_presence_logits"],
                outputs["recon_edge_presence_target"],
                outputs["recon_edge_types_logits"],
                outputs["recon_edge_types_target"],
                outputs["recon_stop_logits"],
                outputs["recon_stop_target"],
                outputs["mu"],
                outputs["log_var"],
                beta=float(config.model.generator.beta_vae),
                token_ignore_index=pad_id,
                edge_supervision_weight=edge_sw,
            )
            if "sequential_aux_loss" in outputs:
                loss = loss + float(getattr(model, "sequential_graph_train_weight", 0.0)) * outputs["sequential_aux_loss"]
            if "diffusion_loss" in outputs:
                loss = loss + float(config.model.generator.get("diffusion_loss_weight", 0.1)) * outputs["diffusion_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        logger.info("epoch=%d finetune_generator_loss=%.4f", epoch + 1, total_loss / max(len(loader), 1))
    Path("data/processed/models").mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, "data/processed/models/generator_finetuned.pt")
    logger.info("Saved finetuned generator.")


if __name__ == "__main__":
    main()
