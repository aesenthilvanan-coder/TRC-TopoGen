"""Pretrain the conditional generator in an unconditional mode using zero condition vectors."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.similarity import tanimoto_similarity
from trc_topogen.data.dataset import CompoundDataset
from trc_topogen.models.generators.factory import build_conditional_generator
from trc_topogen.training.losses import vae_loss
from trc_topogen.utils.script_helpers import bootstrap_run, load_compound_splits


def _filter_pretrain_similarity(train_df, test_df, featurizer: MolecularFeaturizer, threshold: float = 0.85):
    test_fps = []
    for smiles in test_df["canonical_smiles"].tolist():
        mol = featurizer.smiles_to_mol(smiles)
        if mol is not None:
            test_fps.append(featurizer.mol_to_fingerprint(mol))
    keep_rows = []
    excluded = 0
    for _, row in train_df.iterrows():
        mol = featurizer.smiles_to_mol(row["canonical_smiles"])
        if mol is None:
            continue
        fp = featurizer.mol_to_fingerprint(mol)
        max_similarity = max((tanimoto_similarity(fp, test_fp) for test_fp in test_fps), default=0.0)
        if max_similarity >= threshold:
            excluded += 1
            continue
        keep_rows.append(row)
    if not keep_rows:
        return train_df.iloc[0:0].copy(), excluded
    return pd.DataFrame(keep_rows).reset_index(drop=True), excluded


def _train_val_split(df: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n <= 1:
        return df, df.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(round(n * val_fraction)))
    val_n = min(val_n, n - 1)
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def main() -> None:
    config, _, logger = bootstrap_run("pretrain_generator")
    gp = config.training.generator_pretrain
    val_fraction = float(getattr(gp, "val_fraction", 0.1))
    min_acc = float(getattr(gp, "min_val_atom_type_accuracy", 0.8))
    require_acc = bool(getattr(gp, "require_min_val_atom_type_accuracy", True))
    seed = int(config.training.seed)

    splits = load_compound_splits()
    featurizer = MolecularFeaturizer(config)
    train_df, excluded_count = _filter_pretrain_similarity(splits["train"], splits["test"], featurizer)
    train_df, val_df = _train_val_split(train_df, val_fraction, seed)
    if val_df.empty:
        logger.warning("Generator pretrain val split is empty (<=1 compounds); skipping val metrics and accuracy gate.")

    train_ds = CompoundDataset(train_df, config, featurizer)
    val_ds = CompoundDataset(val_df, config, featurizer) if not val_df.empty else None

    g = torch.Generator()
    g.manual_seed(seed)
    num_workers = int(config.training.num_workers)
    pin_memory = bool(config.training.pin_memory)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(gp.batch_size),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=int(gp.batch_size), shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
        if val_ds is not None
        else None
    )

    model = build_conditional_generator(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(gp.lr))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(gp.patience),
        factor=float(gp.factor),
        min_lr=float(gp.min_lr),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    pad_id = model.vocab.pad_id
    kl_start = float(getattr(gp, "kl_start", 0.0))
    kl_end = float(getattr(gp, "kl_end", 1.0))
    kl_warmup = max(int(gp.kl_warmup_epochs), 1)
    clip_norm = float(gp.gradient_clip_norm)
    edge_sw = float(config.model.generator.get("edge_supervision_weight", 1.0))

    best_val_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    epochs = int(gp.epochs)

    for epoch in range(epochs):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        n_train_batches = 0
        ratio = min(1.0, float(epoch + 1) / float(kl_warmup))
        beta = kl_start + (kl_end - kl_start) * ratio

        for batch in train_loader:
            batch = batch.to(device)
            condition = torch.zeros(batch.num_graphs, int(config.model.generator.condition_dim), device=device)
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
                beta,
                token_ignore_index=pad_id,
                edge_supervision_weight=edge_sw,
            )
            if "sequential_aux_loss" in outputs:
                loss = loss + float(getattr(model, "sequential_graph_train_weight", 0.0)) * outputs["sequential_aux_loss"]
            if "diffusion_loss" in outputs:
                loss = loss + float(config.model.generator.get("diffusion_loss_weight", 0.1)) * outputs["diffusion_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            train_loss += float(loss.item())
            n_train_batches += 1

        mean_train_loss = train_loss / max(n_train_batches, 1)
        val_loss = float("nan")
        val_acc = float("nan")
        if val_loader is not None:
            model.eval()
            v_loss = 0.0
            v_batches = 0
            acc_num = 0.0
            acc_den = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    condition = torch.zeros(batch.num_graphs, int(config.model.generator.condition_dim), device=device)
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
                        beta,
                        token_ignore_index=pad_id,
                        edge_supervision_weight=edge_sw,
                    )
                    if "sequential_aux_loss" in outputs:
                        loss = loss + float(getattr(model, "sequential_graph_train_weight", 0.0)) * outputs["sequential_aux_loss"]
                    if "diffusion_loss" in outputs:
                        loss = loss + float(config.model.generator.get("diffusion_loss_weight", 0.1)) * outputs["diffusion_loss"]
                    v_loss += float(loss.item())
                    v_batches += 1
                    logits = outputs["recon_atom_types_logits"]
                    targets = outputs["recon_atom_types_target"]
                    with torch.no_grad():
                        preds = logits.argmax(dim=-1)
                        mask = targets != pad_id
                        acc_num += float(((preds == targets) & mask).sum().item())
                        acc_den += float(mask.sum().item())
            val_loss = v_loss / max(v_batches, 1)
            val_acc = acc_num / acc_den if acc_den > 0 else 0.0
            scheduler.step(val_loss)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.perf_counter() - t0
        lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_atom_token_acc=%.4f time_s=%.2f lr=%.2e",
            epoch + 1,
            mean_train_loss,
            val_loss,
            val_acc,
            elapsed,
            lr,
        )

    Path("data/processed/models").mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    torch.save({"model_state_dict": model.state_dict()}, "data/processed/models/generator_pretrained.pt")

    report = {
        "excluded_by_test_similarity": int(excluded_count),
        "remaining_molecules_total": int(len(train_df) + len(val_df)),
        "pretrain_train_rows": int(len(train_df)),
        "pretrain_val_rows": int(len(val_df)),
        "best_val_atom_token_accuracy": float(best_val_acc),
        "min_val_atom_type_accuracy_required": min_acc,
        "require_min_val_atom_type_accuracy": require_acc,
    }
    Path("data/processed/models/generator_pretrain_filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved pretrained generator; best_val_atom_token_accuracy=%.4f", best_val_acc)

    if require_acc and val_df.shape[0] > 0 and best_val_acc < min_acc:
        logger.error(
            "Generator pretrain MVP gate failed: best_val_atom_token_accuracy=%.4f < %.4f. "
            "Train longer, increase data, or (dev only) set training.generator_pretrain.require_min_val_atom_type_accuracy=false.",
            best_val_acc,
            min_acc,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
