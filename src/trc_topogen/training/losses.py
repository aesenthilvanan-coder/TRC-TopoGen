"""Centralized loss functions for predictive, generative, and RL components."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig


def _masked_reduce(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    if mask.sum() == 0:
        return loss.new_tensor(0.0)
    return loss[mask].mean()


def activity_regression_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    target = target.view(-1).float()
    pred = pred.view(-1).float()
    transformed = torch.log10(torch.clamp(target, min=1e-6))
    loss = (pred - transformed) ** 2
    return _masked_reduce(loss, mask.view(-1))


def activity_classification_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    pred = pred.view(-1)
    target = target.view(-1).float()
    loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none", pos_weight=pos_weight)
    return _masked_reduce(loss, mask.view(-1))


def trap_classification_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    return activity_classification_loss(pred, target, mask, pos_weight)


def bias_predictor_loss(
    hotspot_pred: torch.Tensor,
    neutral_pred: torch.Tensor,
    ratio_pred: torch.Tensor,
    hotspot_target: torch.Tensor,
    neutral_target: torch.Tensor,
    ratio_target: torch.Tensor,
    weights: DictConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    hotspot_bce = F.binary_cross_entropy(hotspot_pred, hotspot_target)
    neutral_bce = F.binary_cross_entropy(neutral_pred, neutral_target)
    ratio_mse = F.mse_loss(ratio_pred, ratio_target)
    total = (
        hotspot_bce * float(weights.hotspot_ce)
        + neutral_bce * float(weights.neutral_ce)
        + ratio_mse * float(weights.ratio_mse)
    )
    return total, {
        "hotspot_bce": hotspot_bce.detach(),
        "neutral_bce": neutral_bce.detach(),
        "ratio_mse": ratio_mse.detach(),
    }


def vae_loss(
    recon_atom_types_logits: torch.Tensor,
    recon_atom_types_target: torch.Tensor,
    recon_edge_presence_logits: torch.Tensor,
    recon_edge_presence_target: torch.Tensor,
    recon_edge_types_logits: torch.Tensor,
    recon_edge_types_target: torch.Tensor,
    recon_stop_logits: torch.Tensor,
    recon_stop_target: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float,
    token_ignore_index: int | None = None,
    edge_supervision_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    flat_logits = recon_atom_types_logits.reshape(-1, recon_atom_types_logits.size(-1))
    flat_targets = recon_atom_types_target.reshape(-1)
    if token_ignore_index is not None:
        atom_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=token_ignore_index)
    else:
        atom_loss = F.cross_entropy(flat_logits, flat_targets)
    edge_presence_loss = F.binary_cross_entropy_with_logits(recon_edge_presence_logits, recon_edge_presence_target.float())
    edge_type_loss = F.cross_entropy(recon_edge_types_logits.reshape(-1, recon_edge_types_logits.size(-1)), recon_edge_types_target.reshape(-1))
    stop_loss = F.binary_cross_entropy_with_logits(recon_stop_logits, recon_stop_target.float())
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    edge_term = edge_supervision_weight * (edge_presence_loss + edge_type_loss)
    total = atom_loss + edge_term + stop_loss + beta * kl_loss
    return total, {
        "atom_loss": atom_loss.detach(),
        "edge_presence_loss": edge_presence_loss.detach(),
        "edge_type_loss": edge_type_loss.detach(),
        "stop_loss": stop_loss.detach(),
        "kl_loss": kl_loss.detach(),
    }


def rl_reinforce_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    baseline: torch.Tensor,
    entropy: torch.Tensor | None = None,
    entropy_coeff: float = 0.01,
) -> torch.Tensor:
    advantage = rewards - baseline
    loss = -(advantage.detach() * log_probs).mean()
    if entropy is not None:
        loss = loss - entropy_coeff * entropy.mean()
    return loss
