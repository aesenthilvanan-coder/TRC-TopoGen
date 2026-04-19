"""Reusable training loop with checkpointing, TensorBoard, and optional W&B logging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from trc_topogen.training.callbacks import EarlyStoppingState, update_early_stopping
from trc_topogen.utils.logging import get_logger, log_wandb_scalars


def _to_device(batch, device):
    if isinstance(batch, tuple):
        return tuple(_to_device(item, device) for item in batch)
    if hasattr(batch, "to"):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: _to_device(value, device) for key, value in batch.items()}
    return batch


class Trainer:
    """Train predictive or generative models with logging, early stopping, and checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        loss_fn: Callable,
        metrics: list[Callable],
        config: DictConfig,
        experiment_name: str,
        output_dir: Path,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.config = config
        self.experiment_name = experiment_name
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available() and str(config.training.device).lower() == "cuda"
            else "cpu"
        )
        self.model.to(self.device)
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
        self.logger = get_logger(__name__)

    def _batch_loss(self, batch):
        if isinstance(batch, tuple) and len(batch) == 3:
            mol_graph, context, labels = batch
            outputs = self.model(mol_graph, context, mol_graph.target_id)
            total_loss, components = self.loss_fn(
                outputs["hotspot_trap_prob"],
                outputs["neutral_trap_prob"],
                outputs["bias_ratio"],
                labels[:, 0],
                labels[:, 1],
                labels[:, 2],
                self.config.training.bias_predictor.loss_weights,
            )
            return total_loss, outputs, components, labels
        outputs = self.model(batch)
        logits = outputs["logits"]
        pred_key = getattr(self.model, "predictor_key", "activity_predictor")
        pred_cfg = getattr(self.config.model, pred_key, self.config.model.activity_predictor)
        is_activity_regression = str(getattr(pred_cfg, "task", "")).lower() == "regression"
        if is_activity_regression and hasattr(batch, "activity_value") and torch.isfinite(batch.activity_value).any():
            mask = torch.isfinite(batch.activity_value)
            loss = self.loss_fn(logits, batch.activity_value, mask)
            labels = batch.activity_value
        else:
            mask = batch.activity_class >= 0
            loss = self.loss_fn(logits, batch.activity_class.float(), mask)
            labels = batch.activity_class.float()
        return loss, outputs, {}, labels

    def _run_epoch(self, dataloader, train: bool) -> dict[str, float]:
        self.model.train(train)
        metrics = {"loss": 0.0}
        total_batches = 0
        start = time.time()
        collected_true = []
        collected_pred = []
        for batch in dataloader:
            batch = _to_device(batch, self.device)
            if train:
                self.optimizer.zero_grad(set_to_none=True)
            loss, outputs, components, labels = self._batch_loss(batch)
            if train:
                loss.backward()
                grad_norm_sq = 0.0
                for param in self.model.parameters():
                    if param.grad is not None:
                        grad_norm_sq += float(param.grad.detach().norm(2).item() ** 2)
                grad_norm = grad_norm_sq ** 0.5
                train_cfg_clip = getattr(self.config.training, self.experiment_name, self.config.training.activity_predictor)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=float(getattr(train_cfg_clip, "gradient_clip_norm", 1.0)),
                )
                self.optimizer.step()
                metrics["grad_norm"] = metrics.get("grad_norm", 0.0) + grad_norm
            metrics["loss"] += float(loss.item())
            for key, value in components.items():
                metrics[key] = metrics.get(key, 0.0) + float(value.item())
            if isinstance(outputs, dict):
                if "logits" in outputs:
                    collected_pred.append(outputs["logits"].detach().cpu().view(-1).numpy())
                    collected_true.append(labels.detach().cpu().view(-1).numpy())
                elif "bias_ratio" in outputs:
                    collected_pred.append(outputs["bias_ratio"].detach().cpu().view(-1).numpy())
                    collected_true.append(labels[:, 2].detach().cpu().view(-1).numpy())
            total_batches += 1
        elapsed = time.time() - start
        metrics = {key: value / max(total_batches, 1) for key, value in metrics.items()}
        if collected_true and self.metrics:
            y_true = np.concatenate(collected_true)
            y_pred = np.concatenate(collected_pred)
            for metric_fn in self.metrics:
                try:
                    metrics[metric_fn.__name__] = float(metric_fn(y_true, y_pred))
                except Exception:
                    continue
        metrics["epoch_time_sec"] = elapsed
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        return metrics

    def train_epoch(self, dataloader) -> dict[str, float]:
        return self._run_epoch(dataloader, train=True)

    def val_epoch(self, dataloader) -> dict[str, float]:
        with torch.no_grad():
            return self._run_epoch(dataloader, train=False)

    def fit(self, train_loader, val_loader) -> dict[str, list[float]]:
        history: dict[str, list[float]] = {}
        train_cfg = getattr(self.config.training, self.experiment_name, self.config.training.activity_predictor)
        patience = int(getattr(train_cfg, "early_stopping_patience", 20))
        early_metric_name = str(getattr(train_cfg, "early_stopping_metric", "val_loss"))
        early_mode = "min" if any(token in early_metric_name.lower() for token in ["loss", "rmse", "mae"]) else "max"
        early = EarlyStoppingState(best_metric=float("inf") if early_mode == "min" else float("-inf"))
        best_path = self.output_dir / f"{self.experiment_name}_best.pt"
        for epoch in range(1, int(getattr(train_cfg, "epochs", 10)) + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.val_epoch(val_loader)
            if self.scheduler is not None:
                if hasattr(self.scheduler, "step") and self.scheduler.__class__.__name__ == "ReduceLROnPlateau":
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()
            for prefix, metric_set in [("train", train_metrics), ("val", val_metrics)]:
                for key, value in metric_set.items():
                    history.setdefault(f"{prefix}_{key}", []).append(value)
                    self.writer.add_scalar(f"{prefix}/{key}", value, epoch)
            log_wandb_scalars(self.logger, {f"train/{k}": v for k, v in train_metrics.items()}, step=epoch)
            log_wandb_scalars(self.logger, {f"val/{k}": v for k, v in val_metrics.items()}, step=epoch)
            self.logger.info(
                "epoch=%d train_loss=%.4f val_loss=%.4f val_primary=%.4f time=%.2fs lr=%.2e",
                epoch,
                train_metrics["loss"],
                val_metrics["loss"],
                float(val_metrics.get(early_metric_name.replace("val_", ""), val_metrics.get(early_metric_name, val_metrics["loss"]))),
                val_metrics["epoch_time_sec"],
                val_metrics["lr"],
            )
            current_early_metric = float(
                val_metrics.get(early_metric_name.replace("val_", ""), val_metrics.get(early_metric_name, val_metrics["loss"]))
            )
            early, improved = update_early_stopping(early, current_early_metric, mode=early_mode)
            if improved:
                self.save_checkpoint(best_path, epoch, {"train": train_metrics, "val": val_metrics})
            if epoch % int(getattr(train_cfg, "checkpoint_every", 10)) == 0:
                self.save_checkpoint(
                    self.output_dir / f"{self.experiment_name}_epoch_{epoch}.pt",
                    epoch,
                    {"train": train_metrics, "val": val_metrics},
                )
            if early.epochs_without_improvement >= patience:
                break
        self.writer.close()
        return history

    def save_checkpoint(self, path: Path, epoch: int, metrics: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                "epoch": epoch,
                "config_snapshot": OmegaConf.to_container(self.config, resolve=True),
                "metrics": metrics,
            },
            path,
        )
        (path.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    @staticmethod
    def load_checkpoint(path: Path, model: nn.Module) -> tuple[nn.Module, dict]:
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint
