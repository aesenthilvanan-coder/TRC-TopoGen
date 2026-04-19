"""Logging helpers for file, console, and optional W&B scalar logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from rich.logging import RichHandler

try:
    import wandb
except Exception:  # pragma: no cover - optional dependency runtime import guard
    wandb = None


class WandbScalarHandler(logging.Handler):
    """Logging handler that forwards scalar payloads to an active W&B run when present."""

    def emit(self, record: logging.LogRecord) -> None:
        if wandb is None or wandb.run is None:
            return
        payload = getattr(record, "wandb_scalars", None)
        step = getattr(record, "wandb_step", None)
        if isinstance(payload, dict):
            wandb.log(payload, step=step)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance."""
    return logging.getLogger(name)


def setup_logging(output_dir: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Configure file and console logging for a run and return the root logger."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(output_dir / "run.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    stream_handler = RichHandler(console=None, show_time=False, rich_tracebacks=True, markup=True)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.addHandler(WandbScalarHandler())
    logger.debug("Logging initialized.")
    return logger


def log_wandb_scalars(logger: logging.Logger, scalars: dict[str, Any], step: int | None = None) -> None:
    """Emit a structured scalar event that can be picked up by the W&B handler."""
    logger.debug("wandb_scalars", extra={"wandb_scalars": scalars, "wandb_step": step})


def attach_stdout_logger(name: str = "stdout") -> logging.Logger:
    """Return a simple stdout logger for lightweight scripts that do not manage run directories."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    return logger
