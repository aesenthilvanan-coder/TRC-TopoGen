"""Configuration loading and validation utilities for TRC-TopoGen."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


BASE_CONFIG_FILES = [
    "data.yaml",
    "model.yaml",
    "training.yaml",
    "reward.yaml",
    "genomics.yaml",
    "filters.yaml",
    "docking.yaml",
    "evaluation.yaml",
]


def _load_yaml(path: Path) -> DictConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return OmegaConf.load(path)


def _assert_no_missing(node: Any, path: str = "root") -> None:
    if isinstance(node, DictConfig):
        for key in node.keys():
            if OmegaConf.is_missing(node, key):
                raise ValueError(f"Missing config value at {path}.{key}")
            _assert_no_missing(node[key], f"{path}.{key}")
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            _assert_no_missing(value, f"{path}[{idx}]")
    elif isinstance(node, str) and node.strip() == "???":
        raise ValueError(f"Missing config value at {path}")


def _assert_type_compatibility(reference: Any, candidate: Any, path: str = "root") -> None:
    if reference is None or candidate is None:
        return
    if isinstance(reference, DictConfig) and isinstance(candidate, DictConfig):
        for key in reference.keys():
            if key in candidate:
                _assert_type_compatibility(reference[key], candidate[key], f"{path}.{key}")
        return
    if isinstance(reference, list) and isinstance(candidate, list):
        return
    if not isinstance(candidate, type(reference)) and not isinstance(reference, type(candidate)):
        raise TypeError(
            f"Type mismatch at {path}: expected {type(reference).__name__}, "
            f"got {type(candidate).__name__}"
        )


def validate_config(config: DictConfig) -> None:
    """Validate that the resolved configuration has required top-level sections and no missing values."""
    required_sections = [
        "data",
        "model",
        "training",
        "reward",
        "genomics",
        "filters",
        "docking",
        "evaluation",
    ]
    for section in required_sections:
        if section not in config:
            raise KeyError(f"Required config section '{section}' is missing.")
    _assert_no_missing(config)
    atom_dim = config.model.atom_features.total_dim
    bond_dim = config.model.bond_features.total_dim
    if atom_dim != 55:
        raise ValueError(f"Expected atom feature dim 55, found {atom_dim}")
    if bond_dim != 21:
        raise ValueError(f"Expected bond feature dim 21, found {bond_dim}")


def load_config(
    config_dir: str | Path | None = None,
    experiment: str | None = None,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Load and compose the TRC-TopoGen configuration tree."""
    if config_dir is None:
        config_dir = Path(__file__).resolve().parents[3] / "configs"
    config_dir = Path(config_dir)
    merged = OmegaConf.create()
    reference = OmegaConf.create()
    for file_name in BASE_CONFIG_FILES:
        cfg = _load_yaml(config_dir / file_name)
        reference = OmegaConf.merge(reference, deepcopy(cfg))
        merged = OmegaConf.merge(merged, cfg)
    local_path = config_dir / "local.yaml"
    if local_path.exists():
        local_cfg = _load_yaml(local_path)
        merged = OmegaConf.merge(merged, local_cfg)
    if experiment:
        experiment_cfg = _load_yaml(config_dir / "experiment" / f"{experiment}.yaml")
        exp_dict = OmegaConf.to_container(experiment_cfg, resolve=True)
        if isinstance(exp_dict, dict) and "defaults" in exp_dict:
            experiment_cfg = OmegaConf.create({k: v for k, v in exp_dict.items() if k != "defaults"})
        _assert_type_compatibility(reference, experiment_cfg)
        merged = OmegaConf.merge(merged, experiment_cfg)
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        merged = OmegaConf.merge(merged, cli_cfg)
    OmegaConf.resolve(merged)
    validate_config(merged)
    return merged


def save_config_snapshot(config: DictConfig, output_path: str | Path) -> None:
    """Save the fully resolved config to disk as YAML."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")
