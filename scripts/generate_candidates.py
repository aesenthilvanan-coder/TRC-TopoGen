"""Sample candidates from the finetuned generator under configurable genomic context (spec Part 17)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from omegaconf import open_dict

from trc_topogen.models.generators.factory import build_conditional_generator
from trc_topogen.utils.context_vectors import build_condition_vector_torch
from trc_topogen.utils.script_helpers import bootstrap_run, load_windows


def _parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRC-TopoGen candidate generation.")
    p.add_argument("--experiment", default=os.environ.get("TRC_TOPOGEN_EXPERIMENT"))
    p.add_argument(
        "--rl-context-mode",
        default=None,
        choices=["hotspot_mean", "global_mean", "neutral_mean", "cancer_subtype", "custom"],
        help="Override training.rl_optimization.context_mode for conditioning.",
    )
    p.add_argument("--rl-custom-context-file", default=None)
    p.add_argument("--rl-cancer-column", default=None)
    p.add_argument("--rl-cancer-value", default=None)
    args, _ = p.parse_known_args()
    if args.experiment:
        os.environ["TRC_TOPOGEN_EXPERIMENT"] = args.experiment
    return args


def _apply_cli(config, args: argparse.Namespace) -> None:
    with open_dict(config.training.rl_optimization):
        if args.rl_context_mode:
            config.training.rl_optimization.context_mode = args.rl_context_mode
        if args.rl_custom_context_file:
            config.training.rl_optimization.custom_context_file = args.rl_custom_context_file
            if not args.rl_context_mode:
                config.training.rl_optimization.context_mode = "custom"
        if args.rl_cancer_column:
            config.training.rl_optimization.cancer_context_column = args.rl_cancer_column
        if args.rl_cancer_value:
            config.training.rl_optimization.cancer_context_value = args.rl_cancer_value


def main() -> None:
    cli = _parse_cli()
    config, _, logger = bootstrap_run("generate_candidates", experiment=cli.experiment)
    _apply_cli(config, cli)
    model = build_conditional_generator(config)
    rl_ckpt = Path("data/processed/models/generator_rl.pt")
    fin_ckpt = Path("data/processed/models/generator_finetuned.pt")
    ckpt = rl_ckpt if rl_ckpt.exists() else fin_ckpt
    if rl_ckpt.exists():
        logger.info("Loading RL-optimized generator checkpoint: %s", rl_ckpt)
    elif fin_ckpt.exists():
        logger.info("RL checkpoint absent; loading finetuned generator: %s", fin_ckpt)
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model_state_dict"], strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    windows = load_windows()
    vector = build_condition_vector_torch(config, windows, device=device)
    logger.info(
        "generate_candidates context_mode=%s",
        str(config.training.rl_optimization.get("context_mode", "hotspot_mean")),
    )
    smiles = model.generate(256, vector.unsqueeze(0).repeat(256, 1))
    out_path = Path("data/processed/candidates/generated_candidates.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"smiles": smiles}).to_parquet(out_path, index=False)
    logger.info("Generated %d candidates.", len(smiles))


if __name__ == "__main__":
    main()
