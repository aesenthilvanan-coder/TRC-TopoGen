"""Run REINFORCE optimization of the finetuned generator against the multi-objective reward."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import open_dict

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.models.generators.factory import build_conditional_generator
from trc_topogen.models.predictors.activity_predictor import ActivityPredictor
from trc_topogen.models.predictors.bias_predictor import BiasPredictor
from trc_topogen.models.predictors.toxicity_predictor import ToxicityPredictor
from trc_topogen.models.predictors.trap_predictor import TrapPredictor
from trc_topogen.optimization.rl_optimizer import REINFORCEOptimizer
from trc_topogen.reward.reward_function import RewardFunction
from trc_topogen.utils.context_vectors import build_condition_vector_torch
from trc_topogen.utils.script_helpers import bootstrap_run, load_windows


def _parse_rl_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRC-TopoGen RL optimization (spec Part 17 context selection).")
    p.add_argument("--experiment", default=os.environ.get("TRC_TOPOGEN_EXPERIMENT"), help="Hydra experiment yaml stem under configs/experiment/.")
    p.add_argument(
        "--rl-context-mode",
        default=None,
        choices=["hotspot_mean", "global_mean", "neutral_mean", "cancer_subtype", "custom"],
        help="Override config training.rl_optimization.context_mode.",
    )
    p.add_argument("--rl-custom-context-file", default=None, help="Path to .npy / .pt / numeric .csv for context_mode=custom.")
    p.add_argument("--rl-cancer-column", default=None, help="Windows column name for cancer_subtype mode.")
    p.add_argument("--rl-cancer-value", default=None, help="Column value to filter (string match) for cancer_subtype mode.")
    args, _unknown = p.parse_known_args()
    if args.experiment:
        os.environ["TRC_TOPOGEN_EXPERIMENT"] = args.experiment
    return args


def _apply_rl_cli_overrides(config, args: argparse.Namespace) -> None:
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


def _load_or_init(model, path: str):
    ckpt = Path(path)
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state.get("model_state_dict", state), strict=False)
    return model


def main() -> None:
    cli = _parse_rl_cli()
    config, _, logger = bootstrap_run("run_rl_optimization", experiment=cli.experiment)
    _apply_rl_cli_overrides(config, cli)
    windows = load_windows()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = _load_or_init(build_conditional_generator(config), "data/processed/models/generator_finetuned.pt").to(device)
    activity = _load_or_init(ActivityPredictor(config), "data/processed/models/activity_predictor_best.pt").to(device)
    trap_ckpt = Path("data/processed/models/trap_predictor_best.pt")
    if trap_ckpt.exists():
        trap = _load_or_init(TrapPredictor(config), str(trap_ckpt)).to(device)
    else:
        logger.warning(
            "trap_predictor_best.pt not found; loading TrapPredictor weights from activity_predictor_best.pt. "
            "Run scripts/train_trap_predictor.py for a dedicated cleavage-complex model."
        )
        trap = _load_or_init(TrapPredictor(config), "data/processed/models/activity_predictor_best.pt").to(device)
    tox = _load_or_init(ToxicityPredictor(config), "data/processed/models/toxicity_predictor_best.pt").to(device)
    bias = _load_or_init(BiasPredictor(config), "data/processed/models/bias_predictor_best.pt").to(device)
    featurizer = MolecularFeaturizer(config)
    chemistry_filter = ChemistryFilter(config)
    reward_fn = RewardFunction(activity, trap, tox, bias, featurizer, chemistry_filter, reference_fps=[], config=config)
    optimizer = REINFORCEOptimizer(generator, reward_fn, config, Path("outputs/rl_optimization"))
    vec = build_condition_vector_torch(config, windows, device=device)
    logger.info(
        "RL context_mode=%s condition_nonzero=%d/%d",
        str(config.training.rl_optimization.get("context_mode", "hotspot_mean")),
        int(torch.count_nonzero(vec).item()),
        int(vec.numel()),
    )
    condition = vec.unsqueeze(0).repeat(int(config.training.rl_optimization.molecules_per_iter), 1)
    smiles = optimizer.optimize(condition, int(config.training.rl_optimization.num_iterations))
    rl_ckpt = Path("data/processed/models/generator_rl.pt")
    rl_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": generator.state_dict(),
            "algorithm": str(config.training.rl_optimization.algorithm),
        },
        rl_ckpt,
    )
    logger.info("Saved RL-updated generator weights to %s", rl_ckpt)
    filter_df = chemistry_filter.filter_batch(smiles)
    out_df = pd.DataFrame({"smiles": smiles}).merge(filter_df, on="smiles", how="left")
    filtered_df = out_df.loc[out_df["passes_hard"]].drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    out_dir = Path("data/processed/candidates")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_dir / "rl_candidates_raw.parquet", index=False)
    filtered_df.to_parquet(out_dir / "rl_candidates.parquet", index=False)
    reward_history_path = Path("outputs/rl_optimization/reward_history.csv")
    component_summary = {}
    if reward_history_path.exists():
        history = pd.read_csv(reward_history_path)
        component_summary = {
            column: float(history[column].iloc[-1])
            for column in history.columns
            if column.endswith("_mean")
        }
    logger.info(
        "RL optimization summary: valid=%d unique=%d novel_proxy=%d components=%s",
        int(filtered_df["passes_hard"].sum()) if not filtered_df.empty else 0,
        int(filtered_df["smiles"].nunique()) if not filtered_df.empty else 0,
        int(np.sum(filtered_df["qed"] > 0.3)) if not filtered_df.empty else 0,
        component_summary,
    )


if __name__ == "__main__":
    main()
