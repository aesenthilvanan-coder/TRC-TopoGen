"""Config-level policy checks aligned with engineering spec (Part 24 activity, docking assets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

_SPLIT_STRATEGIES = frozenset({"scaffold_split", "temporal_split"})
_RL_CONTEXT_MODES = frozenset({"hotspot_mean", "global_mean", "neutral_mean", "cancer_subtype", "custom"})
_DOCKING_ENGINES = frozenset({"vina"})


def collect_chembl_confidence_errors(config: Any) -> list[str]:
    """Require ChEMBL confidence_score_cutoff >= 7 when ChEMBL sourcing is enabled (Part 24)."""
    errors: list[str] = []
    try:
        chembl = config.data.compound_sources.chembl
    except Exception:
        return errors
    if not bool(chembl.get("enabled", False)):
        return errors
    cutoff = chembl.get("confidence_score_cutoff")
    if cutoff is None:
        return errors
    if int(cutoff) < 7:
        errors.append(
            f"data.compound_sources.chembl.confidence_score_cutoff={cutoff} is below required 7 "
            "for activity-label quality (Part 24)."
        )
    return errors


def collect_docking_asset_warnings(root: Path, config: Any) -> list[str]:
    """Warn when configured receptor or rescoring model paths are missing (common on fresh clones)."""
    warnings: list[str] = []
    dock = config.docking
    for key in ("top1_complex", "top2a_complex"):
        node = dock.get(key)
        if node is None:
            continue
        pr = node.get("prepared_receptor")
        if not pr:
            continue
        path = root / str(pr)
        if not path.is_file():
            warnings.append(f"docking.{key}.prepared_receptor not found: {path}")
    rs = dock.get("rescoring")
    if rs and bool(rs.get("use_ml_rescore", False)):
        mp = rs.get("ml_rescore_model")
        if mp:
            path = root / str(mp)
            if not path.is_file():
                warnings.append(f"docking.rescoring.ml_rescore_model not found: {path}")
    return warnings


def collect_split_strategy_errors(config: Any) -> list[str]:
    """Only scaffold- and temporal-split builders are implemented."""
    errors: list[str] = []
    try:
        strategy = str(config.data.splits.strategy).strip()
    except Exception:
        return errors
    if strategy not in _SPLIT_STRATEGIES:
        errors.append(
            f"data.splits.strategy={strategy!r} is not supported (expected one of {sorted(_SPLIT_STRATEGIES)})."
        )
    return errors


def _classification_early_stop_rmse_errors(
    config: Any, *, model_key: str, train_key: str, hint: str
) -> list[str]:
    """Classification heads must not use RMSE-style early stopping (Trainer treats RMSE as 'min' mode)."""
    errors: list[str] = []
    try:
        task = str(getattr(config.model, model_key).task)
    except Exception:
        return errors
    try:
        metric = str(getattr(getattr(config.training, train_key), "early_stopping_metric"))
    except Exception:
        return errors
    if task == "classification" and "rmse" in metric.lower():
        errors.append(
            f"model.{model_key}.task is classification but training.{train_key}.early_stopping_metric is {metric!r}; "
            f"use val_loss or a classification metric (e.g. val_compute_auroc). {hint}"
        )
    return errors


def collect_activity_early_stopping_errors(config: Any) -> list[str]:
    return _classification_early_stop_rmse_errors(
        config,
        model_key="activity_predictor",
        train_key="activity_predictor",
        hint="(MVP uses val_compute_auroc.)",
    )


def collect_trap_early_stopping_errors(config: Any) -> list[str]:
    return _classification_early_stop_rmse_errors(
        config,
        model_key="trap_predictor",
        train_key="trap_predictor",
        hint="",
    )


def collect_toxicity_early_stopping_errors(config: Any) -> list[str]:
    return _classification_early_stop_rmse_errors(
        config,
        model_key="toxicity_predictor",
        train_key="toxicity_predictor",
        hint="",
    )


def collect_rl_loop_errors(config: Any) -> list[str]:
    """RL optimization must run at least one iteration with a positive batch size."""
    errors: list[str] = []
    try:
        rl = config.training.rl_optimization
    except Exception:
        return errors
    for key in ("num_iterations", "molecules_per_iter"):
        try:
            v = int(rl.get(key))
        except Exception:
            continue
        if v < 1:
            errors.append(f"training.rl_optimization.{key}={v} must be >= 1.")
    return errors


def collect_genomics_mappability_errors(config: Any) -> list[str]:
    """Genomic window mappability threshold is a (0, 1] fraction."""
    errors: list[str] = []
    try:
        m = float(config.data.genomics.min_mappability)
    except Exception:
        return errors
    if m <= 0.0 or m > 1.0:
        errors.append(f"data.genomics.min_mappability={m} must satisfy 0 < m <= 1.")
    return errors


def collect_experiment_top2a_consistency_warnings(config: Any) -> list[str]:
    """Warn when TOP2A is listed as a training target but TOP2A is explicitly disabled."""
    warnings: list[str] = []
    try:
        exp = config.experiment
    except Exception:
        return warnings
    if not OmegaConf.is_config(exp):
        return warnings
    targets = exp.get("targets")
    if targets is None:
        return warnings
    tlist = OmegaConf.to_container(targets, resolve=True)
    if not isinstance(tlist, (list, tuple)):
        return warnings
    if not any(str(t).strip().upper() == "TOP2A" for t in tlist):
        return warnings
    enable = exp.get("enable_top2a")
    if enable is False:
        warnings.append(
            "experiment.targets includes TOP2A but experiment.enable_top2a is false; "
            "confirm docking and multi-target training intent."
        )
    return warnings


def collect_evaluation_reference_warnings(root: Path, config: Any) -> list[str]:
    """Warn when generative evaluation reference SMILES are missing."""
    warnings: list[str] = []
    try:
        ref = config.evaluation.generative.reference_set
    except Exception:
        return warnings
    if not ref:
        return warnings
    path = root / str(ref)
    if not path.is_file():
        warnings.append(f"evaluation.generative.reference_set not found: {path}")
    return warnings


def collect_proxy_label_metadata_errors(root: Path) -> list[str]:
    """If proxy label metadata exists, it must be valid JSON with versioning fields."""
    errors: list[str] = []
    p = root / "data" / "processed" / "trc_scores" / "label_generation_config.json"
    if not p.is_file():
        return errors
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"label_generation_config.json is not valid JSON: {exc}"]
    if not isinstance(data, dict):
        return ["label_generation_config.json must be a JSON object."]
    if "proxy_label_version" not in data:
        errors.append("label_generation_config.json missing required key proxy_label_version.")
    if "config_hash" not in data:
        errors.append("label_generation_config.json missing required key config_hash.")
    return errors


def collect_split_fraction_errors(config: Any) -> list[str]:
    """Require train/val/test fractions to sum to 1.0 (compound splits)."""
    errors: list[str] = []
    try:
        sp = config.data.splits
    except Exception:
        return errors
    for key in ("train_frac", "val_frac", "test_frac"):
        if key not in sp:
            return errors
    total = float(sp.train_frac) + float(sp.val_frac) + float(sp.test_frac)
    if abs(total - 1.0) > 1e-5:
        errors.append(
            f"data.splits train_frac+val_frac+test_frac={total:.6f} (expected 1.0). "
            f"train={sp.train_frac} val={sp.val_frac} test={sp.test_frac}"
        )
    return errors


def collect_reward_asset_warnings(root: Path, config: Any) -> list[str]:
    """Warn when novelty reference fingerprints are missing (RL / reward before dataset build)."""
    warnings: list[str] = []
    try:
        ref = config.reward.components.novelty.reference_set
    except Exception:
        return warnings
    if not ref:
        return warnings
    path = root / str(ref)
    if not path.is_file():
        warnings.append(f"reward.components.novelty.reference_set not found: {path}")
    return warnings


def collect_compound_split_artifact_warnings(root: Path) -> list[str]:
    """Warn when processed train exists but split id artifact is missing (anti-leakage tooling)."""
    comp = root / "data" / "processed" / "compounds"
    train_p = comp / "train.parquet"
    split_ids = comp / "split_ids.json"
    if train_p.is_file() and not split_ids.is_file():
        return [
            "data/processed/compounds/train.parquet exists but split_ids.json is missing "
            "(expected from build_compound_dataset / build_splits for downstream leakage checks)."
        ]
    return []


def collect_filter_hard_bounds_errors(config: Any) -> list[str]:
    """Require hard filter minima not to exceed maxima."""
    errors: list[str] = []
    try:
        hf = config.filters.hard_filters
    except Exception:
        return errors
    pairs = (
        ("min_molecular_weight", "max_molecular_weight"),
        ("min_heavy_atoms", "max_heavy_atoms"),
        ("min_clogp", "max_clogp"),
        ("min_rings", "max_rings"),
    )
    for lo_k, hi_k in pairs:
        if lo_k not in hf or hi_k not in hf:
            continue
        lo, hi = float(hf[lo_k]), float(hf[hi_k])
        if lo > hi:
            errors.append(f"filters.hard_filters: {lo_k}={lo} > {hi_k}={hi}")
    return errors


def collect_data_processing_bounds_errors(config: Any) -> list[str]:
    """Require compound processing heavy-atom bounds to be ordered."""
    errors: list[str] = []
    try:
        pr = config.data.processing
    except Exception:
        return errors
    if "min_heavy_atoms" not in pr or "max_heavy_atoms" not in pr:
        return errors
    lo, hi = float(pr.min_heavy_atoms), float(pr.max_heavy_atoms)
    if lo > hi:
        errors.append(f"data.processing: min_heavy_atoms={lo} > max_heavy_atoms={hi}")
    return errors


def collect_genomics_blacklist_warnings(root: Path, config: Any) -> list[str]:
    """Warn when hg38 blacklist BED is configured but not on disk."""
    warnings: list[str] = []
    try:
        bl = config.data.genomics.blacklist_regions
    except Exception:
        return warnings
    if not bl:
        return warnings
    path = root / str(bl)
    if not path.is_file():
        warnings.append(f"data.genomics.blacklist_regions not found: {path}")
    return warnings


def collect_compound_source_file_warnings(root: Path, config: Any) -> list[str]:
    """Warn when enabled compound sources point at missing raw files."""
    warnings: list[str] = []
    try:
        srcs = config.data.compound_sources
    except Exception:
        return warnings
    try:
        bdb = srcs.bindingdb
        if bool(bdb.get("enabled", False)):
            fp = bdb.get("file")
            if fp and not (root / str(fp)).is_file():
                warnings.append(f"data.compound_sources.bindingdb.file not found: {root / str(fp)}")
    except Exception:
        pass
    try:
        lit = srcs.literature_curated
        if bool(lit.get("enabled", False)):
            fp = lit.get("file")
            if fp and not (root / str(fp)).is_file():
                warnings.append(f"data.compound_sources.literature_curated.file not found: {root / str(fp)}")
    except Exception:
        pass
    return warnings


def collect_docking_vina_errors(config: Any) -> list[str]:
    """Vina search grid and sampling parameters must be physically meaningful."""
    errors: list[str] = []
    try:
        dock = config.docking
    except Exception:
        return errors
    for key in ("top1_complex", "top2a_complex"):
        node = dock.get(key)
        if node is None:
            continue
        try:
            ex = int(node.get("exhaustiveness", 0))
            nm = int(node.get("num_modes", 0))
            er = float(node.get("energy_range", -1.0))
        except Exception:
            continue
        if ex < 1:
            errors.append(f"docking.{key}.exhaustiveness must be >= 1 (found {ex}).")
        if nm < 1:
            errors.append(f"docking.{key}.num_modes must be >= 1 (found {nm}).")
        if er <= 0.0:
            errors.append(f"docking.{key}.energy_range must be > 0 (found {er}).")
        box = node.get("box")
        if box:
            for axis in ("size_x", "size_y", "size_z"):
                if axis not in box:
                    continue
                try:
                    sz = float(box[axis])
                except Exception:
                    continue
                if sz <= 0.0:
                    errors.append(f"docking.{key}.box.{axis} must be > 0 (found {sz}).")
    return errors


def collect_conformer_generation_errors(config: Any) -> list[str]:
    """Docking conformer enumeration must request at least one conformer."""
    errors: list[str] = []
    try:
        cg = config.docking.conformer_generation
    except Exception:
        return errors
    try:
        nc = int(cg.get("num_conformers", 0))
    except Exception:
        nc = 0
    try:
        ma = int(cg.get("max_attempts", 0))
    except Exception:
        ma = 0
    if nc < 1:
        errors.append(f"docking.conformer_generation.num_conformers must be >= 1 (found {nc}).")
    if ma < 1:
        errors.append(f"docking.conformer_generation.max_attempts must be >= 1 (found {ma}).")
    return errors


def collect_processing_vs_filter_heavy_atom_warnings(config: Any) -> list[str]:
    """Warn when cleaning allows heavier molecules than downstream hard filters."""
    warnings: list[str] = []
    try:
        pmax = float(config.data.processing.max_heavy_atoms)
        fmax = float(config.filters.hard_filters.max_heavy_atoms)
    except Exception:
        return warnings
    if pmax > fmax:
        warnings.append(
            f"data.processing.max_heavy_atoms={pmax} exceeds filters.hard_filters.max_heavy_atoms={fmax} "
            "(molecules may pass dataset build then fail hard filters)."
        )
    return warnings


def collect_temporal_split_year_errors(config: Any) -> list[str]:
    """Temporal splits need a non-empty validation publication-year band."""
    errors: list[str] = []
    try:
        strategy = str(config.data.splits.strategy).strip()
        tc = config.data.splits.temporal
    except Exception:
        return errors
    if strategy != "temporal_split":
        return errors
    try:
        tb = int(tc.train_before_year)
        ve = int(tc.val_end_year)
    except Exception:
        return errors
    if tb > ve:
        errors.append(
            f"data.splits.temporal.train_before_year={tb} must be <= val_end_year={ve} "
            "so the validation publication-year window is non-empty."
        )
    return errors


def collect_genomics_bin_size_errors(config: Any) -> list[str]:
    errors: list[str] = []
    try:
        b = float(config.data.genomics.bin_size_kb)
    except Exception:
        return errors
    if b <= 0.0:
        errors.append(f"data.genomics.bin_size_kb must be > 0 (found {b}).")
    return errors


def collect_evaluation_sample_size_errors(config: Any) -> list[str]:
    errors: list[str] = []
    try:
        n = int(config.evaluation.generative.sample_size)
    except Exception:
        return errors
    if n < 1:
        errors.append(f"evaluation.generative.sample_size must be >= 1 (found {n}).")
    return errors


def collect_docking_parallel_jobs_errors(config: Any) -> list[str]:
    errors: list[str] = []
    try:
        j = int(config.docking.parallel_jobs)
    except Exception:
        return errors
    if j < 1:
        errors.append(f"docking.parallel_jobs must be >= 1 (found {j}).")
    return errors


def collect_generator_kl_anneal_errors(config: Any) -> list[str]:
    """KL anneal endpoints should stay in [0, 1] with kl_start <= kl_end."""
    errors: list[str] = []
    try:
        gp = config.training.generator_pretrain
    except Exception:
        return errors
    if not bool(gp.get("kl_annealing", False)):
        return errors
    try:
        ks = float(gp.get("kl_start", 0.0))
        ke = float(gp.get("kl_end", 1.0))
    except Exception:
        return errors
    for name, v in (("kl_start", ks), ("kl_end", ke)):
        if v < 0.0 or v > 1.0:
            errors.append(
                f"training.generator_pretrain.{name}={v} must be in [0, 1] when kl_annealing is true."
            )
    if ks > ke:
        errors.append(
            f"training.generator_pretrain.kl_start={ks} must be <= kl_end={ke} when kl_annealing is true."
        )
    return errors


def collect_rl_baseline_ema_errors(config: Any) -> list[str]:
    """RL reward baseline EMA coefficient must be a valid (0, 1] smoothing factor."""
    errors: list[str] = []
    try:
        ema = float(config.training.rl_optimization.baseline_ema)
    except Exception:
        return errors
    if ema <= 0.0 or ema > 1.0:
        errors.append(f"training.rl_optimization.baseline_ema must satisfy 0 < ema <= 1 (found {ema}).")
    return errors


def collect_rl_context_policy_errors(root: Path, config: Any) -> list[str]:
    """RL context_mode must be known; cancer_subtype/custom require configured inputs."""
    errors: list[str] = []
    try:
        rl = config.training.rl_optimization
    except Exception:
        return errors
    mode = str(rl.get("context_mode", "")).strip()
    if mode not in _RL_CONTEXT_MODES:
        errors.append(
            f"training.rl_optimization.context_mode={mode!r} is not supported "
            f"(expected one of {sorted(_RL_CONTEXT_MODES)})."
        )
        return errors
    if mode == "cancer_subtype":
        col = rl.get("cancer_context_column")
        if col is None or str(col).strip() == "" or str(col).strip().lower() in {"null", "none"}:
            errors.append(
                "training.rl_optimization.context_mode is cancer_subtype but cancer_context_column is not set."
            )
        val = rl.get("cancer_context_value")
        if val is None or (isinstance(val, str) and str(val).strip().lower() in {"null", "none", ""}):
            errors.append(
                "training.rl_optimization.context_mode is cancer_subtype but cancer_context_value is not set."
            )
        return errors
    if mode == "custom":
        cf = rl.get("custom_context_file")
        if cf is None or str(cf).strip() == "" or str(cf).strip().lower() in {"null", "none"}:
            errors.append("training.rl_optimization.context_mode is custom but custom_context_file is not set.")
            return errors
        path = root / str(cf)
        if not path.is_file():
            errors.append(f"training.rl_optimization.custom_context_file not found: {path}")
    return errors


def collect_rl_ppo_and_scaffold_errors(config: Any) -> list[str]:
    """PPO clip and scaffold repetition cap must live in (0, 1]."""
    errors: list[str] = []
    try:
        rl = config.training.rl_optimization
    except Exception:
        return errors
    try:
        clip = float(rl.get("ppo_clip", 0.2))
        if clip <= 0.0 or clip > 1.0:
            errors.append(f"training.rl_optimization.ppo_clip must be in (0, 1] (found {clip}).")
    except Exception:
        pass
    try:
        frac = float(rl.get("max_same_scaffold_fraction", 0.3))
        if frac <= 0.0 or frac > 1.0:
            errors.append(
                f"training.rl_optimization.max_same_scaffold_fraction must be in (0, 1] (found {frac})."
            )
    except Exception:
        pass
    return errors


def collect_rescoring_weight_errors(config: Any) -> list[str]:
    """ML rescoring blend weights must be non-negative when rescoring is enabled."""
    errors: list[str] = []
    try:
        rs = config.docking.rescoring
    except Exception:
        return errors
    if rs is None or not bool(rs.get("use_ml_rescore", False)):
        return errors
    try:
        vw = float(rs.get("vina_weight", 0.0))
        mw = float(rs.get("ml_weight", 0.0))
    except Exception:
        return errors
    if vw < 0.0 or mw < 0.0:
        errors.append(f"docking.rescoring weights must be non-negative (vina_weight={vw}, ml_weight={mw}).")
    return errors


def collect_reward_threshold_errors(config: Any) -> list[str]:
    """Reward shaping thresholds must stay in sensible ranges."""
    errors: list[str] = []
    try:
        th = config.reward.thresholds
    except Exception:
        return errors
    for key, lo, hi in (
        ("min_qed", 0.0, 1.0),
        ("min_topo_binding", 0.0, 1.0),
        ("min_validity", 0.0, 1.0),
    ):
        if key not in th:
            continue
        try:
            v = float(th.get(key))
        except Exception:
            continue
        if v < lo or v > hi:
            errors.append(f"reward.thresholds.{key}={v} must be in [{lo}, {hi}].")
    try:
        msa = float(th.get("max_sa", 0.0))
        if msa <= 0.0:
            errors.append(f"reward.thresholds.max_sa={msa} must be > 0.")
    except Exception:
        pass
    return errors


def collect_target_encoder_errors(config: Any) -> list[str]:
    """At least one target id must be registered for multi-target models."""
    errors: list[str] = []
    try:
        tg = config.model.target_encoder.targets
    except Exception:
        return errors
    data = OmegaConf.to_container(tg, resolve=True)
    if not isinstance(data, dict) or len(data) == 0:
        errors.append("model.target_encoder.targets must be a non-empty mapping.")
    return errors


def collect_docking_engine_errors(config: Any) -> list[str]:
    """Only docking backends wired in code are allowed."""
    errors: list[str] = []
    try:
        eng = str(config.docking.get("engine", "")).strip().lower()
    except Exception:
        return errors
    if eng not in _DOCKING_ENGINES:
        errors.append(f"docking.engine={eng!r} is not supported (expected one of {sorted(_DOCKING_ENGINES)}).")
    return errors


def collect_rl_non_negative_coeff_errors(config: Any) -> list[str]:
    """RL learning and regularization coefficients should not be negative."""
    errors: list[str] = []
    try:
        rl = config.training.rl_optimization
    except Exception:
        return errors
    for key in ("entropy_coeff", "diversity_penalty_coeff", "lr"):
        if key not in rl:
            continue
        try:
            v = float(rl.get(key))
        except Exception:
            continue
        if v < 0.0:
            errors.append(f"training.rl_optimization.{key} must be >= 0 (found {v}).")
    return errors


def collect_reward_novelty_threshold_errors(config: Any) -> list[str]:
    errors: list[str] = []
    try:
        nt = float(config.reward.components.novelty.novelty_threshold)
    except Exception:
        return errors
    if nt < 0.0 or nt > 1.0:
        errors.append(f"reward.components.novelty.novelty_threshold must be in [0, 1] (found {nt}).")
    return errors


def collect_filters_scaffold_and_novelty_errors(config: Any) -> list[str]:
    """Scaffold caps and novelty distance must be valid fractions."""
    errors: list[str] = []
    try:
        sf = config.filters.scaffold_filters
        if "max_scaffold_frequency" in sf:
            mx = float(sf.get("max_scaffold_frequency"))
            if mx <= 0.0 or mx > 1.0:
                errors.append(f"filters.scaffold_filters.max_scaffold_frequency must be in (0, 1] (found {mx}).")
        if "min_scaffold_diversity" in sf:
            md = float(sf.get("min_scaffold_diversity"))
            if md < 0.0 or md > 1.0:
                errors.append(f"filters.scaffold_filters.min_scaffold_diversity must be in [0, 1] (found {md}).")
    except Exception:
        pass
    try:
        nv = config.filters.novelty
        if "min_tanimoto_distance_to_training" in nv:
            t = float(nv.get("min_tanimoto_distance_to_training"))
            if t < 0.0 or t > 1.0:
                errors.append(
                    f"filters.novelty.min_tanimoto_distance_to_training must be in [0, 1] (found {t})."
                )
    except Exception:
        pass
    return errors
