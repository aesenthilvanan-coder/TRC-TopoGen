"""Static layout checks derived from the engineering spec Part 1 (repository skeleton)."""

from __future__ import annotations

import json
from pathlib import Path

# Mandatory scripts from spec Part 1 (subset; download_pubchem not listed there).
SPEC_SCRIPT_NAMES: tuple[str, ...] = (
    "audit_secret_patterns.py",
    "download_chembl.py",
    "download_bindingdb.py",
    "download_genomics.py",
    "download_structures.py",
    "build_compound_dataset.py",
    "preprocess_genomics.py",
    "build_trc_scores.py",
    "build_splits.py",
    "train_activity_predictor.py",
    "train_toxicity_predictor.py",
    "train_context_encoder.py",
    "train_bias_predictor.py",
    "train_trap_predictor.py",
    "pretrain_generator.py",
    "finetune_generator.py",
    "run_rl_optimization.py",
    "generate_candidates.py",
    "filter_candidates.py",
    "dock_candidates.py",
    "rescore_candidates.py",
    "rank_candidates.py",
    "run_evaluation.py",
    "run_ablation.py",
    "export_dossier.py",
    "verify_platform_spec.py",
    "run_mvp_checklist.py",
    "mvp_post_checks.py",
    "verify_mvp_part22_data.py",
    "verify_notebooks_execute.py",
)

# Core config files.
SPEC_CONFIG_FILES: tuple[str, ...] = (
    "configs/data.yaml",
    "configs/model.yaml",
    "configs/training.yaml",
    "configs/reward.yaml",
    "configs/genomics.yaml",
    "configs/filters.yaml",
    "configs/docking.yaml",
    "configs/evaluation.yaml",
)

# Committed experiment overlays (Hydra-style composition).
SPEC_EXPERIMENT_FILES: tuple[str, ...] = (
    "configs/experiment/mvp_top1.yaml",
    "configs/experiment/full_top1_top2a.yaml",
    "configs/experiment/ablation_no_context.yaml",
)

# Root-level deliverables.
SPEC_ROOT_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "environment.yml",
    "LICENSE",
)

SPEC_NOTEBOOKS: tuple[str, ...] = (
    "notebooks/01_data_exploration.ipynb",
    "notebooks/02_genomic_feature_eda.ipynb",
    "notebooks/03_predictor_diagnostics.ipynb",
    "notebooks/04_generator_analysis.ipynb",
    "notebooks/05_candidate_inspection.ipynb",
    "notebooks/06_ablation_results.ipynb",
)


def notebook_structure_error(nb_path: Path) -> str | None:
    """Return an error message if ``nb_path`` is not a minimal runnable Jupyter notebook, else ``None``."""
    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return f"invalid JSON: {exc}"
    except OSError as exc:
        return f"cannot read: {exc}"
    cells = data.get("cells")
    if not isinstance(cells, list):
        return "missing or invalid cells array"
    n_code = sum(1 for c in cells if isinstance(c, dict) and c.get("cell_type") == "code")
    if n_code < 1:
        return "no code cells"
    return None


def collect_layout_violations(root: Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for missing mandatory paths."""
    errors: list[str] = []
    warnings: list[str] = []
    for name in SPEC_SCRIPT_NAMES:
        p = root / "scripts" / name
        if not p.is_file():
            errors.append(f"missing script: {p.relative_to(root)}")
    for rel in SPEC_CONFIG_FILES:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing config: {rel}")
    for rel in SPEC_EXPERIMENT_FILES:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing experiment config: {rel}")
    for rel in SPEC_ROOT_FILES:
        p = root / rel
        if not p.is_file():
            warnings.append(f"missing root file: {rel}")
    for rel in SPEC_NOTEBOOKS:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing notebook: {rel}")
        else:
            nb_err = notebook_structure_error(p)
            if nb_err:
                errors.append(f"notebook {rel}: {nb_err}")
    src = root / "src" / "trc_topogen"
    required_packages = (
        "chemistry",
        "data",
        "genomics",
        "models",
        "training",
        "reward",
        "optimization",
        "docking",
        "evaluation",
        "ranking",
    )
    for pkg in required_packages:
        if not (src / pkg).is_dir():
            errors.append(f"missing package dir: src/trc_topogen/{pkg}")
    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        listed = set(SPEC_SCRIPT_NAMES)
        for p in sorted(scripts_dir.glob("*.py")):
            if p.name not in listed:
                warnings.append(
                    f"scripts/{p.name} exists but is not listed in SPEC_SCRIPT_NAMES "
                    "(update engineering_spec_audit if this script is part of the platform)."
                )
    return errors, warnings
