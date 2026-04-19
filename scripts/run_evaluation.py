"""Run chemistry and generative evaluations on candidate outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.evaluation.chemistry_metrics import summarize_chemistry
from trc_topogen.evaluation.generative_metrics import (
    compute_diagonal_fingerprint_frechet,
    compute_internal_diversity,
    compute_kl_divergence_descriptors,
    compute_novelty,
    compute_scaffold_diversity,
    compute_uniqueness,
    compute_validity,
    try_compute_chemnet_fcd,
)
from trc_topogen.utils.script_helpers import bootstrap_run, load_compound_splits


def main() -> None:
    config, _, logger = bootstrap_run("run_evaluation")
    candidates = pd.read_parquet("data/processed/candidates/ranked_candidates.parquet")
    reference = load_compound_splits()["test"]["canonical_smiles"].tolist()
    smiles = candidates["smiles"].tolist()
    results: dict = {
        "validity": compute_validity(smiles),
        "uniqueness": compute_uniqueness(smiles),
        "novelty": compute_novelty(smiles, reference),
        "internal_diversity": compute_internal_diversity(smiles),
        "scaffold_diversity": compute_scaffold_diversity(smiles),
    }
    chemnet_fcd = try_compute_chemnet_fcd(smiles, reference)
    fp_frechet = compute_diagonal_fingerprint_frechet(smiles, reference)
    results["frechet_morgan_diagonal"] = fp_frechet
    if chemnet_fcd is not None:
        results["frechet_chemnet_distance"] = chemnet_fcd
        results["frechet_chemnet_distance_is_chemnet_model"] = True
        logger.info("Computed ChemNet FCD via optional fcd package: %.6f", chemnet_fcd)
    else:
        results["frechet_chemnet_distance"] = fp_frechet
        results["frechet_chemnet_distance_is_chemnet_model"] = False
        logger.warning(
            "Optional ChemNet FCD package not available or failed; "
            "frechet_chemnet_distance uses diagonal Morgan fingerprint Fréchet (ChemNet FCD not run)."
        )

    descriptor_names = ["MolWt", "MolLogP", "NumRotatableBonds", "TPSA", "NumHDonors", "NumHAcceptors"]
    kl_desc = compute_kl_divergence_descriptors(smiles, reference, descriptor_names)
    for name, val in kl_desc.items():
        results[f"kl_descriptor_{name}"] = val

    results.update(summarize_chemistry(smiles, ChemistryFilter(config)))
    Path("data/processed/evaluation").mkdir(parents=True, exist_ok=True)
    Path("data/processed/evaluation/evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Evaluation summary keys: %s", sorted(results.keys()))


if __name__ == "__main__":
    main()
