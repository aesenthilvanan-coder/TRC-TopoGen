"""Generative quality metrics for molecule sets."""

from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde
from scipy.special import rel_entr
from rdkit import Chem

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.scaffold import compute_scaffold_diversity as scaffold_diversity_metric
from trc_topogen.chemistry.similarity import batch_internal_diversity


def compute_validity(smiles_list: list[str]) -> float:
    valid = [Chem.MolFromSmiles(smiles) is not None for smiles in smiles_list]
    return float(np.mean(valid)) if valid else 0.0


def compute_uniqueness(smiles_list: list[str]) -> float:
    valid = [Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True) for smiles in smiles_list if Chem.MolFromSmiles(smiles) is not None]
    return float(len(set(valid)) / len(valid)) if valid else 0.0


def compute_novelty(smiles_list: list[str], reference_smiles: list[str]) -> float:
    generated = {Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True) for smiles in smiles_list if Chem.MolFromSmiles(smiles) is not None}
    reference = {Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True) for smiles in reference_smiles if Chem.MolFromSmiles(smiles) is not None}
    return float(len(generated - reference) / max(len(generated), 1))


def compute_internal_diversity(smiles_list: list[str]) -> float:
    featurizer = MolecularFeaturizer.__new__(MolecularFeaturizer)
    fps = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        from rdkit.Chem import AllChem, DataStructs
        import numpy as np

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        arr = np.zeros((2048,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(arr)
    return batch_internal_diversity(fps)


def compute_scaffold_diversity(smiles_list: list[str]) -> float:
    return scaffold_diversity_metric(smiles_list)


def compute_diagonal_fingerprint_frechet(generated_smiles: list[str], reference_smiles: list[str], n_bits: int = 2048) -> float:
    """
    Diagonal-covariance Fréchet distance on Morgan fingerprints (FID-style).

    This is **not** ChemNet Fréchet distance; it is a distribution distance on binary Morgan
    features that can be computed without external ChemNet weights. When the optional
    ``fcd`` package is unavailable, ``run_evaluation.py`` records this value and flags
    whether a true ChemNet FCD was computed.
    """
    from rdkit.Chem import AllChem, DataStructs

    def _fps(smiles_list: list[str]) -> np.ndarray:
        rows = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=np.float64)
            DataStructs.ConvertToNumpyArray(fp, arr)
            rows.append(arr)
        if len(rows) < 2:
            return np.zeros((0, n_bits), dtype=np.float64)
        return np.stack(rows, axis=0)

    gen = _fps(generated_smiles)
    ref = _fps(reference_smiles)
    if gen.shape[0] < 2 or ref.shape[0] < 2:
        return 0.0
    mu1 = gen.mean(axis=0)
    mu2 = ref.mean(axis=0)
    v1 = gen.var(axis=0) + 1e-6
    v2 = ref.var(axis=0) + 1e-6
    return float(np.sum((mu1 - mu2) ** 2 + v1 + v2 - 2.0 * np.sqrt(v1 * v2)))


def try_compute_chemnet_fcd(generated_smiles: list[str], reference_smiles: list[str]) -> float | None:
    """Return package ChemNet FCD if ``import fcd`` succeeds, else ``None``."""
    try:
        import fcd  # type: ignore

        if hasattr(fcd, "get_fcd"):
            return float(fcd.get_fcd(generated_smiles, reference_smiles))
    except Exception:
        pass
    return None


def compute_kl_divergence_descriptors(
    generated_smiles: list[str],
    reference_smiles: list[str],
    descriptors: list[str],
) -> dict[str, float]:
    from rdkit.Chem import Descriptors

    result = {}
    for name in descriptors:
        fn = getattr(Descriptors, name)
        gen_vals = np.array([fn(Chem.MolFromSmiles(s)) for s in generated_smiles if Chem.MolFromSmiles(s) is not None], dtype=float)
        ref_vals = np.array([fn(Chem.MolFromSmiles(s)) for s in reference_smiles if Chem.MolFromSmiles(s) is not None], dtype=float)
        if len(gen_vals) < 2 or len(ref_vals) < 2:
            result[name] = 0.0
            continue
        xs = np.linspace(min(gen_vals.min(), ref_vals.min()), max(gen_vals.max(), ref_vals.max()), 200)
        gen_pdf = gaussian_kde(gen_vals)(xs)
        ref_pdf = gaussian_kde(ref_vals)(xs)
        gen_pdf = gen_pdf / gen_pdf.sum()
        ref_pdf = ref_pdf / ref_pdf.sum()
        result[name] = float(np.sum(rel_entr(gen_pdf + 1e-12, ref_pdf + 1e-12)))
    return result
