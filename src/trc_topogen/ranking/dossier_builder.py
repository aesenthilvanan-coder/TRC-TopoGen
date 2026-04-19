"""Build structured machine- and human-readable dossiers for ranked candidates."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, QED, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from trc_topogen.chemistry.filters import ChemistryFilter, calculate_sa_score


class DossierBuilder:
    """Assemble per-candidate chemical, predictive, and interpretability evidence into a dossier."""

    def __init__(self, chemistry_filter: ChemistryFilter):
        self.chemistry_filter = chemistry_filter

    def _mol_svg(self, mol: Chem.Mol) -> str:
        drawer = rdMolDraw2D.MolDraw2DSVG(350, 250)
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    def build_dossier(
        self,
        smiles: str,
        all_scores: dict[str, Any],
        bias_predictor,
        featurizer,
        attributor,
        context_attributor,
        feature_names: list[str],
    ) -> dict[str, Any]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for dossier: {smiles}")
        filter_df = self.chemistry_filter.filter_batch([smiles]).iloc[0].to_dict()
        graph = featurizer.mol_to_graph(mol)
        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
        target_id_value = int(all_scores.get("target_id", 0))
        graph.target_id = torch.tensor(target_id_value, dtype=torch.long)
        atom_svg = None
        try:
            context = torch.zeros(1, 32, dtype=torch.float32)
            atom_attr = attributor.attribute(graph, context, torch.tensor([target_id_value], dtype=torch.long), "bias_ratio")
            atom_svg = attributor.visualize(mol, atom_attr)
        except Exception:
            atom_svg = None
        chemistry_alerts = {
            "failed_hard_filters": filter_df.get("failed_hard_filters"),
            "soft_warnings": filter_df.get("soft_warnings"),
        }
        lipinski_pass = {
            "mw": rdMolDescriptors.CalcExactMolWt(mol) <= 500.0,
            "clogp": Crippen.MolLogP(mol) <= 5.0,
            "hbd": rdMolDescriptors.CalcNumHBD(mol) <= 5,
            "hba": rdMolDescriptors.CalcNumHBA(mol) <= 10,
        }
        veber_pass = {
            "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol) <= 10,
            "tpsa": rdMolDescriptors.CalcTPSA(mol) <= 140.0,
        }
        dossier = {
            "compound_id": all_scores.get("compound_id", f"generated_{abs(hash(smiles))}"),
            "canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
            "inchi": Chem.MolToInchi(mol),
            "inchikey": Chem.MolToInchiKey(mol),
            "structure_svg": self._mol_svg(mol),
            "physicochemical_properties": {
                "molecular_weight": rdMolDescriptors.CalcExactMolWt(mol),
                "clogp": Crippen.MolLogP(mol),
                "tpsa": rdMolDescriptors.CalcTPSA(mol),
                "hbd": rdMolDescriptors.CalcNumHBD(mol),
                "hba": rdMolDescriptors.CalcNumHBA(mol),
                "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
                "rings": rdMolDescriptors.CalcNumRings(mol),
            },
            "drug_likeness": {
                "qed": QED.qed(mol),
                "sa_score": calculate_sa_score(mol),
                "lipinski_pass": lipinski_pass,
                "veber_pass": veber_pass,
            },
            "chemistry_alerts": chemistry_alerts,
            "topoisomerase_predictions": {
                "top1_activity_prob": all_scores.get("top1_activity_prob", all_scores.get("topo_bind_prob")),
                "top2a_activity_prob": all_scores.get("top2a_activity_prob"),
                "cleavage_complex_stabilization_prob": all_scores.get("trap_prob"),
            },
            "bias_predictions": {
                "hotspot_trap_prob_mean": all_scores.get("hotspot_trap_prob_mean", all_scores.get("hotspot_trap_prob")),
                "hotspot_trap_prob_std": all_scores.get("hotspot_trap_prob_std"),
                "neutral_trap_prob_mean": all_scores.get("neutral_trap_prob_mean", all_scores.get("neutral_trap_prob")),
                "neutral_trap_prob_std": all_scores.get("neutral_trap_prob_std"),
                "bias_ratio_mean": all_scores.get("bias_ratio_mean", all_scores.get("bias_ratio")),
                "bias_ratio_std": all_scores.get("bias_ratio_std", all_scores.get("bias_ratio_uncertainty")),
                "confidence_adjusted_rank": all_scores.get("rank_score"),
            },
            "docking_results": {
                "vina_score": all_scores.get("docking_score"),
                "rescored_vina_score": all_scores.get("rescored_docking_score"),
                "key_interactions": all_scores.get("interaction_features"),
            },
            "novelty_analysis": {
                "novelty_score": all_scores.get("novelty_score"),
                "nearest_known_similarity": all_scores.get("nearest_known_similarity"),
                "most_similar_training_smiles": all_scores.get("most_similar_training_smiles"),
                "scaffold_novelty": all_scores.get("scaffold_novelty"),
            },
            "atom_attribution_svg": atom_svg,
            "context_feature_summary": all_scores.get("context_feature_summary", []),
            "chemistry_filters": filter_df,
            "scores": all_scores,
        }
        dossier["rationale"] = self._generate_rationale(dossier)
        return dossier

    def _generate_rationale(self, dossier: dict[str, Any]) -> str:
        score_block = dossier.get("scores", {})
        bias = score_block.get("bias_ratio_mean", score_block.get("bias_ratio", 0.0))
        unc = score_block.get("bias_ratio_std", score_block.get("bias_ratio_uncertainty", 0.0))
        topo = score_block.get("topo_bind_prob", 0.0)
        trap = score_block.get("trap_prob", 0.0)
        novelty = score_block.get("novelty_score", 0.0)
        druglike = dossier.get("drug_likeness", {})
        qed = druglike.get("qed", 0.0)
        sa = druglike.get("sa_score", 10.0)
        return (
            f"This candidate combines predicted topoisomerase engagement (activity {topo:.2f}, trap {trap:.2f}) "
            f"with a context-bias estimate of {bias:.2f} and reported uncertainty {unc:.2f}. "
            f"It remains chemically plausible by proxy heuristics (QED {qed:.2f}, SA {sa:.2f}) and has novelty score {novelty:.2f}. "
            f"The TRC-selectivity framing is not proof of in vivo TRC preference: it is proxy-supervised, model-uncertainty-aware, "
            f"and must be validated experimentally (spec Part 24 §6)."
        )
