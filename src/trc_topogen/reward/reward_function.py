"""Multi-objective reward function for RL-based molecule optimization."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from omegaconf import DictConfig
from rdkit import Chem
from torch import nn
from torch_geometric.data import Batch, Data

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.filters import ChemistryFilter, calculate_sa_score
from trc_topogen.chemistry.scaffold import get_murcko_scaffold
from trc_topogen.chemistry.similarity import nearest_neighbor_similarity
from trc_topogen.reward.reward_components import druglike_score


class RewardFunction:
    """Compute weighted reward components for generated molecules under a target genomic context."""

    def __init__(
        self,
        activity_predictor: nn.Module,
        trap_predictor: nn.Module,
        toxicity_predictor: nn.Module,
        bias_predictor: nn.Module,
        featurizer: MolecularFeaturizer,
        chemistry_filter: ChemistryFilter,
        reference_fps: np.ndarray,
        config: DictConfig,
    ):
        self.activity_predictor = activity_predictor
        self.trap_predictor = trap_predictor
        self.toxicity_predictor = toxicity_predictor
        self.bias_predictor = bias_predictor
        self.featurizer = featurizer
        self.chemistry_filter = chemistry_filter
        self.reference_fps = list(reference_fps) if reference_fps is not None else []
        self.config = config
        self.running_stats = defaultdict(lambda: {"mean": 0.0, "std": 1.0, "count": 0})
        target_name = getattr(getattr(config, "experiment", {}), "target", "TOP1")
        self.target_id = int(config.model.target_encoder.targets.get(target_name, 0))

    def _normalize_component(self, scores: torch.Tensor, key: str) -> torch.Tensor:
        stats = self.running_stats[key]
        mean = float(scores.mean().item()) if scores.numel() else 0.0
        std = float(scores.std().item()) if scores.numel() > 1 else 1.0
        ema = 0.9
        stats["mean"] = ema * stats["mean"] + (1 - ema) * mean
        stats["std"] = ema * stats["std"] + (1 - ema) * max(std, 1e-6)
        normalized = (scores - stats["mean"]) / max(stats["std"], 1e-6)
        return normalized.clamp(-3.0, 3.0)

    def _graphs_from_smiles(self, smiles_list: list[str]) -> tuple[list[Data | None], list[Chem.Mol | None]]:
        graphs = []
        mols = []
        for smiles in smiles_list:
            mol = self.featurizer.smiles_to_mol(smiles)
            mols.append(mol)
            graphs.append(self.featurizer.mol_to_graph(mol) if mol is not None else None)
        return graphs, mols

    def compute_topo_score(self, graphs: list[Data]) -> torch.Tensor:
        batch = Batch.from_data_list(graphs)
        outputs = self.activity_predictor(batch)
        return torch.sigmoid(outputs["logits"])

    def compute_trap_score(self, graphs: list[Data]) -> torch.Tensor:
        batch = Batch.from_data_list(graphs)
        outputs = self.trap_predictor(batch)
        return torch.sigmoid(outputs["logits"])

    def compute_bias_score(self, graphs: list[Data], context: torch.Tensor) -> torch.Tensor:
        batch = Batch.from_data_list(graphs)
        target_ids = torch.full((batch.num_graphs,), self.target_id, dtype=torch.long, device=context.device)
        context_input = context[:, : int(self.config.model.context_encoder.input_dim)]
        outputs = self.bias_predictor(batch.to(context.device), context_input, target_ids)
        return torch.sigmoid(outputs["bias_ratio"])

    def compute_tox_score(self, graphs: list[Data]) -> torch.Tensor:
        batch = Batch.from_data_list(graphs)
        outputs = self.toxicity_predictor(batch)
        return torch.sigmoid(outputs["logits"])

    def compute_druglike_score(self, mols: list[Chem.Mol]) -> torch.Tensor:
        return torch.tensor([druglike_score(mol) for mol in mols], dtype=torch.float32)

    def compute_novelty_score(self, fps: list[np.ndarray]) -> torch.Tensor:
        values = []
        for fp in fps:
            similarity = nearest_neighbor_similarity(fp, self.reference_fps)
            values.append(1.0 - similarity)
        return torch.tensor(values, dtype=torch.float32)

    def compute_diversity_score(self, fps: list[np.ndarray]) -> torch.Tensor:
        values = []
        for idx, fp in enumerate(fps):
            similarities = []
            for jdx, other in enumerate(fps):
                if idx == jdx:
                    continue
                similarities.append(nearest_neighbor_similarity(fp, [other]))
            if not similarities:
                values.append(1.0)
            else:
                k = min(5, len(similarities))
                values.append(1.0 - float(np.mean(sorted(similarities, reverse=True)[:k])))
        return torch.tensor(values, dtype=torch.float32)

    def compute_reward(
        self,
        smiles_list: list[str],
        condition: torch.Tensor,
        return_components: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        filter_df = self.chemistry_filter.filter_batch(smiles_list)
        graphs, mols = self._graphs_from_smiles(smiles_list)
        rewards = torch.full((len(smiles_list),), -1.0, dtype=torch.float32, device=condition.device)
        components: dict[str, torch.Tensor] = {
            "validity": torch.tensor(filter_df["passes_hard"].astype(float).values, device=condition.device),
        }
        valid_indices = [idx for idx, row in filter_df.iterrows() if row["passes_hard"] and graphs[idx] is not None]
        if not valid_indices:
            return rewards, components if return_components else None
        valid_graphs = [graphs[idx].to(condition.device) for idx in valid_indices]
        valid_mols = [mols[idx] for idx in valid_indices]
        valid_filter_df = filter_df.iloc[valid_indices].reset_index(drop=True)
        topo = self.compute_topo_score(valid_graphs).to(condition.device)
        trap = self.compute_trap_score(valid_graphs).to(condition.device)
        bias = self.compute_bias_score(valid_graphs, condition[: len(valid_graphs)]).to(condition.device)
        tox = self.compute_tox_score(valid_graphs).to(condition.device)
        drug = self.compute_druglike_score(valid_mols).to(condition.device)
        fps = [self.featurizer.mol_to_fingerprint(mol) for mol in valid_mols]
        novelty = self.compute_novelty_score(fps).to(condition.device)
        diversity = self.compute_diversity_score(fps).to(condition.device)

        component_map = {
            "topo_binding": topo,
            "cleavage_trap": trap,
            "trc_bias": bias,
            "global_tox": tox,
            "druglike": drug,
            "novelty": novelty,
            "diversity": diversity,
        }
        normalized = {
            key: self._normalize_component(value, key) if self.config.reward.normalization.method == "zscore" else value
            for key, value in component_map.items()
        }
        weights = self.config.reward.weights
        total = (
            float(weights.topo_binding) * normalized["topo_binding"]
            + float(weights.cleavage_trap) * normalized["cleavage_trap"]
            + float(weights.trc_bias) * normalized["trc_bias"]
            + float(weights.global_tox) * normalized["global_tox"]
            + float(weights.druglike) * normalized["druglike"]
            + float(weights.novelty) * normalized["novelty"]
            + float(weights.diversity) * normalized["diversity"]
        )
        thresholds = self.config.reward.thresholds
        for local_idx, mol in enumerate(valid_mols):
            if component_map["topo_binding"][local_idx] < float(thresholds.min_topo_binding):
                total[local_idx] = -1.0
            if float(valid_filter_df.loc[local_idx, "qed"]) < float(thresholds.min_qed):
                total[local_idx] = -1.0
            if float(valid_filter_df.loc[local_idx, "sa"]) > float(thresholds.max_sa):
                total[local_idx] = -1.0
        for local_idx, global_idx in enumerate(valid_indices):
            rewards[global_idx] = total[local_idx]
        if return_components:
            for key, value in component_map.items():
                component_tensor = torch.zeros_like(rewards)
                for local_idx, global_idx in enumerate(valid_indices):
                    component_tensor[global_idx] = value[local_idx]
                components[key] = component_tensor
            return rewards, components
        return rewards, None
