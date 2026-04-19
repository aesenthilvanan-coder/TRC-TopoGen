"""Integrated-gradients atom attribution for graph-based predictions."""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Data


class AtomAttribution:
    """Compute per-atom integrated-gradient saliency for graph predictors."""

    def __init__(self, model, n_steps: int = 50):
        self.model = model
        self.n_steps = n_steps

    def attribute(self, mol_graph: Data, context: torch.Tensor, target_id: torch.Tensor, output_head: str) -> np.ndarray:
        graph = mol_graph.clone()
        graph.batch = getattr(graph, "batch", torch.zeros(graph.x.size(0), dtype=torch.long, device=graph.x.device))
        baseline = torch.zeros_like(graph.x)
        total_grad = torch.zeros_like(graph.x)
        for alpha in torch.linspace(0, 1, self.n_steps, device=graph.x.device):
            x = baseline + alpha * (graph.x - baseline)
            x.requires_grad_(True)
            graph.x = x
            outputs = self.model(graph, context, target_id)
            pred = outputs[output_head].sum()
            pred.backward(retain_graph=True)
            total_grad += x.grad.detach()
            self.model.zero_grad(set_to_none=True)
        ig = (graph.x.detach() - baseline) * total_grad / self.n_steps
        atom_scores = ig.norm(dim=-1).detach().cpu().numpy()
        if atom_scores.max() > 0:
            atom_scores = atom_scores / atom_scores.max()
        return atom_scores

    def visualize(self, mol: Chem.Mol, attributions: np.ndarray) -> str:
        drawer = rdMolDraw2D.MolDraw2DSVG(400, 300)
        colors = {
            idx: (float(score), 0.0, float(1.0 - score))
            for idx, score in enumerate(attributions.tolist())
        }
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(range(mol.GetNumAtoms())), highlightAtomColors=colors)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
