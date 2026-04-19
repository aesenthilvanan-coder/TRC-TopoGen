"""Sequential heavy-atom enumeration + edge addition with valence-masked edge actions."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from rdkit import Chem
from torch_geometric.data import Data

from trc_topogen.chemistry.validity import sanitize_mol
from trc_topogen.models.generators.graph_vae import ATOM_TYPE_VOCAB

_MAX_VALENCE: dict[str, int] = {
    "C": 4,
    "N": 3,
    "O": 2,
    "F": 1,
    "P": 5,
    "S": 6,
    "Cl": 1,
    "Br": 1,
    "I": 1,
}

_BOND_ORDER: dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 1}

_RDKIT_BOND = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}


def bond_type_class_from_edge_attr_row(edge_attr_row: torch.Tensor) -> int:
    oh = edge_attr_row[:5]
    t = int(oh.argmax().item())
    if float(oh[t].item()) < 0.5:
        return 0
    if t < 4:
        return t + 1
    return 0


def _symbol_from_atom_x(x_row: torch.Tensor) -> str:
    from trc_topogen.chemistry.featurizer import ATOM_SYMBOLS

    d = len(ATOM_SYMBOLS) + 1
    oh = x_row[:d]
    si = int(oh.argmax().item())
    if si < len(ATOM_SYMBOLS):
        return ATOM_SYMBOLS[si]
    return "C"


def symbol_to_atom_class(sym: str) -> int:
    if sym in ATOM_TYPE_VOCAB[:-1]:
        return ATOM_TYPE_VOCAB.index(sym)
    return 0


def ravel_pair(i: int, j: int, n_max: int) -> int:
    assert 0 <= i < j < n_max
    idx = 0
    for ii in range(i):
        idx += n_max - 1 - ii
    idx += j - i - 1
    return idx


def unravel_pair(p: int, n_max: int) -> tuple[int, int]:
    for i in range(n_max):
        row = n_max - 1 - i
        if p < row:
            return i, i + 1 + p
        p -= row
    raise ValueError("pair index out of range")


def max_num_pairs(n_max: int) -> int:
    return n_max * (n_max - 1) // 2


def _remaining_valence(symbols: list[str], adj: torch.Tensor, i: int, n: int) -> int:
    cap = _MAX_VALENCE.get(symbols[i], 4)
    used = 0
    for k in range(n):
        bt = int(adj[i, k].item())
        if bt > 0:
            used += _BOND_ORDER[bt]
    return cap - used


class AtomEdgeSequentialDecoder(nn.Module):
    """Atoms via GRU + edges via GRU; valence masks illegal edge logits during sampling."""

    stop_atom_id: int
    num_bond_classes: int
    edge_stop_id: int

    def __init__(self, config: DictConfig, latent_dim: int, condition_dim: int, encoder_out: int, hidden_dim: int, max_nodes: int):
        super().__init__()
        self.max_nodes = max_nodes
        self.hidden_dim = hidden_dim
        self.stop_atom_id = ATOM_TYPE_VOCAB.index("STOP")
        self.num_bond_classes = 4
        self.num_atom_classes = len(ATOM_TYPE_VOCAB)
        ctx_dim = latent_dim + condition_dim + encoder_out
        self.ctx = nn.Linear(ctx_dim, hidden_dim)
        self.atom_start = nn.Parameter(torch.zeros(hidden_dim))
        self.atom_emb = nn.Embedding(self.num_atom_classes, hidden_dim)
        self.atom_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.atom_logits = nn.Linear(hidden_dim, self.num_atom_classes)
        self.edge_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.max_pairs = max_num_pairs(max_nodes)
        self.edge_action_dim = self.max_pairs * self.num_bond_classes + 1
        self.edge_stop_id = self.edge_action_dim - 1
        self.edge_logits = nn.Linear(hidden_dim, self.edge_action_dim)
        self.edge_prev_proj = nn.Linear(self.edge_action_dim, hidden_dim, bias=False)
        self.edge_start = nn.Parameter(torch.zeros(hidden_dim))
        self.max_edge_steps = int(getattr(config.model.generator, "sequential_max_edge_steps", max_nodes * 3))

    def ctx_vec(self, z: torch.Tensor, cond: torch.Tensor, mol_emb: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.ctx(torch.cat([z, cond, mol_emb], dim=-1)))

    def forward_train(
        self, z: torch.Tensor, cond: torch.Tensor, mol_emb: torch.Tensor, atom_tgt: torch.Tensor, edge_tgt: torch.Tensor
    ) -> torch.Tensor:
        B = z.size(0)
        ctx0 = self.ctx_vec(z, cond, mol_emb)
        h = torch.zeros(B, self.hidden_dim, device=z.device, dtype=z.dtype)
        inp = self.atom_start.unsqueeze(0).expand(B, -1) + ctx0
        atom_loss = z.new_zeros(())
        for t in range(atom_tgt.size(1)):
            h = self.atom_cell(inp, h)
            logits = self.atom_logits(h)
            atom_loss = atom_loss + F.cross_entropy(logits, atom_tgt[:, t], ignore_index=-100)
            nxt = atom_tgt[:, t].clone()
            nxt = nxt.clamp(min=0)
            inp = self.atom_emb(nxt) + ctx0

        h_e = torch.zeros(B, self.hidden_dim, device=z.device, dtype=z.dtype)
        inp_e = self.edge_start.unsqueeze(0).expand(B, -1) + ctx0
        edge_loss = z.new_zeros(())
        for t in range(edge_tgt.size(1)):
            h_e = self.edge_cell(inp_e, h_e)
            elog = self.edge_logits(h_e)
            edge_loss = edge_loss + F.cross_entropy(elog, edge_tgt[:, t], ignore_index=-100)
            nxt_e = edge_tgt[:, t].clamp(min=0, max=self.edge_action_dim - 1)
            oh = F.one_hot(nxt_e, num_classes=self.edge_action_dim).to(z.dtype)
            inp_e = self.edge_prev_proj(oh) + ctx0
        return atom_loss + edge_loss

    def _mask_edge_logits(
        self, logits: torch.Tensor, symbols: list[str], adj: torch.Tensor, n: int
    ) -> torch.Tensor:
        out = logits.clone()
        for a in range(self.edge_action_dim):
            if a == self.edge_stop_id:
                continue
            pidx = a // self.num_bond_classes
            bt = a % self.num_bond_classes + 1
            need = _BOND_ORDER[bt]
            i, j = unravel_pair(pidx, self.max_nodes)
            if i >= n or j >= n or int(adj[i, j].item()) != 0:
                out[..., a] = -1e9
                continue
            ri = _remaining_valence(symbols, adj, i, n)
            rj = _remaining_valence(symbols, adj, j, n)
            if ri < need or rj < need:
                out[..., a] = -1e9
        return out

    def sample_molecules(
        self,
        z: torch.Tensor,
        cond: torch.Tensor,
        mol_emb: torch.Tensor,
        temperature: float = 1.0,
        atom_temperature: float = 1.0,
    ) -> list[Optional[str]]:
        B = z.size(0)
        device = z.device
        results: list[Optional[str]] = []
        for b in range(B):
            ctx0 = self.ctx_vec(z[b : b + 1], cond[b : b + 1], mol_emb[b : b + 1]).squeeze(0)
            h = torch.zeros(self.hidden_dim, device=device, dtype=z.dtype)
            inp = self.atom_start + ctx0
            symbols: list[str] = []
            for _ in range(self.max_nodes):
                h = self.atom_cell(inp, h)
                logits = self.atom_logits(h) / max(atom_temperature, 1e-6)
                tok = int(torch.distributions.Categorical(logits=logits).sample().item())
                if tok == self.stop_atom_id:
                    break
                sym = ATOM_TYPE_VOCAB[tok] if tok < len(ATOM_TYPE_VOCAB) else "C"
                if sym == "STOP":
                    break
                symbols.append(sym)
                inp = self.atom_emb(torch.tensor([tok], device=device)).squeeze(0) + ctx0

            n = len(symbols)
            if n == 0:
                results.append(None)
                continue

            adj = torch.zeros(self.max_nodes, self.max_nodes, dtype=torch.long, device=device)
            h_e = torch.zeros(self.hidden_dim, device=device, dtype=z.dtype)
            inp_e = self.edge_start + ctx0
            for _ in range(self.max_edge_steps):
                h_e = self.edge_cell(inp_e, h_e)
                elog = self.edge_logits(h_e)
                elog = self._mask_edge_logits(elog, symbols, adj, n) / max(temperature, 1e-6)
                act = int(torch.distributions.Categorical(logits=elog).sample().item())
                if act == self.edge_stop_id:
                    break
                pidx = act // self.num_bond_classes
                bt = act % self.num_bond_classes + 1
                need = _BOND_ORDER[bt]
                i, j = unravel_pair(pidx, self.max_nodes)
                if i >= n or j >= n or int(adj[i, j].item()) != 0:
                    oh = F.one_hot(torch.tensor([act], device=device), self.edge_action_dim).float()
                    inp_e = self.edge_prev_proj(oh).squeeze(0) + ctx0
                    continue
                if _remaining_valence(symbols, adj, i, n) < need or _remaining_valence(symbols, adj, j, n) < need:
                    oh = F.one_hot(torch.tensor([act], device=device), self.edge_action_dim).float()
                    inp_e = self.edge_prev_proj(oh).squeeze(0) + ctx0
                    continue
                adj[i, j] = bt
                adj[j, i] = bt
                oh = F.one_hot(torch.tensor([act], device=device), self.edge_action_dim).float()
                inp_e = self.edge_prev_proj(oh).squeeze(0) + ctx0

            rw = Chem.RWMol()
            idx_map: list[int] = []
            for sym in symbols:
                idx_map.append(rw.AddAtom(Chem.Atom(sym)))
            for i in range(n):
                for j in range(i + 1, n):
                    bt = int(adj[i, j].item())
                    if bt <= 0:
                        continue
                    a, bb = idx_map[i], idx_map[j]
                    if rw.GetBondBetweenAtoms(a, bb) is not None:
                        continue
                    rw.AddBond(a, bb, _RDKIT_BOND[bt])
            cm = rw.GetMol()
            cm = sanitize_mol(cm)
            results.append(Chem.MolToSmiles(cm) if cm is not None else None)
        return results

    def supervision_from_batch(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        device = data.x.device
        if getattr(data, "batch", None) is None:
            B = 1
            ptr_cpu = [0, data.num_nodes]
        else:
            B = int(data.num_graphs)
            batch_vec = data.batch
            ptr_t = getattr(data, "ptr", None)
            if ptr_t is None:
                ng = int(batch_vec.max()) + 1 if batch_vec.numel() else 1
                c = torch.bincount(batch_vec, minlength=ng).to(device)
                ptr_t = torch.cat([torch.zeros(1, device=device, dtype=torch.long), c.cumsum(0)])
            ptr_cpu = ptr_t.cpu().tolist()

        ta = self.max_nodes + 1
        atom_tgt = torch.full((B, ta), -100, dtype=torch.long, device=device)
        for g in range(B):
            s, e = int(ptr_cpu[g]), int(ptr_cpu[g + 1])
            n_eff = min(e - s, self.max_nodes)
            for k in range(n_eff):
                sym = _symbol_from_atom_x(data.x[s + k])
                atom_tgt[g, k] = symbol_to_atom_class(sym)
            atom_tgt[g, n_eff] = self.stop_atom_id

        max_e = min(self.max_edge_steps, self.edge_action_dim)
        edge_tgt = torch.full((B, max_e), -100, dtype=torch.long, device=device)
        ei = data.edge_index
        ea = data.edge_attr
        if getattr(data, "batch", None) is not None:
            batch_vec = data.batch
        else:
            batch_vec = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

        if ei.numel() == 0 or ea is None or ea.numel() == 0:
            for g in range(B):
                edge_tgt[g, 0] = self.edge_stop_id
            return atom_tgt, edge_tgt

        for g in range(B):
            s, e = int(ptr_cpu[g]), int(ptr_cpu[g + 1])
            n = min(e - s, self.max_nodes)
            bonds: list[tuple[int, int, int]] = []
            seen: set[tuple[int, int]] = set()
            for ed in range(ei.size(1)):
                gi = int(ei[0, ed])
                gj = int(ei[1, ed])
                if int(batch_vec[gi]) != g:
                    continue
                if gi > gj:
                    continue
                li = gi - s
                lj = gj - s
                if li >= n or lj >= n:
                    continue
                a, bb = (li, lj) if li < lj else (lj, li)
                if (a, bb) in seen:
                    continue
                seen.add((a, bb))
                btype = bond_type_class_from_edge_attr_row(ea[ed])
                if btype > 0:
                    bonds.append((a, bb, btype))
            bonds.sort()
            pos = 0
            for a, bb, btype in bonds:
                if pos >= max_e - 1:
                    break
                idx = ravel_pair(a, bb, self.max_nodes) * self.num_bond_classes + (btype - 1)
                edge_tgt[g, pos] = idx
                pos += 1
            if pos == 0:
                edge_tgt[g, 0] = self.edge_stop_id
            else:
                edge_tgt[g, pos] = self.edge_stop_id
        return atom_tgt, edge_tgt
