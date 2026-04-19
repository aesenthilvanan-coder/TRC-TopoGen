"""Conditional graph-informed VAE with SELFIES decoding and optional sequential graph decode.

Uses a **GraphTransformerEncoder**, **conditional SELFIES GRU decoder**, and dense **edge adjacency**
heads from ``[z, mol_emb, condition]``. When ``decode_backend`` is ``sequential_graph``, sampling
runs **AtomEdgeSequentialDecoder** (atoms then bonds) with **valence-masked** edge logits each step;
RDKit sanitization is still applied after assembly. Prior-only sampling uses ``free_decode_mol_emb``
in place of an input-graph embedding.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn
from torch_geometric.data import Data

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.validity import sanitize_mol
from trc_topogen.models.generators.graph_vae import ATOM_TYPE_VOCAB, EDGE_TYPE_VOCAB, SELFIESVocabulary
from trc_topogen.models.generators.sequential_graph_decoder import AtomEdgeSequentialDecoder
from trc_topogen.models.molecule_encoders.graph_transformer_encoder import GraphTransformerEncoder


class ConditionalGraphVAE(nn.Module):
    """Graph-encoded latent VAE with conditional SELFIES decoding and validity-aware sampling."""

    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.latent_dim = int(config.model.generator.latent_dim)
        self.condition_dim = int(config.model.generator.condition_dim)
        self.max_nodes = int(config.model.generator.max_nodes)
        self.hidden_dim = int(config.model.generator.hidden_dim)
        self.dropout = float(config.model.generator.dropout)
        self.encoder = GraphTransformerEncoder(config)
        encoder_out = int(config.model.molecule_encoder.graph_transformer.output_dim)
        self.posterior = nn.Sequential(
            nn.Linear(encoder_out + self.condition_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.mu_proj = nn.Linear(self.hidden_dim, self.latent_dim)
        self.logvar_proj = nn.Linear(self.hidden_dim, self.latent_dim)
        self.vocab = SELFIESVocabulary(config)
        self.token_embedding = nn.Embedding(self.vocab.size, self.hidden_dim)
        self.condition_to_hidden = nn.Linear(self.latent_dim + self.condition_dim, self.hidden_dim)
        self.decoder = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
        self.token_head = nn.Linear(self.hidden_dim, self.vocab.size)
        self.featurizer = MolecularFeaturizer(config)
        self.atom_type_vocab = ATOM_TYPE_VOCAB
        self.edge_type_vocab = EDGE_TYPE_VOCAB
        edge_in = self.latent_dim + encoder_out + self.condition_dim
        nn_flat = self.max_nodes * self.max_nodes
        k_edge = len(self.edge_type_vocab)
        self.edge_presence_head = nn.Sequential(
            nn.Linear(edge_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, nn_flat),
        )
        self.edge_type_head = nn.Sequential(
            nn.Linear(edge_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, nn_flat * k_edge),
        )
        self.decode_backend = str(getattr(config.model.generator, "decode_backend", "selfies")).lower()
        self.sequential_graph_train_weight = float(getattr(config.model.generator, "sequential_graph_train_weight", 0.2))
        self.seq_decoder = AtomEdgeSequentialDecoder(
            config, self.latent_dim, self.condition_dim, encoder_out, self.hidden_dim, self.max_nodes
        )
        self.free_decode_mol_emb = nn.Parameter(torch.zeros(encoder_out))

    @staticmethod
    def _bond_type_class_from_edge_attr_row(edge_attr_row: torch.Tensor) -> int:
        """Map leading bond-type one-hot (featurizer) to EDGE_TYPE_VOCAB index."""
        oh = edge_attr_row[:5]
        t = int(oh.argmax().item())
        if float(oh[t].item()) < 0.5:
            return 0
        if t < 4:
            return t + 1
        return 0

    def _latent_from_mol_emb(self, mol_emb: torch.Tensor, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        posterior_input = torch.cat([mol_emb, condition], dim=-1)
        hidden = self.posterior(posterior_input)
        return self.mu_proj(hidden), self.logvar_proj(hidden)

    def encode(self, data: Data, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mol_emb, _ = self.encoder(data)
        return self._latent_from_mol_emb(mol_emb, condition)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _decode_logits(self, z: torch.Tensor, condition: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        teacher_input = tokens[:, :-1]
        embeddings = self.token_embedding(teacher_input)
        hidden0 = self.condition_to_hidden(torch.cat([z, condition], dim=-1)).unsqueeze(0)
        outputs, _ = self.decoder(embeddings, hidden0)
        return self.token_head(outputs)

    def _symmetrize(self, t: torch.Tensor) -> torch.Tensor:
        return (t + t.transpose(1, 2)) * 0.5

    @staticmethod
    def _batch_ptr(data: Data, batch_vec: torch.Tensor, device: torch.device) -> torch.Tensor:
        p = getattr(data, "ptr", None)
        if p is not None:
            return p.to(device=device)
        num_graphs = int(batch_vec.max()) + 1 if batch_vec.numel() else 1
        counts = torch.bincount(batch_vec, minlength=num_graphs).to(device)
        return torch.cat([torch.zeros(1, device=device, dtype=torch.long), counts.cumsum(0)])

    def _build_edge_supervision(self, data: Data, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n_max = self.max_nodes
        presence = torch.zeros(batch_size, n_max, n_max, device=device)
        etype = torch.zeros(batch_size, n_max, n_max, dtype=torch.long, device=device)
        if data.edge_index.numel() == 0 or data.edge_attr is None or data.edge_attr.numel() == 0:
            return presence, etype

        ei = data.edge_index
        ea = data.edge_attr
        if getattr(data, "batch", None) is not None:
            batch_vec = data.batch
            ptr = self._batch_ptr(data, batch_vec, device)
        else:
            batch_vec = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
            ptr = torch.tensor([0, data.num_nodes], dtype=torch.long, device=device)

        seen: set[tuple[int, int, int]] = set()
        for e in range(ei.size(1)):
            gi = int(ei[0, e])
            gj = int(ei[1, e])
            if gi == gj:
                continue
            bi = int(batch_vec[gi])
            if int(batch_vec[gj]) != bi:
                continue
            li = gi - int(ptr[bi])
            lj = gj - int(ptr[bi])
            if li >= n_max or lj >= n_max:
                continue
            a, b = (li, lj) if li < lj else (lj, li)
            key = (bi, a, b)
            if key in seen:
                continue
            seen.add(key)
            bond_cls = self._bond_type_class_from_edge_attr_row(ea[e])
            if bond_cls > 0:
                presence[bi, li, lj] = 1.0
                presence[bi, lj, li] = 1.0
                etype[bi, li, lj] = bond_cls
                etype[bi, lj, li] = bond_cls
        return presence, etype

    def forward(self, data: Data, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        smiles_list = data.smiles if isinstance(data.smiles, list) else [data.smiles]
        tokens = self.vocab.batch_encode(smiles_list, device=condition.device)
        mol_emb, _ = self.encoder(data)
        mu, log_var = self._latent_from_mol_emb(mol_emb, condition)
        z = self.reparameterize(mu, log_var)
        token_logits = self._decode_logits(z, condition, tokens)
        token_targets = tokens[:, 1:]
        batch_size = tokens.size(0)
        dec = torch.cat([z, mol_emb, condition], dim=-1)
        nn_flat = self.max_nodes * self.max_nodes
        k_edge = len(self.edge_type_vocab)
        edge_presence_logits = self._symmetrize(self.edge_presence_head(dec).view(batch_size, self.max_nodes, self.max_nodes))
        edge_type_logits = self._symmetrize(
            self.edge_type_head(dec).view(batch_size, self.max_nodes, self.max_nodes, k_edge)
        )
        edge_presence_target, edge_type_target = self._build_edge_supervision(data, batch_size, condition.device)
        stop_logits = token_logits[..., self.vocab.eos_id]
        stop_target = (token_targets == self.vocab.eos_id).float()
        out: dict[str, torch.Tensor] = {
            "recon_atom_types_logits": token_logits,
            "recon_atom_types_target": token_targets,
            "recon_edge_presence_logits": edge_presence_logits,
            "recon_edge_presence_target": edge_presence_target,
            "recon_edge_types_logits": edge_type_logits,
            "recon_edge_types_target": edge_type_target,
            "recon_stop_logits": stop_logits,
            "recon_stop_target": stop_target,
            "mu": mu,
            "log_var": log_var,
            "latent_z": z,
        }
        if self.sequential_graph_train_weight > 0.0:
            atom_tgt, edge_tgt = self.seq_decoder.supervision_from_batch(data)
            out["sequential_aux_loss"] = self.seq_decoder.forward_train(z, condition, mol_emb, atom_tgt, edge_tgt)
        return out

    def sequence_log_prob(self, smiles_list: list[str], condition: torch.Tensor) -> torch.Tensor:
        mols = [self.featurizer.smiles_to_mol(smiles) for smiles in smiles_list]
        graphs = [self.featurizer.mol_to_graph(mol) for mol in mols if mol is not None]
        if not graphs:
            return torch.full((len(smiles_list),), -20.0, device=condition.device)
        from torch_geometric.data import Batch

        batch = Batch.from_data_list(graphs).to(condition.device)
        batch.smiles = [smiles for smiles, mol in zip(smiles_list, mols) if mol is not None]
        cond = condition[: len(graphs)]
        tokens = self.vocab.batch_encode(batch.smiles, device=condition.device)
        mu, log_var = self.encode(batch, cond)
        z = mu
        logits = self._decode_logits(z, cond, tokens)
        log_probs = -F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tokens[:, 1:].reshape(-1),
            ignore_index=self.vocab.pad_id,
            reduction="none",
        ).reshape(tokens.size(0), -1).sum(dim=-1)
        result = torch.full((len(smiles_list),), -20.0, device=condition.device)
        valid_idx = [idx for idx, mol in enumerate(mols) if mol is not None]
        result[torch.tensor(valid_idx, device=condition.device)] = log_probs
        return result

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> list[Optional[str]]:
        if self.decode_backend == "sequential_graph":
            mol_ctx = self.free_decode_mol_emb.unsqueeze(0).expand(z.size(0), -1)
            return self.seq_decoder.sample_molecules(z, condition, mol_ctx)
        hidden = self.condition_to_hidden(torch.cat([z, condition], dim=-1)).unsqueeze(0)
        current = torch.full((z.size(0), 1), self.vocab.bos_id, dtype=torch.long, device=z.device)
        finished = torch.zeros(z.size(0), dtype=torch.bool, device=z.device)
        sequences = [[] for _ in range(z.size(0))]
        for _ in range(self.vocab.max_length - 1):
            emb = self.token_embedding(current[:, -1:])
            output, hidden = self.decoder(emb, hidden)
            logits = self.token_head(output[:, -1, :])
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
            current = torch.cat([current, next_token.unsqueeze(-1)], dim=1)
            for i, token_id in enumerate(next_token.tolist()):
                if not finished[i]:
                    sequences[i].append(token_id)
                    if token_id == self.vocab.eos_id:
                        finished[i] = True
            if finished.all():
                break
        smiles_list = []
        for token_ids in sequences:
            smiles = self.vocab.decode_ids(token_ids)
            if not smiles:
                smiles_list.append(None)
                continue
            from rdkit import Chem

            mol = sanitize_mol(Chem.MolFromSmiles(smiles))
            smiles_list.append(smiles if mol is not None else None)
        return smiles_list

    def generate(
        self,
        n: int,
        condition: torch.Tensor,
        temperature: float = 1.0,
        max_attempts_multiplier: int = 3,
    ) -> list[str]:
        valid = []
        attempts = 0
        while len(valid) < n and attempts < n * max_attempts_multiplier:
            batch_n = min(n - len(valid), max(1, condition.size(0)))
            z = torch.randn(batch_n, self.latent_dim, device=condition.device) * temperature
            decoded = self.decode(z, condition[:batch_n])
            for smiles in decoded:
                if smiles and smiles not in valid:
                    valid.append(smiles)
            attempts += batch_n
        return valid[:n]
