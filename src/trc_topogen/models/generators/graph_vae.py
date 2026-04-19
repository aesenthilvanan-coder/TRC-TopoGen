"""Shared vocabulary and sequence helpers for graph-conditioned variational generators."""

from __future__ import annotations

import selfies as sf
import torch
from omegaconf import DictConfig


ATOM_TYPE_VOCAB = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "STOP"]
EDGE_TYPE_VOCAB = ["no_edge", "single", "double", "triple", "aromatic"]


class SELFIESVocabulary:
    """Fixed SELFIES vocabulary used by generator decoders and checkpoint metadata."""

    def __init__(self, config: DictConfig):
        self.max_length = int(config.model.generator.max_selfies_length)
        base_tokens = sorted(sf.get_semantic_robust_alphabet())
        self.tokens = ["[PAD]", "[BOS]", "[EOS]"] + base_tokens
        self.token_to_id = {token: idx for idx, token in enumerate(self.tokens)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        self.pad_id = self.token_to_id["[PAD]"]
        self.bos_id = self.token_to_id["[BOS]"]
        self.eos_id = self.token_to_id["[EOS]"]

    @property
    def size(self) -> int:
        return len(self.tokens)

    def encode_smiles(self, smiles: str) -> list[int]:
        selfies = sf.encoder(smiles)
        tokens = list(sf.split_selfies(selfies))
        ids = [self.bos_id] + [self.token_to_id.get(token, self.pad_id) for token in tokens] + [self.eos_id]
        ids = ids[: self.max_length]
        ids.extend([self.pad_id] * max(0, self.max_length - len(ids)))
        return ids

    def decode_ids(self, ids: list[int]) -> str | None:
        tokens = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in {self.pad_id, self.bos_id}:
                continue
            tokens.append(self.id_to_token.get(int(idx), "[PAD]"))
        try:
            return sf.decoder("".join(tokens))
        except Exception:
            return None

    def batch_encode(self, smiles_list: list[str], device: torch.device | None = None) -> torch.Tensor:
        tensor = torch.tensor([self.encode_smiles(smiles) for smiles in smiles_list], dtype=torch.long)
        return tensor if device is None else tensor.to(device)
