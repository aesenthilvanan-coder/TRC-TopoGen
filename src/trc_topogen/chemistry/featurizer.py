"""RDKit-to-graph and descriptor featurization for TRC-TopoGen models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import selfies as sf
import torch
from omegaconf import DictConfig
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors
from rdkit.Chem.rdchem import Atom, Bond, Mol
from torch_geometric.data import Data

from trc_topogen.chemistry.descriptors import compute_descriptor_row, get_rdkit_2d_descriptor_names
from trc_topogen.chemistry.validity import sanitize_mol


ATOM_SYMBOLS = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
DEGREES = [0, 1, 2, 3, 4, 5, 6]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
RING_SIZES = [0, 3, 4, 5, 6, 7, 8]
NUM_HS = [0, 1, 2, 3, 4]
CHIRALITY = ["none", "R", "S"]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOANY,
]


def _one_hot_with_other(value, choices) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


@dataclass
class FeatureContribs:
    tpsa: dict[int, float]
    clogp: dict[int, float]


class MolecularFeaturizer:
    """Convert SMILES or RDKit molecules into graph, descriptor, fingerprint, and SELFIES forms."""

    def __init__(self, config: DictConfig):
        self.config = config
        self.atom_feature_dim = 55
        self.bond_feature_dim = 21
        self.descriptor_names = get_rdkit_2d_descriptor_names()
        self.descriptor_dim = len(self.descriptor_names)
        self.fingerprint_dim = 2048
        self.combined_feature_dim = self.descriptor_dim + self.fingerprint_dim
        if int(config.model.atom_features.total_dim) != self.atom_feature_dim:
            raise ValueError("Atom feature dimension mismatch with config.")
        if int(config.model.bond_features.total_dim) != self.bond_feature_dim:
            raise ValueError("Bond feature dimension mismatch with config.")

    def smiles_to_mol(self, smiles: str) -> Optional[Mol]:
        """Parse a SMILES string into a sanitized RDKit molecule."""
        return sanitize_mol(Chem.MolFromSmiles(smiles))

    def _compute_auxiliary_props(self, mol: Mol) -> FeatureContribs:
        try:
            AllChem.ComputeGasteigerCharges(mol)
        except Exception:
            for atom in mol.GetAtoms():
                atom.SetProp("_GasteigerCharge", "0.0")
        tpsa = rdMolDescriptors._CalcTPSAContribs(mol)
        clogp = Crippen._GetAtomContribs(mol)
        return FeatureContribs(
            tpsa={idx: float(value) for idx, value in enumerate(tpsa)},
            clogp={idx: float(pair[0]) for idx, pair in enumerate(clogp)},
        )

    def _atom_ring_size(self, atom: Atom) -> int:
        for ring_size in RING_SIZES[1:]:
            if atom.IsInRingSize(ring_size):
                return ring_size
        return 0 if not atom.IsInRing() else 9

    def _bond_ring_size(self, bond: Bond) -> int:
        for ring_size in RING_SIZES[1:]:
            if bond.IsInRingSize(ring_size):
                return ring_size
        return 0 if not bond.IsInRing() else 9

    def _chirality_value(self, atom: Atom) -> str:
        if atom.HasProp("_CIPCode"):
            return atom.GetProp("_CIPCode")
        tag = atom.GetChiralTag()
        if tag == Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
            return "none"
        return "other"

    def _atom_features(self, atom: Atom, aux: FeatureContribs) -> list[float]:
        symbol = atom.GetSymbol()
        degree = atom.GetDegree()
        formal_charge = atom.GetFormalCharge()
        hybridization = atom.GetHybridization()
        num_h = atom.GetTotalNumHs()
        chirality = self._chirality_value(atom)
        gasteiger = atom.GetProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else "0.0"
        try:
            charge = float(gasteiger)
            if np.isnan(charge) or np.isinf(charge):
                charge = 0.0
        except Exception:
            charge = 0.0
        ring_size = self._atom_ring_size(atom)
        return (
            _one_hot_with_other(symbol, ATOM_SYMBOLS)
            + _one_hot_with_other(degree, DEGREES)
            + _one_hot_with_other(formal_charge, FORMAL_CHARGES)
            + [float(atom.GetIsAromatic())]
            + _one_hot_with_other(hybridization, HYBRIDIZATIONS)
            + [float(atom.IsInRing())]
            + _one_hot_with_other(ring_size if ring_size in RING_SIZES else "other", RING_SIZES)
            + _one_hot_with_other(num_h, NUM_HS)
            + _one_hot_with_other(chirality, CHIRALITY)
            + [charge]
            + [float(atom.GetIsAromatic() and atom.IsInRing())]
            + [aux.tpsa.get(atom.GetIdx(), 0.0)]
            + [aux.clogp.get(atom.GetIdx(), 0.0)]
        )

    def _bond_features(self, bond: Bond) -> list[float]:
        ring_size = self._bond_ring_size(bond)
        rotatable = float(
            bond.GetBondType() == Chem.rdchem.BondType.SINGLE
            and not bond.IsInRing()
            and bond.GetBeginAtom().GetDegree() > 1
            and bond.GetEndAtom().GetDegree() > 1
        )
        return (
            _one_hot_with_other(bond.GetBondType(), BOND_TYPES)
            + [float(bond.GetIsConjugated())]
            + [float(bond.IsInRing())]
            + _one_hot_with_other(ring_size if ring_size in RING_SIZES else "other", RING_SIZES)
            + _one_hot_with_other(bond.GetStereo(), BOND_STEREO)
            + [rotatable]
        )

    def mol_to_graph(self, mol: Mol) -> Data:
        """Convert an RDKit molecule into a bidirectional PyTorch Geometric graph."""
        mol = Chem.Mol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        aux = self._compute_auxiliary_props(mol)
        x = torch.tensor([self._atom_features(atom, aux) for atom in mol.GetAtoms()], dtype=torch.float32)
        edge_index = []
        edge_attr = []
        for bond in mol.GetBonds():
            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            features = self._bond_features(bond)
            edge_index.extend([[begin, end], [end, begin]])
            edge_attr.extend([features, features])
        if edge_index:
            edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32)
        else:
            edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
            edge_attr_tensor = torch.empty((0, self.bond_feature_dim), dtype=torch.float32)
        return Data(x=x, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor)

    def mol_to_descriptors(self, mol: Mol) -> np.ndarray:
        """Compute the fixed descriptor vector for a molecule."""
        row = compute_descriptor_row(mol, self.descriptor_names)
        array = np.array([row[name] for name in self.descriptor_names], dtype=np.float32)
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        return array

    def mol_to_fingerprint(self, mol: Mol, radius: int = 2, nbits: int = 2048) -> np.ndarray:
        """Compute a Morgan fingerprint bit vector."""
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        arr = np.zeros((nbits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    def mol_to_combined_features(self, mol: Mol, radius: int = 2, nbits: int = 2048) -> np.ndarray:
        """Concatenate Morgan fingerprint bits with 2D descriptors for descriptor-only baselines."""
        fingerprint = self.mol_to_fingerprint(mol, radius=radius, nbits=nbits)
        descriptors = self.mol_to_descriptors(mol)
        return np.concatenate([fingerprint, descriptors], axis=0).astype(np.float32)

    def mol_to_selfies(self, mol: Mol) -> str:
        """Encode a molecule as SELFIES."""
        return sf.encoder(Chem.MolToSmiles(mol, canonical=True))

    def selfies_to_mol(self, selfies_str: str) -> Optional[Mol]:
        """Decode SELFIES into a sanitized RDKit molecule."""
        try:
            smiles = sf.decoder(selfies_str)
        except Exception:
            return None
        return self.smiles_to_mol(smiles)
