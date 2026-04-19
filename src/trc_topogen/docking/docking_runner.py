"""Batch docking wrapper around AutoDock Vina for DNA-containing topoisomerase complexes."""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

try:
    from vina import Vina
except ModuleNotFoundError as exc:  # pragma: no cover - install-time check
    raise ImportError(
        "Docking requires the AutoDock Vina Python bindings. Prefer: "
        "`conda install -c conda-forge vina=1.2.5` (see environment.yml). "
        "Alternatively install Boost C++ dev headers and `pip install vina==1.2.5` or "
        "`pip install 'trc-topogen[docking]'`. Placeholder docking outputs are not supported."
    ) from exc

from trc_topogen.docking.docking_parser import parse_vina_output
from trc_topogen.docking.ligand_prep import prepare_ligand_pdbqt
from trc_topogen.docking.protein_prep import resolve_receptor_path
from trc_topogen.docking.receptor_validation import validate_topoisomerase_receptor_for_docking

_EMPTY_DOCK_DF = pd.DataFrame(
    columns=["smiles", "docking_score", "dock_success", "pose_pdbqt_path", "interaction_features"]
)


class DockingRunner:
    """Prepare ligands, run docking, and parse results for TOP1 or TOP2A receptors."""

    def __init__(self, config: DictConfig):
        self.config = config

    def _target_cfg(self, target: str):
        return self.config.docking.top1_complex if target == "TOP1" else self.config.docking.top2a_complex

    def _prepare_ligand(self, smiles: str, output_path: Path) -> Path | None:
        return prepare_ligand_pdbqt(smiles, output_path, self.config.docking.conformer_generation.num_conformers)

    def _dock_one(self, args) -> dict:
        smiles, target, work_dir = args
        target_cfg = self._target_cfg(target)
        receptor_path = resolve_receptor_path(target_cfg.prepared_receptor)
        ligand_path = self._prepare_ligand(smiles, Path(work_dir) / f"{abs(hash(smiles))}.pdbqt")
        if ligand_path is None:
            return {"smiles": smiles, "docking_score": None, "dock_success": False, "pose_pdbqt_path": None, "interaction_features": {}}
        pose_path = Path(work_dir) / f"{abs(hash(smiles))}_pose.pdbqt"
        vina = Vina(sf_name=self.config.docking.engine)
        vina.set_receptor(str(receptor_path))
        vina.set_ligand_from_file(str(ligand_path))
        box = target_cfg.box
        vina.compute_vina_maps(center=[box.center_x, box.center_y, box.center_z], box_size=[box.size_x, box.size_y, box.size_z])
        vina.dock(exhaustiveness=int(target_cfg.exhaustiveness), n_poses=int(target_cfg.num_modes))
        vina.write_poses(str(pose_path), n_poses=1, overwrite=True)
        parsed = parse_vina_output(pose_path)
        parsed.update({"smiles": smiles, "interaction_features": {}})
        return parsed

    def dock_smiles_list(self, smiles_list: list[str], target: str, n_jobs: int = 4) -> pd.DataFrame:
        if not smiles_list:
            return _EMPTY_DOCK_DF.copy()
        target_cfg = self._target_cfg(target)
        validate_topoisomerase_receptor_for_docking(
            target_cfg,
            target,
            allow_protein_only_receptor=bool(self.config.docking.get("allow_protein_only_receptor", False)),
            enforce_pdbqt_dna_heuristic=bool(self.config.docking.get("enforce_pdbqt_dna_heuristic", True)),
        )
        work_dir = Path("data/processed/docking")
        work_dir.mkdir(parents=True, exist_ok=True)
        with Pool(processes=n_jobs) as pool:
            rows = pool.map(self._dock_one, [(smiles, target, work_dir) for smiles in smiles_list])
        frame = pd.DataFrame(rows)
        if "interaction_features" in frame.columns:
            frame["interaction_features"] = frame["interaction_features"].map(
                lambda x: json.dumps(x) if isinstance(x, dict) else x
            )
        return frame
