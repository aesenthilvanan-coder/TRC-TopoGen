"""Receptor checks for topoisomerase cleavage-complex docking (spec Part 24 §7)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

_DNA_MARKERS = (
    " DA ",
    " DT ",
    " DG ",
    " DC ",
    " RA ",
    " RT ",
    " RG ",
    " RC ",
)


def pdbqt_text_suggests_dna(pdbqt_text: str) -> bool:
    """Heuristic: receptor PDBQT text contains standard DNA/RNA heavy-atom residue markers."""
    return any(marker in pdbqt_text for marker in _DNA_MARKERS)


def validate_topoisomerase_receptor_for_docking(
    target_cfg: Any,
    target_name: str,
    *,
    allow_protein_only_receptor: bool = False,
    enforce_pdbqt_dna_heuristic: bool = True,
) -> None:
    """Enforce DNA-containing receptors when required; optional dev escape hatch."""
    if allow_protein_only_receptor:
        _LOG.warning(
            "docking.allow_protein_only_receptor=true: skipping strict DNA receptor checks for %s (non-production).",
            target_name,
        )
        return
    dna_flag = bool(getattr(target_cfg, "dna_included", True))
    if not dna_flag:
        raise ValueError(
            f"Docking target {target_name} has dna_included=false. The platform spec forbids protein-only "
            "receptors for TOP1/TOP2A cleavage-complex docking. Set docking.allow_protein_only_receptor=true only "
            "for a documented exception."
        )
    path = Path(str(target_cfg.prepared_receptor))
    if not path.exists() or not enforce_pdbqt_dna_heuristic:
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not pdbqt_text_suggests_dna(text):
        raise ValueError(
            f"Prepared receptor {path} has dna_included=true but no DNA residue markers were found in the PDBQT. "
            f"Use a DNA–protein complex for {target_name} (spec Part 24 §7)."
        )
