"""Parse docking outputs into tabular summaries."""

from __future__ import annotations

from pathlib import Path


def parse_vina_output(pose_path: str | Path) -> dict:
    """Extract the best reported Vina score and paths from a pose PDBQT."""
    pose_path = Path(pose_path)
    score = None
    if pose_path.exists():
        for line in pose_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                try:
                    score = float(line.split()[3])
                except Exception:
                    score = None
                break
    return {"pose_pdbqt_path": str(pose_path), "docking_score": score, "dock_success": score is not None}
