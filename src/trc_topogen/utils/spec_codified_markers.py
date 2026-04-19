"""Positive checks for spec-committed phrases and logging hooks (partial automation of 'never' / dossier rules)."""

from __future__ import annotations

from pathlib import Path


def collect_codified_marker_errors(root: Path) -> list[str]:
    """Fail if critical compliance strings are removed from canonical sources."""
    errors: list[str] = []
    rl = root / "src" / "trc_topogen" / "optimization" / "rl_optimizer.py"
    if rl.is_file():
        t = rl.read_text(encoding="utf-8")
        if 'getLogger("trc_topogen.rl")' not in t and "getLogger('trc_topogen.rl')" not in t:
            errors.append("rl_optimizer.py must register logger trc_topogen.rl (Part 21-style RL logging).")
    doss = root / "src" / "trc_topogen" / "ranking" / "dossier_builder.py"
    if doss.is_file():
        dt = doss.read_text(encoding="utf-8")
        if "in vivo TRC" not in dt:
            errors.append("dossier_builder.py must retain in vivo TRC / proxy disclaimer language.")
    return errors
