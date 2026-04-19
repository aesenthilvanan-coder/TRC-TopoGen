"""Repository layout audit (engineering spec Part 1)."""

from __future__ import annotations

from pathlib import Path

from trc_topogen.utils.engineering_spec_audit import SPEC_SCRIPT_NAMES, collect_layout_violations


def test_all_spec_scripts_exist_in_repo():
    root = Path(__file__).resolve().parents[2]
    errors, _warnings = collect_layout_violations(root)
    assert not errors, errors
    for name in SPEC_SCRIPT_NAMES:
        assert (root / "scripts" / name).is_file(), name
