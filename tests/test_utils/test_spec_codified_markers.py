from pathlib import Path

from trc_topogen.utils.spec_codified_markers import collect_codified_marker_errors


def test_codified_markers_pass_on_repo_layout() -> None:
    root = Path(__file__).resolve().parents[2]
    err = collect_codified_marker_errors(root)
    assert err == [], err
