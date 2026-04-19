"""Notebook layout validation (engineering spec)."""

from __future__ import annotations

import json
from pathlib import Path

from trc_topogen.utils.engineering_spec_audit import notebook_structure_error


def test_notebook_structure_error_good(tmp_path: Path) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": ["1+1\n"], "outputs": []}],
    }
    p = tmp_path / "x.ipynb"
    p.write_text(json.dumps(nb), encoding="utf-8")
    assert notebook_structure_error(p) is None


def test_notebook_structure_error_no_code(tmp_path: Path) -> None:
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# hi\n"]}]}
    p = tmp_path / "x.ipynb"
    p.write_text(json.dumps(nb), encoding="utf-8")
    err = notebook_structure_error(p)
    assert err is not None
    assert "code" in err.lower()
