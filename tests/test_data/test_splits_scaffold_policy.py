from trc_topogen.data.splits import scaffold_leakage_check_recommended


def test_scaffold_leakage_check_recommended_scaffold():
    assert scaffold_leakage_check_recommended("scaffold_split") is True


def test_scaffold_leakage_check_recommended_temporal():
    assert scaffold_leakage_check_recommended("temporal_split") is False
