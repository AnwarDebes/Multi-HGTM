def test_public_api():
    import MultiHGTM
    from MultiHGTM import (MultiViewHGTM, MultiClassTsetlinMachine,
                           GraphViewTower, TabularViewTower, build_tower)
    from MultiHGTM import datasets, model, views, tsetlin
    assert MultiHGTM.__version__
    assert callable(MultiViewHGTM)
    assert callable(MultiClassTsetlinMachine)
    assert hasattr(datasets, "make_cross_view_conjunction")


def test_build_tower_rejects_unknown_kind():
    import pytest
    from MultiHGTM import build_tower
    with pytest.raises(ValueError):
        build_tower("nonsense")
