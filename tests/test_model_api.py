"""MultiViewHGTM API surface and bookkeeping (CPU/tabular; no GPU)."""
import numpy as np

from MultiHGTM import MultiViewHGTM, datasets


def _model(fusion="clause"):
    ds = datasets.make_complementary_view(n_train=300, n_test=150, n_noise=1,
                                          seed=0, kind="tabular")
    specs = [dict(kind="tabular", name=n, number_of_clauses=30, T=12, s=5.0, epochs=20)
             for n in ds["view_names"]]
    m = MultiViewHGTM(specs, fusion=fusion,
                      fusion_params=dict(number_of_clauses=60, T=15, s=4.0),
                      fusion_epochs=30, seed=0)
    m.fit(ds["views_train"], ds["y_train"])
    return m, ds


def test_view_offsets_and_widths():
    m, _ = _model()
    assert len(m.view_widths) == m.n_views
    assert m.view_offsets[0] == 0
    assert m.view_offsets[-1] == sum(m.view_widths)


def test_predict_shapes_and_subsets():
    m, ds = _model()
    vt, y = ds["views_test"], ds["y_test"]
    assert m.predict(vt).shape == y.shape
    assert m.score(vt).shape == (y.shape[0], ds["n_classes"])
    assert m.predict(vt, views_present=[True, False]).shape == y.shape


def test_fusion_feature_names_match_width():
    m, _ = _model()
    assert len(m.fusion_feature_names()) == sum(m.view_widths)


def test_explain_returns_rules():
    m, _ = _model()
    rules = m.explain(class_id=1, max_clauses=4)
    assert isinstance(rules, list)


def test_wrong_view_count_raises():
    import pytest
    m, ds = _model()
    with pytest.raises(ValueError):
        m.fit(ds["views_train"][:1], ds["y_train"])


def test_late_fusion_needs_a_view():
    import pytest
    m, ds = _model("late")
    with pytest.raises(ValueError):
        m.score(ds["views_test"], views_present=[False, False])
