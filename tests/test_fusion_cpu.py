"""End-to-end Multi-HGTM on the CPU (tabular) path: the central claim that
clause fusion beats late fusion and the single views on an irreducible
cross-view interaction, plus missing-view and attribution behaviour."""
import numpy as np

from MultiHGTM import MultiViewHGTM, datasets


def _build(fusion):
    ds = datasets.make_cross_view_conjunction(n_train=400, n_test=250, n_noise=2,
                                              seed=0, kind="tabular")
    specs = [dict(kind="tabular", name=n, number_of_clauses=40, T=12, s=5.0, epochs=30)
             for n in ds["view_names"]]
    m = MultiViewHGTM(specs, fusion=fusion,
                      fusion_params=dict(number_of_clauses=100, T=18, s=4.0),
                      fusion_epochs=50, seed=0)
    m.fit(ds["views_train"], ds["y_train"])
    return m, ds


def test_clause_beats_late_and_single():
    m, ds = _build("clause")
    y = ds["y_test"]; vt = ds["views_test"]
    clause = (m.predict(vt) == y).mean()
    single = max((m.predict_single_view(vt, v) == y).mean() for v in range(m.n_views))
    # tower-identical late fusion
    late_sum = sum(m.towers[v].score(vt[v]).astype(np.int64) for v in range(m.n_views))
    late = (np.argmax(late_sum, axis=1) == y).mean()
    assert clause > late > single
    assert clause > 0.9


def test_cross_view_clauses_exist():
    m, _ = _build("clause")
    usage = m.fusion_clause_view_usage()
    assert usage["cross_view_fraction"] > 0.5


def test_view_importance_both_matter():
    m, ds = _build("clause")
    imp = m.view_importance(ds["views_test"], ds["y_test"])
    assert all(v["accuracy_drop"] > 0.05 for v in imp.values())


def test_missing_view_inference_defined():
    m, ds = _build("clause")
    vt = ds["views_test"]
    p_full = m.predict(vt)
    p_one = m.predict(vt, views_present=[True, False])
    assert p_full.shape == p_one.shape == (ds["y_test"].shape[0],)


def test_late_fusion_mode_runs():
    m, ds = _build("late")
    p = m.predict(ds["views_test"])
    assert p.shape == ds["y_test"].shape
