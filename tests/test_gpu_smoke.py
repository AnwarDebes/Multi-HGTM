"""Graph-tower path. Skipped automatically when no CUDA device is present."""
import numpy as np

from conftest import requires_cuda


@requires_cuda
def test_graph_tower_transform_shape():
    from MultiHGTM import datasets
    from MultiHGTM.views import GraphViewTower

    ds = datasets.make_cross_view_conjunction(n_train=120, n_test=80, n_noise=1,
                                              seed=0, kind="graph", hypervector_size=16)
    tower = GraphViewTower(number_of_clauses=40, T=40, s=5.0, depth=2,
                           message_size=32, seed=0)
    tower.fit(ds["views_train"][0], ds["y_train"], epochs=10)
    feats = tower.transform(ds["views_test"][0])
    assert feats.shape == (80, 40)
    assert set(np.unique(feats).tolist()) <= {0, 1}


@requires_cuda
def test_graph_multiview_clause_beats_late():
    from MultiHGTM import MultiViewHGTM, datasets

    ds = datasets.make_cross_view_conjunction(n_train=300, n_test=200, n_noise=2,
                                              seed=0, kind="graph", hypervector_size=16)
    specs = [dict(kind="graph", name=n, number_of_clauses=60, T=60, s=5.0,
                  depth=2, message_size=32, epochs=15) for n in ds["view_names"]]
    m = MultiViewHGTM(specs, fusion="clause",
                      fusion_params=dict(number_of_clauses=100, T=18, s=4.0),
                      fusion_epochs=50, seed=0)
    m.fit(ds["views_train"], ds["y_train"])
    y = ds["y_test"]; vt = ds["views_test"]
    clause = (m.predict(vt) == y).mean()
    late = (np.argmax(sum(m.towers[v].score(vt[v]).astype(np.int64)
                          for v in range(m.n_views)), axis=1) == y).mean()
    assert clause >= late
    assert clause > 0.9
