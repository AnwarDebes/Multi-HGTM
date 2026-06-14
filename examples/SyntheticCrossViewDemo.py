"""The load-bearing demonstration on GraphTM towers (needs a CUDA device).

y = (a1 AND b1) OR (a2 AND b2), a-bits in view A, b-bits in view B. The label is
provably not a sum of per-view scores, so additive late fusion cannot solve it
while the Multi-HGTM clause head can.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from MultiHGTM import MultiViewHGTM, datasets

ds = datasets.make_cross_view_conjunction(n_train=800, n_test=500, n_noise=3,
                                          seed=0, kind="graph", hypervector_size=16)
specs = [dict(kind="graph", name=n, number_of_clauses=80, T=80, s=5.0,
              depth=2, message_size=32, epochs=20) for n in ds["view_names"]]

model = MultiViewHGTM(specs, fusion="clause",
                      fusion_params=dict(number_of_clauses=160, T=22, s=4.0),
                      fusion_epochs=60, seed=0)
model.fit(ds["views_train"], ds["y_train"])

y, vt = ds["y_test"], ds["views_test"]
for v, name in enumerate(ds["view_names"]):
    print(f"single view {name}: {(model.predict_single_view(vt, v) == y).mean():.3f}")
late = (np.argmax(sum(model.towers[v].score(vt[v]).astype(np.int64)
                      for v in range(model.n_views)), axis=1) == y).mean()
print(f"late fusion     : {late:.3f}")
print(f"clause fusion   : {(model.predict(vt) == y).mean():.3f}   <-- Multi-HGTM")
print(f"cross-view clauses: {model.fusion_clause_view_usage()['cross_view_fraction']:.0%}")
print("view importance:", {k: round(v["accuracy_drop"], 3)
                           for k, v in model.view_importance(vt, y).items()})
