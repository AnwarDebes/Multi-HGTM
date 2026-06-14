"""Smallest end-to-end Multi-HGTM demo. Pure NumPy, no GPU required.

Runs the cross-view conjunction task with tabular towers and shows that the
clause fusion head solves an interaction that additive late fusion cannot.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from MultiHGTM import MultiViewHGTM, datasets

ds = datasets.make_cross_view_conjunction(n_train=600, n_test=400, n_noise=2,
                                          seed=0, kind="tabular")
specs = [dict(kind="tabular", name=n, number_of_clauses=60, T=15, s=5.0, epochs=40)
         for n in ds["view_names"]]

model = MultiViewHGTM(specs, fusion="clause",
                      fusion_params=dict(number_of_clauses=120, T=20, s=4.0),
                      fusion_epochs=60, seed=0)
model.fit(ds["views_train"], ds["y_train"])

y, vt = ds["y_test"], ds["views_test"]
single = max((model.predict_single_view(vt, v) == y).mean() for v in range(model.n_views))
late = (np.argmax(sum(model.towers[v].score(vt[v]).astype(np.int64)
                      for v in range(model.n_views)), axis=1) == y).mean()
clause = (model.predict(vt) == y).mean()

print(f"rule: {ds['meta']['rule']}")
print(f"best single view : {single:.3f}")
print(f"late fusion      : {late:.3f}")
print(f"clause fusion    : {clause:.3f}   <-- Multi-HGTM")
u = model.fusion_clause_view_usage()
print(f"cross-view clauses: {u['cross_view_fraction']:.0%}")
print("a learned rule for class 1:", model.explain(1, max_clauses=1))
