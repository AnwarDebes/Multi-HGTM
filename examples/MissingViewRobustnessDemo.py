"""Missing-view inference on the complementary / routing task (needs CUDA).

A selector decides which view carries the label, so each view is authoritative on
half the data. The clause head keeps predicting when a view is dropped at test
time, falling back to the views that remain.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from MultiHGTM import MultiViewHGTM, datasets

ds = datasets.make_complementary_view(n_train=800, n_test=500, n_noise=3,
                                      seed=0, kind="graph", hypervector_size=16)
specs = [dict(kind="graph", name=n, number_of_clauses=80, T=80, s=5.0,
              depth=2, message_size=32, epochs=20) for n in ds["view_names"]]

model = MultiViewHGTM(specs, fusion="clause",
                      fusion_params=dict(number_of_clauses=160, T=22, s=4.0),
                      fusion_epochs=60, seed=0)
model.fit(ds["views_train"], ds["y_train"])

y, vt = ds["y_test"], ds["views_test"]
print(f"all views present     : {(model.predict(vt) == y).mean():.3f}")
for v, name in enumerate(ds["view_names"]):
    present = [False] * model.n_views
    present[v] = True
    acc = (model.predict(vt, views_present=present) == y).mean()
    print(f"only view {name} present  : {acc:.3f}")
