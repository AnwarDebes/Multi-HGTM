"""Real-data multi-view demo: Wisconsin breast cancer, three feature-group views.

Pure NumPy, no GPU. The 30 features form three views (mean, standard error,
worst value of ten cell-nucleus measurements). Both fusion heads improve over
the best single view; clause and late fusion are close because the three views
are redundant summaries of the same tumour (there is no cross-view interaction
to exploit, unlike the synthetic tasks).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from MultiHGTM import MultiViewHGTM, datasets

ds = datasets.make_breast_cancer_views(seed=0, n_thresholds=3, kind="tabular")
specs = [dict(kind="tabular", name=n, number_of_clauses=40, T=18, s=5.0, epochs=30)
         for n in ds["view_names"]]

model = MultiViewHGTM(specs, fusion="clause",
                      fusion_params=dict(number_of_clauses=80, T=18, s=5.0),
                      fusion_epochs=40, seed=0)
model.fit(ds["views_train"], ds["y_train"])

y, vt = ds["y_test"], ds["views_test"]
for v, name in enumerate(ds["view_names"]):
    print(f"single view {name:7s}: {(model.predict_single_view(vt, v) == y).mean():.3f}")
late = (np.argmax(sum(model.towers[v].score(vt[v]).astype(np.int64)
                      for v in range(model.n_views)), axis=1) == y).mean()
print(f"late fusion        : {late:.3f}")
print(f"clause fusion      : {(model.predict(vt) == y).mean():.3f}   <-- Multi-HGTM")
imp = model.view_importance(vt, y)
print("view importance    :", {k: round(v["accuracy_drop"], 3) for k, v in imp.items()})
