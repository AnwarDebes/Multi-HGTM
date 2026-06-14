# Multi-HGTM architecture contract

This is the frozen public interface. Code written against it will keep working
across patch releases.

## Modules

```
MultiHGTM/
  __init__.py     version + public re-exports
  tsetlin.py      MultiClassTsetlinMachine  (NumPy; fusion head + tabular tower core)
  views.py        GraphViewTower, TabularViewTower, build_tower
  model.py        MultiViewHGTM             (the orchestrator)
  datasets.py     synthetic + real multi-view generators
experiments/
  protocol.py     seeds, Wilcoxon, bootstrap CI, JSONL writers
  run_experiments.py  the five-seed protocol; writes results/*.jsonl
```

The graph towers reuse the sibling `HierarchicalGraphTsetlinMachine` library
(the HGTM project) for the GraphTM forward/feedback pipeline and its `transform`
method. `views._ensure_hgtm_on_path` locates it (env var `HGTM_PATH`, then known
locations). Tabular towers and the fusion head are pure NumPy and need no GPU.

## Public surface

### MultiViewHGTM(view_specs, fusion="clause", fusion_params=None, fusion_epochs=50, seed=0)

- `view_specs`: list of per-view dicts. Each has `kind` ("graph"|"tabular"), an
  optional `name`, an optional `epochs`, and the tower hyper-parameters
  (`number_of_clauses`, `T`, `s`, `depth`, `message_size`, ...).
- `fusion`: "clause" (the canonical head) or "late" (vote-sum baseline).
- `fusion_params`: hyper-parameters for the clause head
  (`number_of_clauses`, `T`, `s`).

Methods:

| method | description |
|---|---|
| `fit(views_train, Y)` | train every tower on `Y`, then the fusion head on the union of clause-firing patterns |
| `predict(views, views_present=None)` | class predictions; `views_present` is a per-view boolean mask for missing-view inference |
| `score(views, views_present=None)` | fused class sums |
| `predict_single_view(views, v)` | prediction from tower `v` alone |
| `view_importance(views, Y, ...)` | leave-one-view-out accuracy drop and decision-flip rate |
| `fusion_clause_view_usage()` | per-clause view sets and the cross-view clause fraction |
| `explain(class_id, max_clauses)` | readable positive fusion rules for a class |
| `fusion_feature_names()` | `<view>:c<clause>` names for every fusion feature |

### MultiClassTsetlinMachine(number_of_clauses, T, s, number_of_states=100, boost_true_positive_feedback=True, seed=0)

Canonical multi-class TM over binary features. `fit(X, Y, epochs)`,
`predict(X)`, `score(X)`, `get_clause_literals(class, clause, feature_names)`,
`get_state` / `set_state`. Deterministic given the seed and data order.

### Tower interface (GraphViewTower, TabularViewTower)

`fit(view, Y, epochs)`, `transform(view) -> (n, K) uint8`,
`score(view) -> (n, C) int32`, `predict(view)`, property `n_clauses`.

## Data contract

A dataset dict has `views_train`, `views_test` (lists, one entry per view),
`y_train`, `y_test`, `view_names`, `kind`, `n_classes`, `meta`. Graph views are
`Graphs` objects (test built with `init_with=` the train graphs); tabular views
are 0/1 ndarrays.

## Invariants

1. Setting `V = 1` and any fusion reduces to a single GraphTM tower.
2. Late fusion is additive in per-view class sums; the clause head is not.
3. A missing view contributes an all-zero clause-firing block; predictions over
   any non-empty subset of views are always defined.
4. Every reported number is produced by `experiments/run_experiments.py` and
   saved to `experiments/results/*.jsonl`; the paper cites those files.
