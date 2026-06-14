# Multi-HGTM: the multi-view Hierarchical Graph Tsetlin Machine.
#
# Architecture
# ------------
# A sample is a tuple of V views. Each view is processed by its own Tsetlin
# tower (a Graph Tsetlin Machine for graph views; a tabular Tsetlin Machine for
# vector views). Every tower exposes a per-sample clause-firing vector through
# ``transform``. Multi-HGTM concatenates those vectors and reasons across views
# with one of two fusion heads:
#
#   fusion="clause"  (the canonical Multi-HGTM)
#       A Tsetlin fusion head learns conjunctive rules over the union of all
#       towers' clause-firing bits, i.e. rules of the form
#           (view-A clause i fired) AND (view-B clause j did not) => class c.
#       This is the cross-view analogue of the HGTM inter-layer encoding: a
#       tower's clause outputs become literals for the next stage. Because every
#       tower and the head are trained against the true label, training never
#       relies on the joint-stacking credit assignment that collapses in HGTM.
#
#   fusion="late"  (ensemble baseline)
#       Per-view class sums are added and the argmax is returned. No cross-view
#       interaction is modelled; this is the standard late-fusion / voting
#       ensemble and is included as the baseline the clause head must beat.
#
# Modularity buys three properties a single combined GraphTM does not have:
#   * missing-view inference (drop any subset of views at test time),
#   * per-view attribution (ablate a view, measure the decision change),
#   * cross-view rule interpretability (read the fusion clauses).
from __future__ import annotations

from copy import deepcopy

import numpy as np

from .tsetlin import MultiClassTsetlinMachine
from .views import build_tower

__all__ = ["MultiViewHGTM"]


class MultiViewHGTM:
    """Multi-view Hierarchical Graph Tsetlin Machine.

    Parameters
    ----------
    view_specs : list of dict
        One spec per view. Each spec carries ``kind`` ("graph" or "tabular"),
        an optional ``name``, an optional ``epochs`` (tower training epochs),
        and the tower hyper-parameters (number_of_clauses, T, s, depth, ...).
    fusion : {"clause", "late"}, default "clause"
        Fusion strategy (see module docstring).
    fusion_params : dict, optional
        Hyper-parameters for the clause fusion head (number_of_clauses, T, s).
    fusion_epochs : int, default 50
        Training epochs for the clause fusion head.
    seed : int, default 0
        Base seed; tower ``v`` is seeded ``seed + v`` and the head ``seed + 1000``.
    """

    def __init__(self, view_specs, fusion="clause", fusion_params=None,
                 fusion_epochs=50, seed=0):
        if fusion not in ("clause", "late"):
            raise ValueError("fusion must be 'clause' or 'late'")
        self.view_specs = [deepcopy(s) for s in view_specs]
        self.n_views = len(view_specs)
        self.fusion = fusion
        self.fusion_epochs = fusion_epochs
        self.seed = seed
        self.view_names = [
            s.get("name", f"view{v}") for v, s in enumerate(self.view_specs)
        ]
        self.fusion_params = fusion_params or dict(number_of_clauses=200, T=25, s=5.0)

        self.towers = []
        for v, spec in enumerate(self.view_specs):
            params = {k: val for k, val in spec.items()
                      if k not in ("kind", "name", "epochs")}
            params.setdefault("seed", seed + v)
            self.towers.append(build_tower(spec["kind"], **params))

        self.fusion_head = None
        self.view_widths = None
        self.view_offsets = None
        self.n_classes = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, views_train, Y):
        """Train every tower on the labels, then the fusion head on the union
        of their clause-firing patterns."""
        if len(views_train) != self.n_views:
            raise ValueError(f"expected {self.n_views} views, got {len(views_train)}")
        Y = np.asarray(Y)
        self.n_classes = int(Y.max() + 1)

        for v, tower in enumerate(self.towers):
            epochs = self.view_specs[v].get("epochs", 50)
            tower.fit(views_train[v], Y, epochs=epochs)

        self.view_widths = [int(t.n_clauses) for t in self.towers]
        self.view_offsets = np.concatenate([[0], np.cumsum(self.view_widths)]).astype(int)

        if self.fusion == "clause":
            F = self._fuse_features(views_train, present=[True] * self.n_views)
            self.fusion_head = MultiClassTsetlinMachine(
                seed=self.seed + 1000, **self.fusion_params
            )
            self.fusion_head.fit(F, Y, epochs=self.fusion_epochs)
        return self

    # ------------------------------------------------------------------
    # Per-view feature extraction
    # ------------------------------------------------------------------
    def _n_samples(self, view):
        if hasattr(view, "number_of_graphs"):
            return int(view.number_of_graphs)
        return int(np.asarray(view).shape[0])

    def _fuse_features(self, views, present):
        """Concatenate per-view clause-firing blocks. Absent views contribute
        an all-zero block (no clause fired), which is exactly how the fusion
        head sees a missing modality."""
        n = self._n_samples(next(views[v] for v in range(self.n_views) if present[v]))
        blocks = []
        for v, tower in enumerate(self.towers):
            if present[v]:
                blocks.append(tower.transform(views[v]).astype(np.uint8))
            else:
                blocks.append(np.zeros((n, self.view_widths[v]), dtype=np.uint8))
        return np.concatenate(blocks, axis=1)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _resolve_present(self, views_present):
        if views_present is None:
            return [True] * self.n_views
        if len(views_present) != self.n_views:
            raise ValueError("views_present must have length n_views")
        return list(views_present)

    def score(self, views, views_present=None):
        present = self._resolve_present(views_present)
        if self.fusion == "clause":
            F = self._fuse_features(views, present)
            return self.fusion_head.score(F)
        # late fusion: sum class sums over present towers
        total = None
        for v, tower in enumerate(self.towers):
            if not present[v]:
                continue
            s = tower.score(views[v]).astype(np.int64)
            total = s if total is None else total + s
        if total is None:
            raise ValueError("late fusion needs at least one present view")
        return total

    def predict(self, views, views_present=None):
        return np.argmax(self.score(views, views_present), axis=1)

    def predict_single_view(self, views, view_index):
        """Prediction from one tower alone (the single-view baseline)."""
        return self.towers[view_index].predict(views[view_index])

    # ------------------------------------------------------------------
    # Interpretability and robustness analysis
    # ------------------------------------------------------------------
    def view_importance(self, views, Y, views_present=None):
        """Leave-one-view-out importance.

        For each view, recompute predictions with that view ablated and report
        the accuracy drop and the fraction of decisions that flip. Large values
        mean the model genuinely depends on that view.
        """
        present = self._resolve_present(views_present)
        Y = np.asarray(Y)
        base = self.predict(views, present)
        base_acc = (base == Y).mean()
        out = {}
        for v in range(self.n_views):
            if not present[v]:
                continue
            ablated = list(present)
            ablated[v] = False
            if not any(ablated):
                continue
            pred = self.predict(views, ablated)
            out[self.view_names[v]] = {
                "accuracy_drop": float(base_acc - (pred == Y).mean()),
                "decision_flip_rate": float((pred != base).mean()),
            }
        return out

    def fusion_clause_view_usage(self):
        """For the clause fusion head, count how many of its clauses reference
        more than one view, i.e. encode genuine cross-view conjunctions.

        Returns a dict with per-clause view sets and the cross-view fraction.
        """
        if self.fusion != "clause" or self.fusion_head is None:
            return None
        head = self.fusion_head
        offs = self.view_offsets
        f = head.n_features
        per_clause = []
        cross = 0
        total = 0
        for c in range(head.n_classes):
            for k in range(head.K):
                include = head.ta_state[c, k] > head.N
                feats = np.nonzero(include)[0] % f   # fold negations back to feature id
                views_used = set()
                for fi in np.unique(feats):
                    v = int(np.searchsorted(offs, fi, side="right") - 1)
                    views_used.add(self.view_names[v])
                if len(views_used) == 0:
                    continue
                total += 1
                if len(views_used) >= 2:
                    cross += 1
                per_clause.append((c, k, sorted(views_used)))
        return {
            "n_active_clauses": total,
            "n_cross_view_clauses": cross,
            "cross_view_fraction": (cross / total) if total else 0.0,
            "per_clause": per_clause,
        }

    def fusion_feature_names(self):
        """Readable name for every fusion feature: ``<view>:c<clause>``."""
        names = []
        for v in range(self.n_views):
            for c in range(self.view_widths[v]):
                names.append(f"{self.view_names[v]}:c{c}")
        return names

    def explain(self, class_id, max_clauses=8, positive_only=True,
                cross_view_only=True):
        """Return readable positive-polarity fusion rules voting for a class.

        Each rule is the list of per-view clause activations a fusion clause
        conjoins. By default only the positive literals are shown (the features
        that had to fire, the human-meaningful part) and only rules that span
        more than one view are returned, so the output reads as cross-view logic
        such as ``["A:c5", "B:c7"]`` rather than a long list of negations.
        """
        if self.fusion != "clause" or self.fusion_head is None:
            return []
        names = self.fusion_feature_names()
        offs = self.view_offsets
        rules = []
        for k in range(self.fusion_head.K):
            if self.fusion_head.clause_polarity(k) <= 0:
                continue
            lits = self.fusion_head.get_clause_literals(
                class_id, k, feature_names=names, positive_only=positive_only)
            if not lits:
                continue
            if cross_view_only:
                fids = [n for n in np.nonzero(
                    self.fusion_head.ta_state[class_id, k] > self.fusion_head.N)[0]
                    % self.fusion_head.n_features]
                views = {int(np.searchsorted(offs, fi, side="right") - 1) for fi in fids}
                if len(views) < 2:
                    continue
            rules.append(lits)
            if len(rules) >= max_clauses:
                break
        return rules
