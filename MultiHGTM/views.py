# Per-view towers for Multi-HGTM.
#
# A "view" is one representation of a sample. Multi-HGTM trains one Tsetlin
# tower per view, each with its own automata and clause vocabulary, then reads
# every tower's per-sample clause-firing pattern through a uniform ``transform``
# interface. The fusion head (MultiHGTM.model) consumes the concatenation.
#
# Two tower kinds implement the same interface so the orchestrator is agnostic:
#
#   GraphViewTower   - a single-layer Graph Tsetlin Machine (GPU, via the HGTM
#                      library). This is the canonical Multi-HGTM tower: it
#                      does per-node clause evaluation, OR-across-nodes voting
#                      and hypervector message passing. Consumes a ``Graphs``
#                      object.
#
#   TabularViewTower - a NumPy multi-class Tsetlin Machine over a binary
#                      feature block. Used for GPU-free views, the CPU
#                      reference path and fast unit tests. Consumes an ndarray.
#
# Tower interface
# ---------------
#   fit(view_train, Y, epochs)      -> self
#   transform(view)                 -> (n_samples, n_clauses) uint8  firing bits
#   score(view)                     -> (n_samples, n_classes) int32  class sums
#   predict(view)                   -> (n_samples,)           argmax of score
#   n_clauses                       -> int, width of the transform feature block
from __future__ import annotations

import os
import sys

import numpy as np

from .tsetlin import MultiClassTsetlinMachine

# Make the sibling HGTM library importable without installation.
_HGTM_PATHS = [
    os.environ.get("HGTM_PATH", ""),
    "/home/anward/HGTM",
    os.path.join(os.path.dirname(__file__), "..", "..", "HGTM"),
]


def _ensure_hgtm_on_path():
    try:
        import HierarchicalGraphTsetlinMachine  # noqa: F401
        return True
    except Exception:
        for p in _HGTM_PATHS:
            if p and os.path.isdir(p):
                sys.path.insert(0, os.path.abspath(p))
                try:
                    import HierarchicalGraphTsetlinMachine  # noqa: F401
                    return True
                except Exception:
                    continue
    return False


class TabularViewTower:
    """A NumPy multi-class Tsetlin Machine tower over a binary feature block.

    The transform output is the per-sample clause-output pattern across the
    whole clause bank (all classes), which the fusion head reads as symbolic
    features.
    """

    kind = "tabular"

    def __init__(self, number_of_clauses=100, T=15, s=5.0, number_of_states=100,
                 boost_true_positive_feedback=True, seed=0, **_ignored):
        self.params = dict(
            number_of_clauses=number_of_clauses, T=T, s=s,
            number_of_states=number_of_states,
            boost_true_positive_feedback=boost_true_positive_feedback, seed=seed,
        )
        self.tm = MultiClassTsetlinMachine(**self.params)

    def fit(self, X, Y, epochs=50):
        self.tm.fit(np.asarray(X), np.asarray(Y), epochs=epochs)
        return self

    def transform(self, X):
        X = (np.asarray(X) > 0).astype(np.int8)
        lit = self.tm._literals(X)
        n = X.shape[0]
        out = np.zeros((n, self.tm.n_classes * self.tm.K), dtype=np.uint8)
        for i in range(n):
            co = self.tm._clause_outputs(lit[i], inference=True)   # (C, K)
            out[i] = co.reshape(-1).astype(np.uint8)
        return out

    def score(self, X):
        return self.tm.score(np.asarray(X))

    def predict(self, X):
        return self.tm.predict(np.asarray(X))

    @property
    def n_clauses(self):
        return self.tm.n_classes * self.tm.K


class GraphViewTower:
    """A single-layer Graph Tsetlin Machine tower (GPU, via the HGTM library).

    Consumes a ``Graphs`` object per call. ``fit`` trains the tower on the
    labels directly (greedy, per-view), which sidesteps the joint-stacking
    credit-assignment problem documented in the HGTM project: every tower and
    the fusion head are trained against a real supervised signal.
    """

    kind = "graph"

    def __init__(self, number_of_clauses=200, T=200, s=5.0, depth=2,
                 message_size=64, message_bits=2, number_of_state_bits=8,
                 boost_true_positive_feedback=1, max_included_literals=None,
                 grid=(16 * 13, 1, 1), block=(128, 1, 1), seed=0, **_ignored):
        if not _ensure_hgtm_on_path():
            raise ImportError(
                "GraphViewTower needs the HierarchicalGraphTsetlinMachine "
                "library (and a CUDA device). Set HGTM_PATH or install it."
            )
        from HierarchicalGraphTsetlinMachine.tm import (
            MultiClassHierarchicalGraphTsetlinMachine,
        )
        self._cls = MultiClassHierarchicalGraphTsetlinMachine
        self.params = dict(
            number_of_clauses=number_of_clauses, T=T, s=s, depth=depth,
            message_size=message_size, message_bits=message_bits,
            number_of_state_bits=number_of_state_bits,
            boost_true_positive_feedback=boost_true_positive_feedback,
            grid=grid, block=block,
        )
        if max_included_literals is not None:
            self.params["max_included_literals"] = max_included_literals
        self.model = self._cls(**self.params)
        self._K = int(number_of_clauses)

    def fit(self, graphs, Y, epochs=50):
        self.model.fit(graphs, np.asarray(Y), epochs=epochs)
        return self

    def transform(self, graphs):
        feats, _ = self.model.transform(graphs)
        return feats.astype(np.uint8)

    def score(self, graphs):
        return self.model.score(graphs)

    def predict(self, graphs):
        return self.model.predict(graphs)

    @property
    def n_clauses(self):
        return self._K


def build_tower(kind, **params):
    if kind == "graph":
        return GraphViewTower(**params)
    if kind == "tabular":
        return TabularViewTower(**params)
    raise ValueError(f"unknown tower kind {kind!r} (expected 'graph'|'tabular')")
