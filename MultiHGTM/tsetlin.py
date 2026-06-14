# A compact, vectorised multi-class Tsetlin Machine in pure NumPy.
#
# This module is the CPU reference core of Multi-HGTM. It serves two roles:
#
#   1. The fusion head. Multi-HGTM concatenates the per-view clause-firing
#      vectors produced by the Graph Tsetlin Machine towers and learns
#      cross-view conjunctive rules over them with this machine.
#
#   2. A tabular reference tower. When no GPU is available, a "view" can be a
#      plain binary feature block and its tower is an instance of this machine,
#      so the whole Multi-HGTM pipeline runs and is unit-testable on CPU.
#
# The learning rule is the canonical Tsetlin Machine of Granmo (2018,
# arXiv:1804.01508): per-class clauses with fixed +/- polarity, Type I feedback
# to combat false negatives and Type II feedback to combat false positives,
# both gated by the clipped class-sum margin. The implementation is fully
# deterministic given a seed and vectorised over the two classes that receive
# feedback on each sample, so it is fast enough for the low-dimensional symbolic
# feature spaces Multi-HGTM produces.
#
# We deliberately keep the +/- 1 vote (no learned clause weights) because the
# resulting clauses read directly as logical rules, which is the point of the
# fusion head: a Multi-HGTM decision is a small set of human-readable
# cross-view conjunctions.
from __future__ import annotations

import numpy as np

__all__ = ["MultiClassTsetlinMachine"]


class MultiClassTsetlinMachine:
    """Canonical multi-class Tsetlin Machine over binary features (NumPy).

    Parameters
    ----------
    number_of_clauses : int
        Clauses per class. Must be even; half vote positive, half negative.
    T : int
        Voting margin target. Class sums are clipped to ``[-T, T]``.
    s : float
        Specificity. Larger ``s`` yields finer-grained (more specific) clauses.
    number_of_states : int, default 100
        Half the Tsetlin automaton state range. States live in
        ``[1, 2*number_of_states]``; a literal is *included* when its state
        exceeds ``number_of_states``.
    boost_true_positive_feedback : bool, default True
        If True, reinforcing a present literal under Type I feedback is
        deterministic rather than probability ``(s-1)/s``.
    seed : int, default 0
        RNG seed. Training is reproducible given the seed and the data order.
    """

    def __init__(
        self,
        number_of_clauses,
        T,
        s,
        number_of_states=100,
        boost_true_positive_feedback=True,
        seed=0,
    ):
        if number_of_clauses % 2 != 0:
            raise ValueError("number_of_clauses must be even (half +, half -)")
        self.K = int(number_of_clauses)
        self.T = int(T)
        self.s = float(s)
        self.N = int(number_of_states)
        self.boost = bool(boost_true_positive_feedback)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

        # Clause polarity: even index -> +1, odd index -> -1.
        self.polarity = np.where(np.arange(self.K) % 2 == 0, 1, -1).astype(np.int32)

        self.ta_state = None        # (C, K, 2*n_features) int16 in [1, 2N]
        self.n_features = None
        self.n_classes = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _init_state(self, n_features, n_classes):
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        # Initialise every automaton at the exclude/include boundary (exclude).
        self.ta_state = np.full(
            (self.n_classes, self.K, 2 * self.n_features),
            self.N,
            dtype=np.int16,
        )

    def _literals(self, X):
        """Map a 0/1 feature matrix (n, f) to a literal matrix (n, 2f)."""
        X = (np.asarray(X) > 0).astype(np.int8)
        return np.concatenate([X, 1 - X], axis=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def _clause_outputs(self, literals_row, inference):
        """Clause outputs for one example. literals_row: (2f,) of {0,1}.

        Returns co with shape (C, K). A clause fires when every included
        literal is satisfied. An all-exclude clause outputs 1 during training
        and 0 during inference (the standard TM convention).
        """
        include = self.ta_state > self.N                      # (C, K, 2f) bool
        lit0 = literals_row == 0                               # (2f,) bool
        violated = np.any(include & lit0[None, None, :], axis=2)   # (C, K)
        co = ~violated
        if inference:
            empty = ~np.any(include, axis=2)                  # (C, K)
            co = co & ~empty
        return co

    def _class_sums(self, co):
        """Clipped class sums from clause outputs co (C, K)."""
        v = (co.astype(np.int32) * self.polarity[None, :]).sum(axis=1)
        return np.clip(v, -self.T, self.T)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X, Y, epochs=50, incremental=False, shuffle=True):
        X = (np.asarray(X) > 0).astype(np.int8)
        Y = np.asarray(Y).astype(np.int64)
        n, f = X.shape
        n_classes = int(Y.max() + 1) if self.n_classes is None else self.n_classes
        if self.ta_state is None or not incremental:
            self._init_state(f, max(n_classes, int(Y.max() + 1)))
        literals = self._literals(X)                          # (n, 2f)

        p_high = 1.0 if self.boost else (self.s - 1.0) / self.s
        p_low = 1.0 / self.s
        twoT = 2.0 * self.T

        for _ in range(epochs):
            order = self.rng.permutation(n) if shuffle else np.arange(n)
            for i in order:
                self._update_one(literals[i], int(Y[i]), p_high, p_low, twoT)
        return self

    def _update_one(self, L, target_class, p_high, p_low, twoT):
        C = self.n_classes
        # Pick one negative class uniformly at random.
        if C > 1:
            neg = self.rng.integers(0, C - 1)
            neg = neg + 1 if neg >= target_class else neg
        else:
            neg = None

        co = self._clause_outputs(L, inference=False)         # (C, K)
        v = self._class_sums(co)                              # (C,)

        active = [target_class] + ([neg] if neg is not None else [])
        active = np.array(active, dtype=np.int64)

        ta = self.ta_state[active].astype(np.int16)           # (A, K, 2f) copy
        co_a = co[active]                                     # (A, K)
        include_a = ta > self.N                               # (A, K, 2f)

        # Decide Type I / Type II feedback per (active class, clause).
        typeI = np.zeros((len(active), self.K), dtype=bool)
        typeII = np.zeros((len(active), self.K), dtype=bool)

        # Target class: drive class sum up.
        prob_t = (self.T - v[target_class]) / twoT
        sel_t = self.rng.random(self.K) <= prob_t
        pos = self.polarity > 0
        typeI[0] = sel_t & pos
        typeII[0] = sel_t & ~pos

        # Negative class: drive class sum down.
        if neg is not None:
            prob_n = (self.T + v[neg]) / twoT
            sel_n = self.rng.random(self.K) <= prob_n
            typeI[1] = sel_n & ~pos
            typeII[1] = sel_n & pos

        Lpos = (L == 1)[None, None, :]                        # (1,1,2f)
        Lneg = (L == 0)[None, None, :]
        co1 = co_a[:, :, None]                                # (A,K,1) bool
        rnd = self.rng.random(ta.shape)                       # (A,K,2f)

        tI = typeI[:, :, None]
        tII = typeII[:, :, None]

        # Type I: reinforce present literals, forget absent / unrecognised.
        inc_I = tI & co1 & Lpos & (rnd <= p_high)
        dec_I = tI & (((co1 & Lneg) | (~co1)) & (rnd <= p_low))
        # Type II: include absent, currently-excluded literals (make clause 0).
        inc_II = tII & co1 & Lneg & (~include_a)

        ta = ta + inc_I.astype(np.int16) - dec_I.astype(np.int16) + inc_II.astype(np.int16)
        np.clip(ta, 1, 2 * self.N, out=ta)
        self.ta_state[active] = ta

    def score(self, X):
        """Return clipped class sums, shape (n, C)."""
        X = (np.asarray(X) > 0).astype(np.int8)
        literals = self._literals(X)
        out = np.empty((X.shape[0], self.n_classes), dtype=np.int32)
        for i in range(X.shape[0]):
            co = self._clause_outputs(literals[i], inference=True)
            out[i] = self._class_sums(co)
        return out

    def predict(self, X):
        return np.argmax(self.score(X), axis=1)

    # ------------------------------------------------------------------
    # Interpretability
    # ------------------------------------------------------------------
    def get_clause_literals(self, class_id, clause_id, feature_names=None,
                            positive_only=False):
        """Return the list of included literals of one clause as readable terms.

        Each term is ``name`` (positive literal) or ``NOT name`` (negation). With
        ``positive_only`` the negations are dropped, which is usually the
        human-meaningful part of a rule (which features had to be present).
        """
        include = self.ta_state[class_id, clause_id] > self.N
        f = self.n_features
        terms = []
        for lit in np.nonzero(include)[0]:
            if lit < f:
                base = feature_names[lit] if feature_names else f"x{lit}"
                terms.append(base)
            elif not positive_only:
                base = feature_names[lit - f] if feature_names else f"x{lit - f}"
                terms.append(f"NOT {base}")
        return terms

    def clause_polarity(self, clause_id):
        return int(self.polarity[clause_id])

    def get_state(self):
        return {
            "ta_state": self.ta_state.copy(),
            "polarity": self.polarity.copy(),
            "K": self.K, "T": self.T, "s": self.s, "N": self.N,
            "boost": self.boost, "seed": self.seed,
            "n_features": self.n_features, "n_classes": self.n_classes,
        }

    def set_state(self, state):
        self.ta_state = state["ta_state"].copy()
        self.polarity = state["polarity"].copy()
        self.K, self.T, self.s, self.N = state["K"], state["T"], state["s"], state["N"]
        self.boost, self.seed = state["boost"], state["seed"]
        self.n_features, self.n_classes = state["n_features"], state["n_classes"]
        return self
