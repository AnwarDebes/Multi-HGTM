"""The NumPy multi-class Tsetlin Machine: correctness and determinism."""
import numpy as np

from MultiHGTM.tsetlin import MultiClassTsetlinMachine


def test_xor():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(400, 2))
    Y = (X[:, 0] ^ X[:, 1]).astype(int)
    tm = MultiClassTsetlinMachine(number_of_clauses=10, T=15, s=3.9, seed=2)
    tm.fit(X, Y, epochs=120)
    Xt = rng.integers(0, 2, size=(400, 2))
    Yt = (Xt[:, 0] ^ Xt[:, 1]).astype(int)
    assert (tm.predict(Xt) == Yt).mean() > 0.95


def test_multiclass_onehot():
    rng = np.random.default_rng(3)
    n, f = 400, 9
    Y = rng.integers(0, 3, size=n)
    X = np.zeros((n, f), dtype=int)
    for i in range(n):
        X[i, Y[i] * 3] = 1  # class c <-> feature 3c on
    tm = MultiClassTsetlinMachine(number_of_clauses=18, T=15, s=5.0, seed=4)
    tm.fit(X, Y, epochs=40)
    assert (tm.predict(X) == Y).mean() > 0.9


def test_determinism():
    rng = np.random.default_rng(5)
    X = rng.integers(0, 2, size=(200, 4))
    Y = (X[:, 0] & X[:, 1]).astype(int)
    a = MultiClassTsetlinMachine(number_of_clauses=8, T=10, s=4.0, seed=11).fit(X, Y, epochs=20)
    b = MultiClassTsetlinMachine(number_of_clauses=8, T=10, s=4.0, seed=11).fit(X, Y, epochs=20)
    assert np.array_equal(a.ta_state, b.ta_state)


def test_save_load_roundtrip():
    rng = np.random.default_rng(6)
    X = rng.integers(0, 2, size=(200, 4))
    Y = (X[:, 0] ^ X[:, 1]).astype(int)
    tm = MultiClassTsetlinMachine(number_of_clauses=10, T=12, s=4.0, seed=7).fit(X, Y, epochs=60)
    state = tm.get_state()
    tm2 = MultiClassTsetlinMachine(number_of_clauses=10, T=12, s=4.0, seed=0).set_state(state)
    assert np.array_equal(tm.predict(X), tm2.predict(X))


def test_clause_literals_readable():
    rng = np.random.default_rng(8)
    X = rng.integers(0, 2, size=(300, 4))
    Y = (X[:, 0] & ~X[:, 1] & 1).astype(int)
    tm = MultiClassTsetlinMachine(number_of_clauses=10, T=12, s=5.0, seed=9).fit(X, Y, epochs=60)
    lits = tm.get_clause_literals(1, 0, feature_names=["p", "q", "r", "s"])
    assert all(isinstance(t, str) for t in lits)


def test_requires_even_clauses():
    import pytest
    with pytest.raises(ValueError):
        MultiClassTsetlinMachine(number_of_clauses=7, T=10, s=4.0)
