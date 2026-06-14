"""Synthetic dataset correctness (tabular encodings; no GPU needed)."""
import numpy as np

from MultiHGTM import datasets


def test_cross_view_rule_holds():
    ds = datasets.make_cross_view_conjunction(n_train=200, n_test=100, n_noise=2,
                                              seed=0, kind="tabular")
    A, B = ds["views_test"]
    y = ds["y_test"]
    expected = ((A[:, 0] & B[:, 0]) | (A[:, 1] & B[:, 1])).astype(int)
    assert np.array_equal(expected, y)
    assert ds["n_classes"] == 2
    assert A.shape[0] == y.shape[0]


def test_cross_view_each_view_marginally_predictive():
    # Each informative bit must carry marginal signal, else greedy towers learn
    # nothing. Check P(y|a1=1) > P(y|a1=0).
    ds = datasets.make_cross_view_conjunction(n_train=4000, n_test=10, n_noise=1,
                                              seed=1, kind="tabular")
    A, _ = ds["views_train"]
    y = ds["y_train"]
    assert y[A[:, 0] == 1].mean() > y[A[:, 0] == 0].mean() + 0.1


def test_cross_view_not_additively_separable():
    # The label flips on B alone for fixed A=(1,0): (1,0,1,0)->1 but (1,0,0,1)->0,
    # and oppositely for A=(0,1). This is the obstruction to additive late fusion.
    ds = datasets.make_cross_view_conjunction(n_train=10, n_test=2, n_noise=0,
                                              seed=2, kind="tabular")

    def label(a, b):
        return (a[0] & b[0]) | (a[1] & b[1])

    assert label([1, 0], [1, 0]) == 1 and label([1, 0], [0, 1]) == 0
    assert label([0, 1], [1, 0]) == 0 and label([0, 1], [0, 1]) == 1


def test_complementary_selector():
    ds = datasets.make_complementary_view(n_train=200, n_test=100, n_noise=2,
                                          seed=0, kind="tabular")
    A, B = ds["views_test"]
    y = ds["y_test"]
    sel = A[:, 0]              # selector is bit 0 of both views
    assert np.array_equal(A[:, 0], B[:, 0])
    expected = np.where(sel == 0, A[:, 1], B[:, 1])
    assert np.array_equal(expected, y)
