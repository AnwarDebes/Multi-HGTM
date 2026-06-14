# Multi-view datasets for Multi-HGTM.
#
# Each generator returns a dict with:
#   views_train : list of per-view train representations (Graphs or ndarray)
#   views_test  : list of per-view test representations
#   y_train, y_test : label vectors
#   view_names  : list[str]
#   kind        : "graph" or "tabular" (the tower kind every view expects)
#   n_classes   : int
#   meta        : task-specific extras (raw bits, the ground-truth rule, ...)
#
# Two synthetic tasks isolate two distinct multi-view phenomena:
#
#   cross_view_conjunction  -- the load-bearing proof. The label
#       y = (a1 AND b1) OR (a2 AND b2)
#   splits across two views (a-bits in view A, b-bits in view B). It is
#   provably NOT representable as a sum of per-view scores, so additive late
#   fusion cannot reach 100%, yet every bit is marginally predictive so each
#   greedy tower still learns to expose it. Only a head that forms conjunctions
#   ACROSS views (the Multi-HGTM clause head) can solve it.
#
#   complementary_view -- a selector decides which view carries the label, so
#   each view is authoritative on half the data. The routing is itself a
#   conditional (non-additive) interaction, so the clause head solves it while
#   additive late fusion is unreliable. This task drives the missing-view study:
#   when a view is dropped the clause head falls back to the views that remain.
#
# Two real tasks. breast_cancer_views uses the canonical multi-view structure of
# the Wisconsin diagnostic data: its 30 features form three views (mean,
# standard-error, worst), each a different measurement of the same cell nuclei.
# digits_two_views builds two graph views of a handwritten digit (kept for the
# graph-tower path, though GraphTM image encoding is harder to tune).
from __future__ import annotations

import numpy as np

from .views import _ensure_hgtm_on_path

# ----------------------------------------------------------------------
# Graph encoding helpers
# ----------------------------------------------------------------------


def _bits_to_graphs(bits, n_bits, hypervector_size=32, init_with=None):
    _ensure_hgtm_on_path()
    """Encode each row of ``bits`` (n, n_bits) as a small typed graph.

    Layout per sample: ``n_bits`` "Bit" nodes, each carrying ``b{i}_on`` or
    ``b{i}_off``, plus one "Hub" node. Every bit node has a typed edge to the
    hub and the hub has a typed edge back, so depth>=2 message passing lets a
    hub clause combine bits while a bit-node clause can read a single bit.
    """
    from HierarchicalGraphTsetlinMachine.graphs import Graphs

    n = bits.shape[0]
    symbols = []
    for i in range(n_bits):
        symbols += [f"b{i}_on", f"b{i}_off"]

    g = Graphs(n, symbols=symbols, hypervector_size=hypervector_size,
               hypervector_bits=2, init_with=init_with)
    for gi in range(n):
        g.set_number_of_graph_nodes(gi, n_bits + 1)
    g.prepare_node_configuration()
    for gi in range(n):
        for i in range(n_bits):
            g.add_graph_node(gi, f"bit{i}", 1, node_type_name="Bit")
        g.add_graph_node(gi, "hub", n_bits, node_type_name="Hub")
    g.prepare_edge_configuration()
    for gi in range(n):
        for i in range(n_bits):
            g.add_graph_node_edge(gi, f"bit{i}", "hub", "to_hub")
            g.add_graph_node_edge(gi, "hub", f"bit{i}", "from_hub")
    for gi in range(n):
        for i in range(n_bits):
            g.add_graph_node_property(gi, f"bit{i}", f"b{i}_on" if bits[gi, i] else f"b{i}_off")
    g.encode()
    return g


def _grid_to_graphs(symbol_grid, symbol_set, side, hypervector_size=64, init_with=None):
    """Encode (n, side*side) integer symbol ids as a 4-neighbour grid graph.

    Node ``r*side+c`` carries symbol ``s{value}`` and connects to its up/down/
    left/right neighbours with direction-typed edges. This is the GraphTM
    superpixel-style encoding.
    """
    _ensure_hgtm_on_path()
    from HierarchicalGraphTsetlinMachine.graphs import Graphs

    n = symbol_grid.shape[0]
    symbols = [f"s{v}" for v in symbol_set]
    g = Graphs(n, symbols=symbols, hypervector_size=hypervector_size,
               hypervector_bits=2, init_with=init_with)
    npix = side * side
    for gi in range(n):
        g.set_number_of_graph_nodes(gi, npix)
    g.prepare_node_configuration()

    def deg(r, c):
        d = 0
        if r > 0: d += 1
        if r < side - 1: d += 1
        if c > 0: d += 1
        if c < side - 1: d += 1
        return d

    for gi in range(n):
        for r in range(side):
            for c in range(side):
                g.add_graph_node(gi, r * side + c, deg(r, c), node_type_name="Pixel")
    g.prepare_edge_configuration()
    for gi in range(n):
        for r in range(side):
            for c in range(side):
                node = r * side + c
                if r > 0: g.add_graph_node_edge(gi, node, (r - 1) * side + c, "up")
                if r < side - 1: g.add_graph_node_edge(gi, node, (r + 1) * side + c, "down")
                if c > 0: g.add_graph_node_edge(gi, node, r * side + (c - 1), "left")
                if c < side - 1: g.add_graph_node_edge(gi, node, r * side + (c + 1), "right")
    for gi in range(n):
        for p in range(npix):
            g.add_graph_node_property(gi, p, f"s{int(symbol_grid[gi, p])}")
    g.encode()
    return g


# ----------------------------------------------------------------------
# Synthetic task 1: cross-view conjunction (load-bearing)
# ----------------------------------------------------------------------


def make_cross_view_conjunction(n_train=600, n_test=400, n_noise=3, seed=0,
                                kind="graph", hypervector_size=32):
    """y = (a1 AND b1) OR (a2 AND b2), a-bits in view A, b-bits in view B."""
    rng = np.random.default_rng(seed)

    def sample(n):
        a = rng.integers(0, 2, size=(n, 2 + n_noise))
        b = rng.integers(0, 2, size=(n, 2 + n_noise))
        y = ((a[:, 0] & b[:, 0]) | (a[:, 1] & b[:, 1])).astype(np.int64)
        return a, b, y

    a_tr, b_tr, y_tr = sample(n_train)
    a_te, b_te, y_te = sample(n_test)
    n_bits = 2 + n_noise

    if kind == "tabular":
        views_train = [a_tr.astype(np.uint8), b_tr.astype(np.uint8)]
        views_test = [a_te.astype(np.uint8), b_te.astype(np.uint8)]
    else:
        gA_tr = _bits_to_graphs(a_tr, n_bits, hypervector_size)
        gB_tr = _bits_to_graphs(b_tr, n_bits, hypervector_size)
        gA_te = _bits_to_graphs(a_te, n_bits, hypervector_size, init_with=gA_tr)
        gB_te = _bits_to_graphs(b_te, n_bits, hypervector_size, init_with=gB_tr)
        views_train = [gA_tr, gB_tr]
        views_test = [gA_te, gB_te]

    return dict(
        views_train=views_train, views_test=views_test,
        y_train=y_tr, y_test=y_te,
        view_names=["A", "B"], kind=kind, n_classes=2,
        meta=dict(rule="(a1 & b1) | (a2 & b2)", n_noise=n_noise,
                  bits=dict(a_test=a_te, b_test=b_te)),
    )


# ----------------------------------------------------------------------
# Synthetic task 2: complementary views (selector routing)
# ----------------------------------------------------------------------


def make_complementary_view(n_train=600, n_test=400, n_noise=3, seed=0,
                            kind="graph", hypervector_size=32):
    """A selector bit s decides which view holds the label:
    y = a_content if s==0 else b_content. Both views carry s and their own
    content bit, so each view is authoritative on half the data."""
    rng = np.random.default_rng(seed)

    def sample(n):
        s = rng.integers(0, 2, size=n)
        ca = rng.integers(0, 2, size=n)
        cb = rng.integers(0, 2, size=n)
        y = np.where(s == 0, ca, cb).astype(np.int64)
        noise_a = rng.integers(0, 2, size=(n, n_noise))
        noise_b = rng.integers(0, 2, size=(n, n_noise))
        # view A bits: [selector, content_a, noise...]; view B: [selector, content_b, noise...]
        A = np.column_stack([s, ca, noise_a])
        B = np.column_stack([s, cb, noise_b])
        return A.astype(np.uint8), B.astype(np.uint8), y

    A_tr, B_tr, y_tr = sample(n_train)
    A_te, B_te, y_te = sample(n_test)
    n_bits = 2 + n_noise

    if kind == "tabular":
        views_train = [A_tr, B_tr]
        views_test = [A_te, B_te]
    else:
        gA_tr = _bits_to_graphs(A_tr, n_bits, hypervector_size)
        gB_tr = _bits_to_graphs(B_tr, n_bits, hypervector_size)
        gA_te = _bits_to_graphs(A_te, n_bits, hypervector_size, init_with=gA_tr)
        gB_te = _bits_to_graphs(B_te, n_bits, hypervector_size, init_with=gB_tr)
        views_train = [gA_tr, gB_tr]
        views_test = [gA_te, gB_te]

    return dict(
        views_train=views_train, views_test=views_test,
        y_train=y_tr, y_test=y_te,
        view_names=["A", "B"], kind=kind, n_classes=2,
        meta=dict(rule="a_content if selector==0 else b_content", n_noise=n_noise),
    )


# ----------------------------------------------------------------------
# Real task: the three feature-group views of Wisconsin breast cancer
# ----------------------------------------------------------------------


def _thermometer(train, test, n_thresholds=4):
    """Monotonic thermometer encoding of continuous features into 0/1, with
    per-feature thresholds taken from the train quantiles."""
    qs = np.linspace(0, 1, n_thresholds + 2)[1:-1]
    out_tr, out_te = [], []
    for j in range(train.shape[1]):
        thr = np.quantile(train[:, j], qs)
        out_tr.append((train[:, j][:, None] >= thr[None, :]).astype(np.uint8))
        out_te.append((test[:, j][:, None] >= thr[None, :]).astype(np.uint8))
    return np.concatenate(out_tr, axis=1), np.concatenate(out_te, axis=1)


def make_breast_cancer_views(test_frac=0.34, n_thresholds=4, seed=0, kind="tabular"):
    """Wisconsin diagnostic breast cancer as a three-view problem.

    The 30 features split into three standard groups, the mean, the standard
    error, and the worst (largest) value of ten cell-nucleus measurements. Each
    group is a view of the same tumour; the label is malignant vs benign. Each
    feature is thermometer-encoded into binary literals.
    """
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    X, Y = data.data, data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    te = np.zeros(n, dtype=bool); te[:int(round(n * test_frac))] = True
    rng.shuffle(te)

    groups = [slice(0, 10), slice(10, 20), slice(20, 30)]
    names = ["mean", "stderr", "worst"]
    views_train, views_test = [], []
    for g in groups:
        tr, tev = _thermometer(X[~te, g], X[te, g], n_thresholds)
        views_train.append(tr); views_test.append(tev)

    if kind != "tabular":
        raise ValueError("breast_cancer_views is a tabular multi-view task")

    return dict(
        views_train=views_train, views_test=views_test,
        y_train=Y[~te], y_test=Y[te],
        view_names=names, kind="tabular", n_classes=2,
        meta=dict(source="sklearn load_breast_cancer", n_thresholds=n_thresholds),
    )


# ----------------------------------------------------------------------
# Real task: two graph views of handwritten digits
# ----------------------------------------------------------------------


def make_digits_two_views(classes=(0, 1, 2, 3), n_per_class=120, test_frac=0.34,
                          seed=0, kind="graph"):
    """Two graph views of sklearn 8x8 digits.

    View "intensity": each pixel node carries a 3-level thermometer symbol of
    its intensity. View "gradient": each pixel node carries its dominant local
    gradient direction (flat / horizontal / vertical / diagonal). The two views
    encode complementary structure of the same image.
    """
    from sklearn.datasets import load_digits

    d = load_digits()
    X, Y = d.images, d.target
    rng = np.random.default_rng(seed)

    idx = []
    for c in classes:
        ci = np.where(Y == c)[0]
        rng.shuffle(ci)
        idx.append(ci[:n_per_class])
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    X, Y = X[idx], Y[idx]
    remap = {c: i for i, c in enumerate(classes)}
    Y = np.array([remap[int(y)] for y in Y], dtype=np.int64)

    side = 8
    # Intensity view: 3-level threshold per pixel.
    inten = np.zeros((X.shape[0], side * side), dtype=np.int64)
    flat = X.reshape(X.shape[0], -1)
    inten[flat >= 5] = 1
    inten[flat >= 10] = 2

    # Gradient view: dominant local gradient direction id in {0,1,2,3}.
    grad = np.zeros_like(inten)
    for i in range(X.shape[0]):
        img = X[i]
        gx = np.zeros((side, side)); gy = np.zeros((side, side))
        gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
        gy[1:-1, :] = img[2:, :] - img[:-2, :]
        mag = np.abs(gx) + np.abs(gy)
        direction = np.zeros((side, side), dtype=np.int64)        # 0 = flat
        ang = np.arctan2(gy, gx)
        bucket = (((ang + np.pi) / (np.pi / 2)).astype(int) % 4) + 1   # 1..4
        direction[mag >= 4] = bucket[mag >= 4]
        grad[i] = direction.reshape(-1)

    n = X.shape[0]
    n_test = int(round(n * test_frac))
    te = np.zeros(n, dtype=bool); te[:n_test] = True
    rng.shuffle(te)

    if kind == "tabular":
        # one-hot the symbol grids
        def onehot(gridv, k):
            oh = np.zeros((gridv.shape[0], gridv.shape[1] * k), dtype=np.uint8)
            for v in range(k):
                oh[:, v::k] = (gridv == v)
            return oh
        vi = onehot(inten, 3); vg = onehot(grad, 5)
        views_train = [vi[~te], vg[~te]]
        views_test = [vi[te], vg[te]]
    else:
        gi_tr = _grid_to_graphs(inten[~te], range(3), side)
        gg_tr = _grid_to_graphs(grad[~te], range(5), side)
        gi_te = _grid_to_graphs(inten[te], range(3), side, init_with=gi_tr)
        gg_te = _grid_to_graphs(grad[te], range(5), side, init_with=gg_tr)
        views_train = [gi_tr, gg_tr]
        views_test = [gi_te, gg_te]

    return dict(
        views_train=views_train, views_test=views_test,
        y_train=Y[~te], y_test=Y[te],
        view_names=["intensity", "gradient"], kind=kind, n_classes=len(classes),
        meta=dict(classes=list(classes)),
    )
