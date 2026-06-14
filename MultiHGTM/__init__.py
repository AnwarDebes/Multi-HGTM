"""Multi-HGTM: the Multi-View Hierarchical Graph Tsetlin Machine.

Multi-HGTM processes each view (modality, relation, or alternative graph
construction) of a sample with its own Graph Tsetlin Machine tower, then fuses
the towers' per-sample clause-firing patterns with an interpretable Tsetlin
fusion head that learns conjunctive rules ACROSS views. It is the canonical
generalisation of the ad-hoc dual-graph / tri-graph / multi-graph Tsetlin
systems, and it keeps views modular, which buys missing-view inference,
per-view attribution, and cross-view rule interpretability.

Public surface
--------------
    from MultiHGTM import MultiViewHGTM
    from MultiHGTM.tsetlin import MultiClassTsetlinMachine
    from MultiHGTM.views import GraphViewTower, TabularViewTower
    from MultiHGTM import datasets

A "graph" view needs the HierarchicalGraphTsetlinMachine library and a CUDA
device. A "tabular" view runs anywhere in pure NumPy and gives a GPU-free
reference path for the whole architecture.
"""
from .model import MultiViewHGTM
from .tsetlin import MultiClassTsetlinMachine
from .views import GraphViewTower, TabularViewTower, build_tower

__version__ = "0.1.0"

__all__ = [
    "MultiViewHGTM",
    "MultiClassTsetlinMachine",
    "GraphViewTower",
    "TabularViewTower",
    "build_tower",
    "__version__",
]
