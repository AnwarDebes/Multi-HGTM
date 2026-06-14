# Changelog

All notable changes to Multi-HGTM are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versioning follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-06-14

First public release. Multi-HGTM gives every view of an input its own Graph
Tsetlin Machine tower and fuses the towers with a Tsetlin head that learns
cross-view conjunctive rules. On a cross-view interaction that no additive vote
can represent, clause fusion reaches 0.968 against 0.727 for late fusion over
five seeds.

### Added
- `MultiViewHGTM`, the orchestrator: per-view towers, clause and late fusion,
  missing-view inference, per-view attribution, and readable cross-view rules.
- `MultiClassTsetlinMachine`, a vectorised NumPy multi-class Tsetlin Machine that
  serves as both the fusion head and a GPU-free tabular tower.
- `GraphViewTower` (single-layer Graph Tsetlin Machine, CUDA) and
  `TabularViewTower` behind one tower interface.
- A public `transform` on the Graph Tsetlin Machine tower that reads out the
  per-graph clause-firing pattern.
- Datasets: the cross-view conjunction proof, the complementary routing task,
  and the three-view Wisconsin breast cancer task.
- A five-seed experiment harness with paired Wilcoxon and bootstrap intervals
  that writes every reported number to `experiments/results/`.
- The paper (`paper/multihgtm.pdf`), the architecture and novelty documents, four
  runnable examples, and a test suite of 25 tests.

### Known limitations
- The synthetic ceilings are 1.0 by construction; they isolate a mechanism
  rather than rank a benchmark.
- Towers are trained on the label (the trainable regime); stacking each tower as
  a deep machine waits on the depth credit-assignment fix tracked in the HGTM
  project.
- A Graph Tsetlin Machine over a naive image grid does not localise digit
  structure under OR-across-nodes voting, so the real-data study uses tabular
  towers on breast cancer rather than graph towers on digits.

[0.1.0]: https://github.com/AnwarDebes/Multi-HGTM/releases/tag/v0.1.0
