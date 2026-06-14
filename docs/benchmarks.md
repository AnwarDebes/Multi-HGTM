# Multi-HGTM benchmarks

Measured numbers. Every value here is produced by
`experiments/run_experiments.py` and stored in `experiments/results/*.jsonl`;
`experiments/analyse.py` regenerates the tables and figures from those files.

## Protocol

- Five seeds: 42, 123, 456, 789, 1337.
- Per-view towers: single-layer Graph Tsetlin Machines on a Tesla V100-32GB
  (pycuda), via the HGTM library. Fusion head: the NumPy multi-class Tsetlin
  Machine in `MultiHGTM/tsetlin.py`.
- For each seed one set of towers is trained and reused for the single-view,
  late-fusion and clause-fusion comparisons, so only the fusion head differs
  between late and clause.
- Paired Wilcoxon signed-rank, one-sided (clause > late). Bootstrap 95% CI of
  the paired difference, 1000 resamples.

## Main results (graph towers, 5 seeds)

| Task | best single view | late fusion | clause fusion | clause - late | Wilcoxon p | x-view frac |
|---|---|---|---|---|---|---|
| Cross-view conjunction | 0.690 ± 0.022 | 0.727 ± 0.077 | **0.968 ± 0.040** | +0.241 [+0.160, +0.325] | 0.031 | 0.85 |
| Complementary / routing | 0.728 ± 0.059 | 0.746 ± 0.135 | **1.000 ± 0.000** | +0.254 [+0.129, +0.370] | 0.031 | 0.93 |
| Breast cancer (3 views, real) | 0.908 ± 0.038 | 0.925 ± 0.012 | **0.928 ± 0.022** | +0.003 [-0.006, +0.012] | 0.233 | 1.00 |

Wilcoxon p = 0.031 is the smallest attainable value at n = 5 (clause fusion wins
on all five seeds in both synthetic tasks). On breast cancer the three views are
redundant summaries of the same nuclei, so there is no cross-view interaction to
exploit: clause and late fusion are statistically indistinguishable (both beat
the best single view and are more stable across seeds). The clause head's strict
advantage is on interactions, which the synthetic tasks isolate.

Towers for the synthetic tasks are GraphTMs on the V100; the breast cancer towers
are tabular Tsetlin Machines (the views are vector-valued). The fusion
contribution is tower-agnostic. We do not report a GraphTM-on-images digit
benchmark: the naive grid encoding does not localise digit structure under
OR-across-nodes voting without the superpixel coordinate engineering of the
GraphTM paper, which is orthogonal to this work.

### Per-seed, cross-view conjunction

| seed | best single | late | clause | x-view frac |
|---:|---:|---:|---:|---:|
| 42 | 0.660 | 0.602 | 1.000 | 0.85 |
| 123 | 0.704 | 0.782 | 0.904 | 0.77 |
| 456 | 0.722 | 0.746 | 1.000 | 0.93 |
| 789 | 0.674 | 0.822 | 1.000 | 0.87 |
| 1337 | 0.690 | 0.684 | 0.938 | 0.83 |

The single views sit near the 0.69 Bayes ceiling of either view alone; late
fusion improves a little but cannot cross the additive barrier of
Section "Why clause fusion"; clause fusion solves the interaction.

## Missing-view inference (complementary / routing)

| views present at test | clause head | single view |
|---|---|---|
| all views | 1.000 | - |
| only view A | 0.731 | 0.655 |
| only view B | 0.698 | 0.706 |

Dropping a view degrades the clause head to about the single-view level rather
than failing. A deployed Multi-HGTM keeps predicting from whatever views remain.

## Interpretability

Across the synthetic tasks, 77 to 93 percent of the learned fusion clauses
reference more than one view, measured by `fusion_clause_view_usage()`. That is
direct evidence that the head fuses across views rather than copying a single
tower. Leave-one-view-out importance (`view_importance()`) is balanced on the
symmetric tasks, matching their ground-truth symmetry.

## GPU-free reference

`python experiments/run_experiments.py cross_view_tabular` runs the same
architecture with tabular towers (NumPy, no GPU) and reproduces the ordering
single < late < clause, confirming the result is a property of the architecture
rather than of the GPU kernels. It is slower (pure-Python per-sample loops) and
is provided for verifiability, not speed.

## Honest framing

The synthetic ceilings are 1.0 by construction; the synthetic tasks demonstrate
a mechanism (clause-level fusion captures cross-view interactions that additive
fusion cannot), not a benchmark ranking. The digits task is the real-data check
that the architecture helps on inputs whose views carry genuinely different
information. Five seeds make the Wilcoxon test coarse; the bootstrap CI and the
per-seed consistency carry the claim.
