# The canonical definition of Multi-HGTM

Multi-HGTM is the multi-view generalisation of the Hierarchical Graph Tsetlin
Machine. Where HGTM stacks Graph Tsetlin Machine (GraphTM) layers in *depth*,
Multi-HGTM stacks them in *width*: one tower per view of the input, then a
single Tsetlin fusion head that reasons across the towers. This document fixes
the definition the library implements.

## 1. The multi-view setting

A sample is a tuple of `V` views

```
G = (G^(1), G^(2), ..., G^(V))
```

where view `G^(v)` is a typed graph (a modality, a relation, or an alternative
graph construction of the same object). The views may differ in node and edge
vocabulary, in size, and in semantics. The supervised target `y` is shared.

The multi-view setting is the natural home for the ad-hoc multi-graph Tsetlin
systems that already exist as point solutions: a claim graph plus an evidence
graph; an action graph, a context graph and a policy graph; a candidate graph
plus a reference graph. Each is a special case `V = 2`, `V = 3`, ... of one
architecture. Multi-HGTM is that architecture.

## 2. The two stages

### Stage 1 - per-view towers

Tower `v` is a single-layer GraphTM with its own automata, clause vocabulary,
threshold `T_v`, specificity `s_v` and message-passing depth `D_v`. It is
trained directly on the label `y`. After training it exposes, for each input
graph, its per-graph clause-firing pattern

```
phi^(v)(G^(v)) in {0, 1}^{K_v},   phi^(v)_k = OR over nodes n of [clause k fired at node n]
```

This is the GraphTM `transform`: the OR-across-nodes aggregation the machine
already uses for voting, read out as a symbolic feature vector of width `K_v`.

Because every tower is trained against the true label, Stage 1 never relies on
the joint inter-layer credit assignment that collapses in HGTM (the
chicken-and-egg failure documented in `HGTM/docs/benchmarks.md`). Each tower
receives a real supervised signal. This is a deliberate design choice: width
stacking is trainable where depth stacking, today, is not.

### Stage 2 - the fusion head

The per-view patterns are concatenated into a single symbolic vector

```
Phi(G) = [ phi^(1) ; phi^(2) ; ... ; phi^(V) ] in {0, 1}^{sum_v K_v}
```

and a fusion head reasons over it. Two heads are defined.

**Clause fusion (the canonical Multi-HGTM).** A Tsetlin Machine learns
conjunctive rules over `Phi(G)`:

```
clause = (view-a clause i fired) AND (view-b clause j did NOT fire) AND ...
class_sum[c] = sum_clauses polarity(clause) * clause(Phi(G))
predict argmax_c class_sum[c]
```

A clause may mix literals from several views, so the head expresses genuine
cross-view conjunctions. This is the width analogue of the HGTM inter-layer
encoding: a tower's clause outputs become literals for the next stage, exactly
as a layer's clause outputs become literals for the next layer in HGTM. The
literal space of the fusion head is precisely the union of the towers' clause
vocabularies, so each fusion rule reads back as a statement about named
per-view clauses.

**Late fusion (the ensemble baseline).** Per-view class sums are added:

```
class_sum[c] = sum_v tower_v.class_sum[c]
predict argmax_c class_sum[c]
```

Late fusion is additive in the per-view scores and therefore cannot represent a
label whose dependence on the views is non-additive (any cross-view XOR-like
interaction). It is included as the baseline the clause head must beat.

## 3. What the modularity buys

Keeping the views in separate towers, rather than folding them into one
combined graph as a single GraphTM would, yields three properties a single
machine does not have:

1. **Missing-view inference.** Any subset of views may be dropped at test time.
   An absent view contributes an all-zero block to `Phi(G)`, which is exactly
   how the fusion head sees a missing modality, so inference degrades
   gracefully instead of failing.

2. **Per-view attribution.** Ablating a view (zeroing its block) and measuring
   the resulting accuracy drop and decision-flip rate gives a direct,
   model-faithful importance score for each view.

3. **Cross-view rule interpretability.** Each fusion clause names the per-view
   clauses it conjoins, so a Multi-HGTM decision is a small set of readable
   cross-view rules. The fraction of fusion clauses that reference more than
   one view is a measurable indicator that the head genuinely fuses.

## 4. How the axes collapse

| views V | fusion | observed model |
|---|---|---|
| 1 | - | a single GraphTM (Granmo et al. 2025) |
| >= 2 | late | a GraphTM voting ensemble |
| >= 2 | clause | **Multi-HGTM, the canonical contribution** |

Setting `V = 1` recovers a single-view GraphTM exactly. Setting the fusion to
late recovers a standard voting ensemble. The contribution is the `V >= 2`,
clause-fusion path: separate GraphTM towers glued by an interpretable Tsetlin
head that learns cross-view conjunctions.

## 5. Relation to HGTM's three depth axes

HGTM exposes layer count `L`, message-passing rounds `D`, and automaton
bit-depth. Multi-HGTM adds a fourth, orthogonal axis: **view count `V`**.
The two compose. A tower may itself be a deep HGTM (`L >= 2`) once HGTM's
depth credit assignment is solved; until then each tower is a single
GraphTM layer (`L = 1`, `D >= 1`), which is the trainable regime.

## References

- Granmo, O.-C. The Tsetlin Machine. arXiv:1804.01508, 2018.
- Granmo, O.-C. et al. The Tsetlin Machine Goes Deep: Logical Learning and
  Reasoning With Graphs. arXiv:2507.14874, 2025.
- Glimsdal, S. and Granmo, O.-C. Coalesced Multi-Output Tsetlin Machines with
  Clause Sharing. arXiv:2108.07594, 2021.
- Saha, R., Zadorozhny, V. I., Granmo, O.-C. Efficient Data Fusion using the
  Tsetlin Machine. arXiv:2310.17207, 2023.
- Blum, A. and Mitchell, T. Combining Labeled and Unlabeled Data with
  Co-Training. COLT 1998.
- Anwar. Hierarchical Graph Tsetlin Machine (HGTM), University of Agder, 2026.
