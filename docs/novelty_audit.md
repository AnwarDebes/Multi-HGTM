# Multi-HGTM novelty audit

This file records, with citations, the literature search that places Multi-HGTM
and states precisely what is new. Re-run the search the week before any
submission and update the contribution statement if a new hit appears.

## Method

Three search passes (June 2026):

1. arXiv / Google Scholar / Semantic Scholar for "multi-view Tsetlin Machine",
   "multimodal Tsetlin Machine", "multi-graph Tsetlin", "Tsetlin Machine
   fusion", "multiplex Tsetlin", "view fusion clause".
2. GitHub for repositories combining multiple Tsetlin Machines into one
   decision, and the cair group page.
3. The multi-view / multimodal learning literature, to position the
   architecture against the non-symbolic state of the art.

## Headline finding

No published work trains a **separate Graph Tsetlin Machine per view and fuses
the towers' clause-firing patterns with an interpretable Tsetlin head that
learns cross-view conjunctions**, with per-view attribution and missing-view
inference. The closest works each miss this in at least one way.

| # | Closest work | What it does | What it MISSES vs Multi-HGTM |
|---|---|---|---|
| 1 | Granmo et al., "The Tsetlin Machine Goes Deep" (arXiv:2507.14874, 2025) | A single GraphTM over one multigraph `G=(V,E,P,T)`. Lists "multimodality" as supported by encoding modalities as typed nodes/edges of one graph. | One machine, one combined graph. No per-view towers with independent automata, no interpretable cross-view fusion head, no per-view attribution, no missing-view inference. Modalities are entangled in a single symbol space. |
| 2 | Saha, Zadorozhny, Granmo, "Efficient Data Fusion using the Tsetlin Machine" (arXiv:2310.17207, 2023) | Fuses noisy dynamic data with a TM by monitoring how clause explanations change under noise. | Tabular, not graph. No separate per-modality towers; no cross-view conjunctive head; targets noise robustness, not view-structured fusion. |
| 3 | Glimsdal, Granmo, "Coalesced Multi-Output Tsetlin Machines" (arXiv:2108.07594, 2021) | Shares one clause bank across multiple **outputs** via per-output weights. | Multi-output (one input, many labels), the orthogonal axis to multi-view (many inputs, one label). Single input representation. |
| 4 | Shende et al., "Transparent Logic-Based Classification Using a Multi-Task Convolutional Tsetlin Machine" (arXiv:2510.01906, 2024) | Multi-task / multi-label convolutional TM on a single image input. | Single input modality; multi-task not multi-view; not graph-structured. |
| 5 | Saha et al., "A Relational Tsetlin Machine with Applications to NLU" (arXiv:2102.10952, 2021) | Adds relational structure to a single TM for language understanding. | One machine; relations within a single representation, not fusion of separate view-towers. |
| 6 | "Fusing Modalities by Multiplexed Graph Neural Networks" (arXiv:2210.14377, 2023) | Multimodal fusion over a multiplexed graph with GNNs. | Neural and non-interpretable; no clauses, no logical rules, no SAT-style auditability; not a Tsetlin Machine. |

The HGTM project (the depth-stacking predecessor) is a sixth neighbour: it
stacks GraphTM layers in depth with an inter-layer encoding kernel. Multi-HGTM
reuses that encoding idea across *views* rather than across *depth*, and uses it
where it is trainable: each tower learns from the label, so the fusion head
always has a real signal, unlike HGTM's joint depth stacking.

## Specific gap Multi-HGTM fills (one sentence)

No public architecture processes each view of an input with its own Graph
Tsetlin Machine tower and then fuses the towers' clause-firing patterns with a
Tsetlin head that learns interpretable cross-view conjunctive rules, providing
per-view attribution and graceful missing-view inference.

## What Multi-HGTM adds, formally

1. **Multi-view GraphTM with one tower per view**, each with independent
   automata and clause vocabulary, trained on the label.
2. **A clause-level fusion head** that learns conjunctions over the union of the
   towers' clause-firing bits, i.e. cross-view logical rules. This is the width
   analogue of the HGTM inter-layer encoding.
3. **Missing-view inference**: an absent view is an all-zero feature block, so
   any subset of views can be dropped at test time.
4. **Per-view attribution and cross-view rule readout** as first-class,
   model-faithful outputs.
5. **A trainable training scheme**: greedy per-view tower training plus a
   supervised fusion head, which sidesteps the depth-stacking credit-assignment
   collapse of HGTM.

## Why the separation result matters

We exhibit a controlled task, `y = (a1 AND b1) OR (a2 AND b2)` split across two
views, that is provably not representable as a sum of per-view scores. Additive
late fusion (a GraphTM voting ensemble) cannot solve it, while the Multi-HGTM
clause head does. This isolates the contribution: the head fuses by forming
cross-view conjunctions, not by averaging votes.

## Citation pointers

- arXiv:1804.01508 Granmo, The Tsetlin Machine (2018)
- arXiv:2507.14874 Granmo et al., The Tsetlin Machine Goes Deep (2025)
- arXiv:2310.17207 Saha et al., Efficient Data Fusion using the Tsetlin Machine (2023)
- arXiv:2108.07594 Glimsdal & Granmo, Coalesced Multi-Output Tsetlin Machines (2021)
- arXiv:2510.01906 Shende et al., Multi-Task Convolutional Tsetlin Machine (2024)
- arXiv:2102.10952 Saha et al., Relational Tsetlin Machine (2021)
- arXiv:2210.14377 Fusing Modalities by Multiplexed Graph Neural Networks (2023)
- arXiv:1304.5634 Xu et al., A Survey on Multi-view Learning (2013)
- Blum & Mitchell, Combining Labeled and Unlabeled Data with Co-Training, COLT 1998
- Baltrusaitis et al., Multimodal Machine Learning: A Survey and Taxonomy, IEEE TPAMI 2019
