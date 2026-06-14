# Multi-HGTM experiments. Produces every number the paper reports.
#
# Usage:
#   python experiments/run_experiments.py cross_view
#   python experiments/run_experiments.py complementary
#   python experiments/run_experiments.py digits
#   python experiments/run_experiments.py cross_view_tabular   # GPU-free reference
#   python experiments/run_experiments.py all
#
# For each task and seed we train ONE set of per-view towers and reuse them for
# the single-view, late-fusion and clause-fusion comparisons, so the only thing
# that differs between late and clause fusion is the fusion head. Every per-seed
# record is written to results/<task>.jsonl and an aggregate to
# results/<task>_summary.json.
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from MultiHGTM import MultiViewHGTM                       # noqa: E402
from MultiHGTM import datasets                            # noqa: E402
from experiments import protocol                          # noqa: E402
from experiments.protocol import acc, compare, summarize  # noqa: E402


def late_fusion_predict(model, views, present=None):
    """Late fusion (vote sum) computed from a model's already-trained towers,
    so it is a fair, tower-identical baseline for the clause head."""
    present = [True] * model.n_views if present is None else present
    total = None
    for v, tower in enumerate(model.towers):
        if not present[v]:
            continue
        s = tower.score(views[v]).astype(np.int64)
        total = s if total is None else total + s
    return np.argmax(total, axis=1)


def run_task(task, make_ds, tower_specs, fusion_params, fusion_epochs,
             seeds, missing_view=False, label=None):
    label = label or task
    records = []
    print(f"\n=== {label} ===")
    for seed in seeds:
        t0 = time.time()
        ds = make_ds(seed)
        specs = [dict(s, name=nm, seed=seed + i)
                 for i, (s, nm) in enumerate(zip(tower_specs(ds), ds["view_names"]))]

        model = MultiViewHGTM(specs, fusion="clause", fusion_params=fusion_params,
                              fusion_epochs=fusion_epochs, seed=seed)
        model.fit(ds["views_train"], ds["y_train"])

        yte = ds["y_test"]
        vt = ds["views_test"]
        rec = {"seed": seed, "task": task, "n_classes": ds["n_classes"],
               "view_names": ds["view_names"]}

        # Single-view baselines (the towers alone).
        single = {}
        for v, nm in enumerate(ds["view_names"]):
            single[nm] = acc(model.predict_single_view(vt, v), yte)
        rec["single_view"] = single
        rec["best_single_view"] = max(single.values())

        # Late fusion (tower-identical) and clause fusion.
        rec["late_fusion"] = acc(late_fusion_predict(model, vt), yte)
        rec["clause_fusion"] = acc(model.predict(vt), yte)

        # Interpretability + dependence.
        usage = model.fusion_clause_view_usage()
        rec["cross_view_fraction"] = usage["cross_view_fraction"]
        rec["n_cross_view_clauses"] = usage["n_cross_view_clauses"]
        rec["n_active_clauses"] = usage["n_active_clauses"]
        rec["view_importance"] = model.view_importance(vt, yte)

        # Missing-view robustness: keep only one view at test time.
        if missing_view:
            mv = {}
            for v, nm in enumerate(ds["view_names"]):
                present = [False] * model.n_views
                present[v] = True
                mv[nm] = {
                    "clause_one_view": acc(model.predict(vt, present), yte),
                    "late_one_view": acc(late_fusion_predict(model, vt, present), yte),
                }
            rec["missing_view"] = mv

        rec["seconds"] = round(time.time() - t0, 1)
        records.append(rec)
        print(f"  seed {seed}: best_single={rec['best_single_view']:.3f} "
              f"late={rec['late_fusion']:.3f} clause={rec['clause_fusion']:.3f} "
              f"xview={rec['cross_view_fraction']:.2f} ({rec['seconds']}s)")

    summary = aggregate(task, records, missing_view)
    protocol.write_jsonl(os.path.join(protocol.RESULTS_DIR, f"{task}.jsonl"), records)
    protocol.write_json(os.path.join(protocol.RESULTS_DIR, f"{task}_summary.json"), summary)
    print_summary(summary)
    return summary


def aggregate(task, records, missing_view):
    best_single = [r["best_single_view"] for r in records]
    late = [r["late_fusion"] for r in records]
    clause = [r["clause_fusion"] for r in records]
    summary = {
        "task": task,
        "seeds": [r["seed"] for r in records],
        "best_single_view": summarize(best_single),
        "late_fusion": summarize(late),
        "clause_fusion": summarize(clause),
        "cross_view_fraction": summarize([r["cross_view_fraction"] for r in records]),
        "compare_clause_vs_late": compare("clause", clause, "late", late),
        "compare_clause_vs_best_single": compare("clause", clause, "best_single", best_single),
        "compare_late_vs_best_single": compare("late", late, "best_single", best_single),
    }
    # Per-view single accuracy means.
    view_names = records[0]["view_names"]
    summary["single_view_mean"] = {
        nm: summarize([r["single_view"][nm] for r in records]) for nm in view_names
    }
    if missing_view:
        summary["missing_view_mean"] = {
            nm: {
                "clause_one_view": summarize([r["missing_view"][nm]["clause_one_view"] for r in records]),
                "late_one_view": summarize([r["missing_view"][nm]["late_one_view"] for r in records]),
            } for nm in view_names
        }
    return summary


def print_summary(s):
    print(f"  --- {s['task']} summary (n={len(s['seeds'])} seeds) ---")
    for k in ("best_single_view", "late_fusion", "clause_fusion"):
        print(f"    {k:18s}: {s[k]['mean']:.3f} +/- {s[k]['std']:.3f}")
    c = s["compare_clause_vs_late"]
    print(f"    clause vs late : diff={c['mean_diff']:+.3f} "
          f"CI95={c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f} "
          f"wilcoxon_p={c['wilcoxon_p_greater']}")


# ----------------------------------------------------------------------
# Task configurations
# ----------------------------------------------------------------------

def task_cross_view(kind="graph"):
    def make_ds(seed):
        return datasets.make_cross_view_conjunction(
            n_train=800, n_test=500, n_noise=3, seed=seed, kind=kind,
            hypervector_size=16)

    def specs(ds):
        if kind == "graph":
            return [dict(kind="graph", number_of_clauses=80, T=80, s=5.0,
                         depth=2, message_size=32, epochs=20)] * 2
        return [dict(kind="tabular", number_of_clauses=80, T=20, s=5.0, epochs=40)] * 2

    return make_ds, specs, dict(number_of_clauses=160, T=22, s=4.0), 60


def task_complementary(kind="graph"):
    def make_ds(seed):
        return datasets.make_complementary_view(
            n_train=800, n_test=500, n_noise=3, seed=seed, kind=kind,
            hypervector_size=16)

    def specs(ds):
        if kind == "graph":
            return [dict(kind="graph", number_of_clauses=80, T=80, s=5.0,
                         depth=2, message_size=32, epochs=20)] * 2
        return [dict(kind="tabular", number_of_clauses=80, T=20, s=5.0, epochs=40)] * 2

    return make_ds, specs, dict(number_of_clauses=160, T=22, s=4.0), 60


def task_bcw():
    def make_ds(seed):
        return datasets.make_breast_cancer_views(test_frac=0.34, n_thresholds=3,
                                                 seed=seed, kind="tabular")

    def specs(ds):
        return [dict(kind="tabular", number_of_clauses=40, T=18, s=5.0, epochs=30)] * 3

    return make_ds, specs, dict(number_of_clauses=80, T=18, s=5.0), 40


def task_digits(kind="graph"):
    def make_ds(seed):
        return datasets.make_digits_two_views(
            classes=(0, 1, 2, 3), n_per_class=110, test_frac=0.34,
            seed=seed, kind=kind)

    def specs(ds):
        if kind == "graph":
            return [dict(kind="graph", number_of_clauses=150, T=200, s=10.0,
                         depth=2, message_size=64, epochs=15)] * 2
        return [dict(kind="tabular", number_of_clauses=150, T=60, s=8.0, epochs=40)] * 2

    return make_ds, specs, dict(number_of_clauses=300, T=50, s=8.0), 50


TASKS = {
    "cross_view": lambda: ("cross_view", *task_cross_view("graph"), True, "cross-view conjunction (graph)"),
    "cross_view_tabular": lambda: ("cross_view_tabular", *task_cross_view("tabular"), True, "cross-view conjunction (tabular reference)"),
    "complementary": lambda: ("complementary", *task_complementary("graph"), True, "complementary views (graph)"),
    "bcw": lambda: ("bcw", *task_bcw(), True, "breast cancer three-view (real, tabular)"),
    "digits": lambda: ("digits", *task_digits("graph"), True, "digits two-view (graph)"),
}


# Tasks run by "all". digits is excluded: the GraphTM grid encoding does not
# localise digit structure under OR-across-nodes voting without superpixel
# coordinate engineering, so it is kept opt-in rather than reported.
ALL = ["cross_view", "complementary", "bcw"]


def main(argv):
    which = argv[1] if len(argv) > 1 else "all"
    names = ALL if which == "all" else [which]
    for name in names:
        task, make_ds, specs, fp, fe, mv, label = TASKS[name]()
        run_task(task, make_ds, specs, fp, fe, protocol.SEEDS,
                 missing_view=mv, label=label)


if __name__ == "__main__":
    main(sys.argv)
