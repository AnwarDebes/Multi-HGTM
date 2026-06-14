# Build the paper's tables and figures from results/*_summary.json.
#
#   python experiments/analyse.py
#
# Writes:
#   paper/figures/main_results.png      bar chart per task (single/late/clause)
#   paper/figures/cross_view_seeds.png  per-seed clause-vs-late on the load-bearing task
#   paper/figures/missing_view.png      missing-view degradation
#   results/RESULTS.md                  consolidated markdown tables
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(FIGS, exist_ok=True)

PRETTY = {
    "cross_view": "Cross-view conjunction",
    "cross_view_tabular": "Cross-view (tabular ref.)",
    "complementary": "Complementary / routing",
    "bcw": "Breast cancer (3 views)",
    "digits": "Digits two-view",
}


def load(task):
    p = os.path.join(RESULTS, f"{task}_summary.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def load_jsonl(task):
    p = os.path.join(RESULTS, f"{task}.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f]


def main():
    tasks = [t for t in ["cross_view", "complementary", "bcw", "digits", "cross_view_tabular"]
             if load(t)]
    summaries = {t: load(t) for t in tasks}

    # ---- main bar chart ----
    fig, ax = plt.subplots(figsize=(1.8 + 1.7 * len(tasks), 4))
    methods = ["best_single_view", "late_fusion", "clause_fusion"]
    labels = ["best single view", "late fusion", "clause fusion (Multi-HGTM)"]
    colors = ["#9aa0a6", "#4c8bf5", "#e8710a"]
    width = 0.26
    x = np.arange(len(tasks))
    for mi, (m, lab, col) in enumerate(zip(methods, labels, colors)):
        means = [summaries[t][m]["mean"] for t in tasks]
        stds = [summaries[t][m]["std"] for t in tasks]
        ax.bar(x + (mi - 1) * width, means, width, yerr=stds, capsize=3,
               label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY.get(t, t) for t in tasks], rotation=12, ha="right")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.4, 1.03)
    ax.axhline(0.5, ls=":", c="k", lw=0.7, alpha=0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Multi-HGTM: single view vs late fusion vs clause fusion (5 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "main_results.png"), dpi=160)
    plt.close(fig)

    # ---- per-seed scatter on the load-bearing task ----
    if load_jsonl("cross_view"):
        recs = load_jsonl("cross_view")
        fig, ax = plt.subplots(figsize=(5, 4))
        seeds = [r["seed"] for r in recs]
        ax.plot(range(len(seeds)), [r["best_single_view"] for r in recs], "o-",
                color="#9aa0a6", label="best single view")
        ax.plot(range(len(seeds)), [r["late_fusion"] for r in recs], "s-",
                color="#4c8bf5", label="late fusion")
        ax.plot(range(len(seeds)), [r["clause_fusion"] for r in recs], "D-",
                color="#e8710a", label="clause fusion")
        ax.set_xticks(range(len(seeds)))
        ax.set_xticklabels(seeds)
        ax.set_xlabel("seed"); ax.set_ylabel("test accuracy")
        ax.set_ylim(0.4, 1.03); ax.legend(fontsize=8)
        ax.set_title("Cross-view conjunction: clause fusion wins every seed")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "cross_view_seeds.png"), dpi=160)
        plt.close(fig)

    # ---- missing-view degradation ----
    mv_tasks = [t for t in tasks if summaries[t].get("missing_view_mean")]
    if mv_tasks:
        fig, axes = plt.subplots(1, len(mv_tasks), figsize=(4 * len(mv_tasks), 3.6),
                                 squeeze=False)
        for ax, t in zip(axes[0], mv_tasks):
            s = summaries[t]
            vnames = list(s["missing_view_mean"])
            full = s["clause_fusion"]["mean"]
            clause_one = [s["missing_view_mean"][v]["clause_one_view"]["mean"] for v in vnames]
            late_one = [s["missing_view_mean"][v]["late_one_view"]["mean"] for v in vnames]
            xx = np.arange(len(vnames))
            ax.axhline(full, ls="--", c="#e8710a", label="clause, all views")
            ax.bar(xx - 0.2, clause_one, 0.4, color="#e8710a", alpha=0.8, label="clause, this view only")
            ax.bar(xx + 0.2, late_one, 0.4, color="#4c8bf5", alpha=0.8, label="single view")
            ax.set_xticks(xx); ax.set_xticklabels([f"only {v}" for v in vnames])
            ax.set_ylim(0.4, 1.03); ax.set_title(PRETTY.get(t, t)); ax.set_ylabel("accuracy")
            ax.legend(fontsize=7)
        fig.suptitle("Missing-view inference: graceful degradation")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "missing_view.png"), dpi=160)
        plt.close(fig)

    # ---- markdown tables ----
    lines = ["# Multi-HGTM consolidated results\n"]
    lines.append("| task | best single | late fusion | clause fusion | clause-late | Wilcoxon p | x-view frac |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in tasks:
        s = summaries[t]
        c = s["compare_clause_vs_late"]
        lines.append(
            f"| {PRETTY.get(t, t)} | {s['best_single_view']['mean']:.3f}±{s['best_single_view']['std']:.3f} "
            f"| {s['late_fusion']['mean']:.3f}±{s['late_fusion']['std']:.3f} "
            f"| **{s['clause_fusion']['mean']:.3f}±{s['clause_fusion']['std']:.3f}** "
            f"| {c['mean_diff']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] "
            f"| {c['wilcoxon_p_greater']} "
            f"| {s['cross_view_fraction']['mean']:.2f} |")
    out = os.path.join(RESULTS, "RESULTS.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)
    print("\n".join(lines))

    write_paper_assets(tasks, summaries)


def _fmt(s, key):
    return f"${s[key]['mean']:.3f}\\pm{s[key]['std']:.3f}$"


def write_paper_assets(tasks, summaries):
    """Emit paper/results_table.tex: the main results table and figure floats,
    all from the saved summaries so the paper always shows measured numbers."""
    order = [t for t in ["cross_view", "complementary", "bcw", "digits", "cross_view_tabular"]
             if t in tasks]
    rows = []
    for t in order:
        s = summaries[t]
        c = s["compare_clause_vs_late"]
        rows.append(
            f"{PRETTY.get(t, t)} & {_fmt(s,'best_single_view')} & {_fmt(s,'late_fusion')} "
            f"& $\\mathbf{{{s['clause_fusion']['mean']:.3f}\\pm{s['clause_fusion']['std']:.3f}}}$ "
            f"& ${c['mean_diff']:+.3f}$ & ${c['wilcoxon_p_greater']:.3f}$ "
            f"& ${s['cross_view_fraction']['mean']:.2f}$ \\\\")
    table = r"""\begin{table*}[t]
\centering
\caption{Multi-HGTM over five seeds. Clause fusion is the proposed head; late
fusion is the tower-identical additive ensemble baseline; best single view is
the strongest individual tower. $\Delta$ is the mean clause$-$late difference and
$p$ the one-sided paired Wilcoxon ($H_1$: clause $>$ late). The last column is
the fraction of fusion clauses that reference more than one view.}
\label{tab:main}
\small
\begin{tabular}{lcccccc}
\toprule
Task & Best single view & Late fusion & Clause fusion (ours) & $\Delta$ & Wilcoxon $p$ & x-view frac. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/main_results.png}
\caption{Single view vs late fusion vs clause fusion (5 seeds, error bars are
std). Clause fusion is the only method that solves the cross-view interaction.}
\label{fig:main}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/missing_view.png}
\caption{Missing-view inference. With a single view at test time the clause head
degrades to about the single-view level instead of failing; the dashed line is
the all-views clause accuracy.}
\label{fig:missing}
\end{figure}
"""
    out = os.path.join(HERE, "..", "paper", "results_table.tex")
    with open(out, "w") as f:
        f.write(table)
    print("wrote", out)


if __name__ == "__main__":
    main()
