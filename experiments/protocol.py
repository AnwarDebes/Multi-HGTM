# Shared experimental protocol for Multi-HGTM.
#
# Methodology (inherited from the HGTM project so the numbers are comparable):
#   * Five seeds: 42, 123, 456, 789, 1337.
#   * Paired Wilcoxon signed-rank test, alternative="greater".
#   * Bootstrap 95% CI of the paired difference, 1000 resamples, fixed seed.
#   * Report mean +/- std and the per-seed values; never headline one seed.
#   * Every per-seed record is written to JSONL.
from __future__ import annotations

import json
import os

import numpy as np

SEEDS = [42, 123, 456, 789, 1337]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def summarize(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=0)),
               median=float(np.median(v)), values=[float(x) for x in v])


def wilcoxon_greater(a, b):
    """Paired Wilcoxon signed-rank, H1: a > b. Returns (statistic, p) or
    (nan, nan) when scipy declines (e.g. all differences zero)."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.allclose(a, b):
        return float("nan"), float("nan")
    try:
        s, p = wilcoxon(a, b, alternative="greater", zero_method="wilcox")
        return float(s), float(p)
    except ValueError:
        return float("nan"), float("nan")


def bootstrap_ci(diff, n_boot=1000, alpha=0.05, seed=7):
    """Bootstrap CI of the mean paired difference."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, float)
    n = len(diff)
    means = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(n_boot)])
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return float(diff.mean()), lo, hi


def compare(name_a, a, name_b, b):
    """Full paired comparison summary of method a vs method b across seeds."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    stat, p = wilcoxon_greater(a, b)
    mean_d, lo, hi = bootstrap_ci(a - b)
    return dict(
        a=name_a, b=name_b,
        mean_a=float(a.mean()), mean_b=float(b.mean()),
        mean_diff=mean_d, ci95=[lo, hi],
        wilcoxon_stat=stat, wilcoxon_p_greater=p,
    )


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def acc(pred, y):
    return float((np.asarray(pred) == np.asarray(y)).mean())
