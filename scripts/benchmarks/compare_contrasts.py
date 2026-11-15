"""Planned pairwise contrasts over a ``runs.csv`` written by ``analyze_runs.py``.

    python scripts/benchmarks/compare_contrasts.py <runs.csv> --pairs A:B,C:D,... \
        --metrics m1,m2,... --out contrasts.csv [--family name]

For each metric and each pair ``A:B``: median difference ``A - B`` with
bootstrap 95 % CI, Vargha-Delaney A12 (P(A > B)), two-sided Mann-Whitney U
and Holm correction over the pairs of that family for that metric. A
non-significant difference is not evidence of equivalence.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.diagnostics import a12, bootstrap_ci_median_diff, holm  # noqa: E402


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def values(rows, variant, metric):
    out = []
    for r in rows:
        if r["variant"] == variant and r.get(metric) not in (None, ""):
            v = float(r[metric])
            if np.isfinite(v):
                out.append(v)
    return out


def contrasts(rows, pairs, metrics, family=""):
    from scipy.stats import mannwhitneyu
    out = []
    for m in metrics:
        block = []
        for a, b in pairs:
            x, y = values(rows, a, m), values(rows, b, m)
            if len(x) < 2 or len(y) < 2:
                continue
            p = mannwhitneyu(x, y, alternative="two-sided").pvalue
            lo, hi = bootstrap_ci_median_diff(x, y)
            block.append([family, m, a, b, len(x), len(y), float(np.median(x) - np.median(y)), lo, hi, a12(x, y), p])
        for row, adj in zip(block, holm([r[-1] for r in block]) if block else []):
            out.append(row + [adj])
    return out


HEADER = ["family", "metric", "a", "b", "n_a", "n_b", "median_diff", "ci95_low", "ci95_high", "A12", "p", "p_holm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_csv")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--family", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    res = contrasts(load(args.runs_csv), pairs, args.metrics.split(","), args.family)
    new = args.append and os.path.exists(args.out)
    with open(args.out, "a" if new else "w", newline="") as f:
        w = csv.writer(f)
        if not new:
            w.writerow(HEADER)
        w.writerows(res)
    print(f"{len(res)} contrasts -> {args.out}")


if __name__ == "__main__":
    main()
