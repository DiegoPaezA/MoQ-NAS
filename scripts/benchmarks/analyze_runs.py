"""Diagnostics and comparison of the benchmark runs of one protocol.

    python scripts/benchmarks/analyze_runs.py data/benchmarks/runs/<protocol> \
        --reference moqnas_frozen_noxover [--out report_dir]

Writes ``runs.csv`` (one row per run, including HV/HV* and IGD+ at fixed
request counts), ``anytime.csv`` (HV/HV* curve per run), ``summary.csv``
(median, IQR per variant) and ``comparisons.csv`` (each variant vs the reference: median
difference with bootstrap 95 % CI, Vargha-Delaney A12, Mann-Whitney U with
Holm correction). A non-significant difference is reported as such: it is
not evidence of equivalence.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks import indicators as I  # noqa: E402
from benchmarks.diagnostics import (CHECKPOINTS, a12, bootstrap_ci_median_diff, diagnose_run, holm,  # noqa: E402
                                   reference_front)
from benchmarks.table import BenchmarkTable  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFERENCE_DIR = os.path.join(PROJECT_ROOT, "data", "benchmarks", "references")
MAIN = ["trace_hv_auc", "trace_hv_ratio", "trace_igd_plus", "trace_exact_front_found", "unique_architectures",
        "repetition_rate", "archive_size", "archive_recall_of_trace_front", "archive_dominated_members",
        "pmf_entropy_final", "pmf_jsd_between_individuals", "pmf_extreme_direction_gap"] + \
       [f"{m}_at_{c}" for m in ("hv", "igdp") for c in CHECKPOINTS]
COMPARED = ("trace_hv_auc", "trace_hv_ratio", "trace_igd_plus", "hv_at_500", "igdp_at_500")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol_dir")
    ap.add_argument("--reference", required=True, help="variant every other variant is compared with")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.protocol_dir, "_analysis")
    os.makedirs(out, exist_ok=True)

    metas = sorted(glob.glob(os.path.join(args.protocol_dir, "*", "seed_*", "run_meta.json")))
    if not metas:
        sys.exit("no runs found")
    first = json.load(open(metas[0]))
    table_path = first["table"]["path"]
    table = BenchmarkTable.load(table_path if os.path.isabs(table_path) else os.path.join(PROJECT_ROOT, table_path))
    senses = [o["sense"] for o in first["objectives"]]
    ref_path = os.path.join(REFERENCE_DIR, first["protocol"]["name"] + ".json")
    if os.path.exists(ref_path):
        ref = I.load_reference(ref_path, table)
        if ref["objective_columns"] != [o["column"] for o in first["objectives"]]:
            sys.exit(f"{ref_path} does not match the protocol objectives")
        print("reference:", os.path.relpath(ref_path, PROJECT_ROOT))
    else:
        ref = reference_front(table, [o["column"] for o in first["objectives"]], senses)
        print("reference: built from the table (no stored reference for this protocol)")

    rows, curves = [], []
    for m in metas:
        meta = json.load(open(m))
        if meta.get("status") != "ok":
            print("skipping unfinished run", m)
            continue
        if meta["table"]["sha256"] != table.sha256:
            sys.exit(f"{m}: different table hash; runs of different tables cannot be compared")
        d = diagnose_run(os.path.dirname(m), table, ref)
        curves += [(d["variant"], d["seed"], t, h) for t, h in zip(d["anytime_requests"], d["anytime_hv_ratio"])]
        for k in ("pmf_entropy_by_generation", "anytime_requests", "anytime_hv_ratio"):
            d.pop(k, None)
        rows.append(d)

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(out, "anytime.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "requests", "hv_ratio"])
        w.writerows(curves)

    variants = sorted({r["variant"] for r in rows})
    by = {v: [r for r in rows if r["variant"] == v] for v in variants}
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "metric", "n", "median", "q25", "q75"])
        for v in variants:
            for k in MAIN:
                x = [r[k] for r in by[v] if k in r and np.isfinite(r[k])]
                if x:
                    w.writerow([v, k, len(x), np.median(x), np.quantile(x, .25), np.quantile(x, .75)])

    from scipy.stats import mannwhitneyu
    comp = []
    if args.reference not in by:
        sys.exit(f"reference variant {args.reference!r} not found among {variants}")
    for k in COMPARED:
        y = [r[k] for r in by[args.reference] if k in r]
        block = []
        for v in variants:
            if v == args.reference:
                continue
            x = [r[k] for r in by[v] if k in r]
            if not x or not y:
                continue
            p = mannwhitneyu(x, y, alternative="two-sided").pvalue if len(x) > 1 and len(y) > 1 else float("nan")
            lo, hi = bootstrap_ci_median_diff(x, y)
            block.append([k, v, len(x), len(y), float(np.median(x) - np.median(y)), lo, hi, a12(x, y), p])
        adj = holm([b[-1] for b in block]) if block else []
        comp += [b + [a] for b, a in zip(block, adj)]
    with open(os.path.join(out, "comparisons.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "variant", "n", "n_reference", "median_diff", "ci95_low", "ci95_high",
                    "A12", "p_mannwhitney", "p_holm"])
        w.writerows(comp)
    print(f"{len(rows)} runs, {len(variants)} variants -> {out}")
    print("Note: a non-significant difference is not evidence of equivalence.")


if __name__ == "__main__":
    main()
