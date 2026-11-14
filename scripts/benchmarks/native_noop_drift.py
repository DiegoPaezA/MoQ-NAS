"""Drift of the PMF towards ``no_op`` in existing native MoQ-NAS runs (roadmap v1.1, stage 2).

    python scripts/benchmarks/native_noop_drift.py <native data root> [--out <dir>]

Read-only: for every run directory with ``data_QNAS.pkl`` and
``log_params_evolution.txt`` it reads the operator list and the configuration
from the log, and the PMF and sampled networks per generation from the pickle.
Per run it reports the mean probability of ``no_op`` (over quantum individuals
and genes) at the first and last generation, the share of genes whose most
probable operator is ``no_op``, the share of ``no_op`` genes in the sampled
networks, and the mean number of active nodes. Writes ``runs.csv`` and a
summary per experiment (``summary.md``). Nothing is trained or re-evaluated.
"""
import argparse
import ast
import csv
import glob
import os
import pickle
import re
from collections import defaultdict

import numpy as np

KEYS = ("elite_mode", "en_pop_crossover", "num_quantum_ind", "enforce_noop_in_update",
        "noop_max_prob", "mo_crossover_strategy", "max_generations")


def read_config(path):
    text = open(path, errors="replace").read()
    cfg = {}
    m = re.search(r"^\s*fn_list:\s*(\[.*?\])\s*$", text, re.M)
    cfg["fn_list"] = ast.literal_eval(m.group(1)) if m else None
    m = re.search(r"^\s*initial_probs:\s*(\[.*?\])\s*$", text, re.M)
    cfg["initial_probs"] = ast.literal_eval(m.group(1)) if m else None
    for k in KEYS:
        m = re.search(rf"^\s*{k}:\s*(.+?)\s*$", text, re.M)
        cfg[k] = m.group(1) if m else ""
    return cfg


def run_stats(run_dir):
    cfg = read_config(os.path.join(run_dir, "log_params_evolution.txt"))
    fns = cfg["fn_list"]
    if not fns or "no_op" not in fns:
        return None
    noop = fns.index("no_op")
    with open(os.path.join(run_dir, "data_QNAS.pkl"), "rb") as f:
        data = pickle.load(f)
    gens = sorted(data)
    P0, P1 = np.asarray(data[gens[0]]["net_probs"]), np.asarray(data[gens[-1]]["net_probs"])

    def sampled(g):
        pop = np.asarray(data[g].get("net_pop", []))
        return float(np.mean(pop == noop)) if pop.size else float("nan")

    def active(g):
        n = data[g].get("num_net_nodes")
        return float(np.mean(n)) if n is not None and np.size(n) else float("nan")

    init = cfg["initial_probs"][noop] if cfg["initial_probs"] else float("nan")
    return {
        "run": run_dir, "experiment": os.path.dirname(os.path.dirname(run_dir)),
        "generations": len(gens), "genes": P0.shape[1], "quantum_individuals": P0.shape[0],
        "initial_noop_prob": init,
        "noop_prob_first": float(P0[..., noop].mean()), "noop_prob_last": float(P1[..., noop].mean()),
        "noop_argmax_share_first": float(np.mean(P0.argmax(-1) == noop)),
        "noop_argmax_share_last": float(np.mean(P1.argmax(-1) == noop)),
        "noop_sampled_share_first": sampled(gens[0]), "noop_sampled_share_last": sampled(gens[-1]),
        "active_nodes_first": active(gens[0]), "active_nodes_last": active(gens[-1]),
        **{k: cfg[k] for k in KEYS},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=os.path.join("data", "benchmarks", "reports", "native_noop_drift"))
    args = ap.parse_args()
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "**", "data_QNAS.pkl"),
                                                         recursive=True)
                   if os.path.exists(os.path.join(os.path.dirname(p), "log_params_evolution.txt"))})
    rows, skipped = [], []
    for d in dirs:
        try:
            r = run_stats(d)
        except Exception as e:          # unreadable or older format: listed, not hidden
            skipped.append(f"{d}: {type(e).__name__}: {e}")
            continue
        if r is None:
            skipped.append(f"{d}: no no_op operator")
            continue
        r["run"] = os.path.relpath(d, args.root)
        r["experiment"] = os.path.relpath(r["experiment"], args.root)
        rows.append(r)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["experiment"]].append(r)
    cols = ["initial_noop_prob", "noop_prob_first", "noop_prob_last", "noop_argmax_share_last",
            "noop_sampled_share_first", "noop_sampled_share_last", "active_nodes_first", "active_nodes_last"]
    lines = ["# Deriva hacia no_op en ejecuciones nativas de MoQ-NAS", "",
             f"{len(rows)} ejecuciones leídas, {len(skipped)} omitidas. Medianas por experimento.", "",
             "| experimento | n | elite | cruce | gens | " + " | ".join(cols) + " |",
             "|" + "---|" * (5 + len(cols))]
    for e in sorted(by):
        rs = by[e]
        med = [f"{np.nanmedian([r[c] for r in rs]):.3f}" for c in cols]
        lines.append(f"| {e} | {len(rs)} | {rs[0]['elite_mode']} | {rs[0]['en_pop_crossover']} | "
                     f"{rs[0]['generations']} | " + " | ".join(med) + " |")
    if skipped:
        lines += ["", "## Omitidas", ""] + [f"- {s}" for s in skipped]
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(rows)} runs, {len(skipped)} skipped -> {args.out}")


if __name__ == "__main__":
    main()
