"""Stage A: learning diagnostic of E0 / E3 / E6 on the frozen competitive runs (read-only, offline).

Reuses the per-run metrics of scripts/benchmarks/stageA_learning_diagnostic.py (elite persistence, regeneration
lift, learning gap, concentration, useful mass, misplaced share, PMF diversity, functional diversity) on the
Stage A runs (P-EF200 / P-EF12, seeds 1-20), and adds:
- per-generation curves: mean normalised entropy, mean pairwise JSD between the quantum individuals,
  exact-front mass (probability that one draw of a PMF is an exact-front genotype, / uniform);
- persistence of successful operations: share of the genes whose dominant operator at the last generation
  equals the operator of the best own-direction architecture found up to mid-run;
- learning vs front quality: Spearman correlation between the learning metrics and IGD+ at U = 1000
  (per instance, E3 and E6 runs);
- paired contrasts (same seed): E3 vs E0 (learning) and E6 vs E3 (crossover), Wilcoxon + Holm.
The exact front is used only here, offline.

    python scripts/benchmarks/stageA_learning_competitive.py run
    python scripts/benchmarks/stageA_learning_competitive.py summary
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.diagnostics import holm, mean_pairwise_jsd  # noqa: E402
from pmf_historical_audit import protocol_context, top_rows  # noqa: E402
from stageA_learning_diagnostic import METRICS, _entropy_norm, analyze  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageA", "learning")
INSTANCES = {"P-EF200": ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err_flops"),
             "P-EF12": ("tss_c10_err12_flops__dist1000_cap2000", "tss_c10_err12_flops")}
ARMS = {"E0": "moqnas_frozen_noxover", "E3": "moqnas_topk_directed_noxover", "E6": "moqnas_topk_directed_xover"}
SEEDS = range(1, 21)
EXTRA = ("front_mass_last", "front_mass_max", "op_persistence", "entropy_last", "jsd_last")
DROPPED = {}
_load_run = A.load_run


def _load_complete_run(run_dir):
    """B_dist runs stop inside a generation (BudgetExhausted): the guiding pool saved for the last generation can
    hold architectures that were never evaluated. Only generations whose pool is fully evaluated are kept."""
    run = _load_run(run_dir)
    keep = [g for g in run.gens if all(tuple(int(x) for x in a) in run.fit for a in run.pool[g])]
    DROPPED[run_dir] = len(run.gens) - len(keep)
    run.gens = keep
    return run


A.load_run = _load_complete_run           # analyze() of stageA_learning_diagnostic uses A.load_run


def curves_and_extra(d, ctx):
    run = A.load_run(d)
    eff = run.eff
    F, L, Nq = ctx["F"], ctx["L"], eff["num_quantum_ind"]
    uni = 1.0 / F ** L
    fG = np.unique(ctx["front_G"], axis=0)
    ent, jsd, fmass = [], [], []
    for g in run.gens:
        P = run.P[g]
        ent.append(_entropy_norm(P))
        jsd.append(mean_pairwise_jsd(P))
        fmass.append(float(np.mean([A.set_mass(P[i], fG) for i in range(Nq)]) / (len(fG) * uni)))
    # persistence of successful operations: best own-direction architecture found by mid-run
    mid = run.gens[len(run.gens) // 2]
    tr = run.trace
    rows_mid = np.unique(tr["row"][tr["generation"] <= mid])
    dirs = [eff["reference_directions"][eff["individual_to_direction"][k]] for k in range(Nq)]
    last = run.P[run.gens[-1]]
    pers = []
    for k in range(Nq):
        gk = ctx["g"][rows_mid] @ np.asarray(dirs[k], float)
        best = ctx["G"][rows_mid[int(np.argmax(gk))]]
        pers.append(float(np.mean(last[k].argmax(1) == best)))
    return ({"gens": list(map(int, run.gens)), "entropy": ent, "jsd": jsd, "front_mass": fmass},
            {"front_mass_last": fmass[-1], "front_mass_max": float(np.max(fmass)), "op_persistence": float(np.mean(pers)),
             "entropy_last": ent[-1], "jsd_last": jsd[-1]})


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    rows, curves = [], {}
    for inst, (proto, ref) in INSTANCES.items():
        ctx = protocol_context(ref)
        for code, var in ARMS.items():
            for s in SEEDS:
                d = os.path.join(RUNS, proto, var, f"seed_{s:03d}")
                r = analyze(d, ctx)
                c, extra = curves_and_extra(d, ctx)
                r.update(extra, instance=inst, code=code, seed=s, generations_dropped=DROPPED.get(d, 0))
                rows.append(r)
                curves[f"{inst}|{code}|{s}"] = c
            print(inst, code, flush=True)
    with open(os.path.join(OUT, "runs.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(OUT, "curves.json"), "w") as f:
        json.dump(curves, f)
    cmd_summary(a)


def _write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_summary(a):
    from scipy.stats import spearmanr, wilcoxon
    with open(os.path.join(OUT, "runs.json")) as f:
        rows = json.load(f)
    per_seed = {}
    with open(os.path.join(ROOT, "data", "benchmarks", "analysis", "stageA", "per_seed.csv")) as f:
        for r in csv.DictReader(f):
            per_seed[(r["instance"], r["arm"], int(r["seed"]))] = float(r["igd_plus_U1000"])
    keys = list(METRICS) + list(EXTRA)
    med = []
    for inst in INSTANCES:
        for code in ARMS:
            sel = [r for r in rows if r["instance"] == inst and r["code"] == code]
            m = {"instance": inst, "code": code, "n": len(sel)}
            for k in keys:
                v = [r[k] for r in sel if r[k] is not None and np.isfinite(r[k])]
                m[k] = float(np.median(v)) if v else float("nan")
            med.append(m)
    tests = []
    for inst in INSTANCES:
        for a_, b_ in (("E3", "E0"), ("E6", "E3")):
            block = []
            for k in keys:
                xa = {r["seed"]: r[k] for r in rows if r["instance"] == inst and r["code"] == a_}
                xb = {r["seed"]: r[k] for r in rows if r["instance"] == inst and r["code"] == b_}
                s = sorted(set(xa) & set(xb))
                dd = np.array([xa[i] - xb[i] for i in s], float)
                dd = dd[np.isfinite(dd)]
                p = float(wilcoxon(dd).pvalue) if len(dd) >= 5 and np.any(dd != 0) else 1.0
                rec = {"instance": inst, "contrast": f"{a_}-{b_}", "metric": k, "n": len(dd),
                       "median_diff": float(np.median(dd)) if len(dd) else float("nan"), "p": p}
                block.append(rec)
            for r, q in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(q)
            tests += block
    corr = []
    for inst in INSTANCES:
        for codes in (("E3", "E6"), ("E3",), ("E6",)):
            sel = [r for r in rows if r["instance"] == inst and r["code"] in codes]
            y = [per_seed[(inst, r["code"], r["seed"])] for r in sel]
            for k in ("concentration", "own_dir_lift", "recall_now", "front_mass_last", "op_persistence",
                      "elite_life", "jsd_pmf", "distinct_func", "misplaced_share"):
                x = [r[k] for r in sel]
                ok = np.isfinite(x) & np.isfinite(y)
                rho, p = spearmanr(np.asarray(x)[ok], np.asarray(y)[ok])
                corr.append({"instance": inst, "arms": "+".join(codes), "metric": k, "n": int(ok.sum()),
                             "spearman_vs_igd_plus_U1000": float(rho), "p": float(p)})
    _write_csv(os.path.join(OUT, "medians.csv"), med)
    _write_csv(os.path.join(OUT, "contrasts.csv"), tests)
    _write_csv(os.path.join(OUT, "correlations.csv"), corr)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"medians": med, "contrasts": tests, "correlations": corr}, f, indent=1)
    for m in med:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
