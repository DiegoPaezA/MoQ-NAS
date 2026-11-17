"""Pre-Stage-A checks of MOEA/D (algorithms/ga/moead.py); no competitor comparison.

1. operators: empirical per-gene behaviour of the crossover and of the mutation
   actually used on the categorical TSS genes (moead.py: uniform crossover +
   mutation_strategy 'standard'; moead_zl2007.py: uniform crossover + reset to
   a different symbol);
2. budget: request formula and B_sol / B_dist accounting on P-EF200 and P-EF12
   for the two authorised configurations; the B_dist trace must be the exact
   prefix of the B_sol trace of the same seed (same horizon);
3. cross-check: moead.py vs moead_zl2007.py with distributionally identical
   operators (zl2007 mutation 2/15 = standard 1/6 x 4/5) and, for contrast,
   with the nominal rate 1/6.

Seeds 501-530: neither development (1-20) nor confirmation (1001-1030) seeds.

    python scripts/benchmarks/moead_stageA_checks.py run
    python scripts/benchmarks/moead_stageA_checks.py summary
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "moead_stageA_checks")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "moead_stageA_checks")
PROTOS = {"P-EF200": ("tss_c10_err_flops", "tss_c10_err_flops__dist1000_cap2000"),
          "P-EF12": ("tss_c10_err12_flops", "tss_c10_err12_flops__dist1000_cap2000")}
AUTHORISED = ("moead_n20_t4_norm_dedup", "moead_n100_t20_norm_dedup")
BUDGET_SEED = 501
XCHECK = {"moead.py N20T4 (standard 1/6)": "moead_n20_t4_norm_dedup",
          "zl2007 N20T4 (reset 2/15, equivalent)": "moead_zl2007_n20_t4_norm_dedup_mut2of15",
          "zl2007 N20T4 (reset 1/6, nominal)": "moead_zl2007_n20_t4_norm_dedup"}
XSEEDS = range(501, 531)
US = (100, 250, 500, 1000)


def _proto(name):
    return os.path.join(ROOT, "benchmark_configs", "protocols", name + ".yaml")


def _var(name):
    return os.path.join(ROOT, "benchmark_configs", "variants", name + ".yaml")


def _run(proto, variant, seed):
    from run_benchmark_search import run_one
    d = os.path.join(RUNS, proto, variant, f"seed_{seed:03d}")
    meta_p = os.path.join(d, "run_meta.json")
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            m = json.load(f)
        if m.get("status") == "ok":
            return m, d
    return run_one(_proto(proto), _var(variant), seed, RUNS), d


def _trace(d):
    with np.load(os.path.join(d, "eval_trace.npz")) as z:
        return {k: z[k] for k in z.files}


def operators():
    """Empirical per-gene behaviour of both mutation operators and of the crossover."""
    from algorithms.ga.moead import MOEAD
    from algorithms.ga.moead_zl2007 import CategoricalOps
    rng_n = 200_000
    np.random.seed(0)
    e = MOEAD.__new__(MOEAD)                      # only the GA-family mutation is exercised
    e.mutation_rate, e.fn_list, e.mutation_strategy = 1 / 6, list("abcde"), "standard"
    x = np.zeros(6, dtype=int)
    changed, new_vals = 0, np.zeros(5, int)
    for _ in range(rng_n // 6):
        y = MOEAD.mutate_gen(e, x)
        changed += int((y != x).sum())
        for v in y[y != x]:
            new_vals[v] += 1
    out = {"standard_rate_1/6": {"p_change_per_gene": changed / (6 * (rng_n // 6)),
                                 "expected": 1 / 6 * 4 / 5,
                                 "new_symbol_shares": (new_vals / max(new_vals.sum(), 1)).round(4).tolist()}}
    for rate in (2 / 15, 1 / 6):
        ops = CategoricalOps(6, 5, 0.0, rate)          # crossover off: mutation only
        g = np.random.default_rng(0)
        ch, nv = 0, np.zeros(5, int)
        for _ in range(rng_n // 6):
            y = ops.variation(x, x, g)
            ch += int((y != x).sum())
            for v in y[y != x]:
                nv[v] += 1
        out[f"zl2007_reset_rate_{rate:.4f}"] = {"p_change_per_gene": ch / (6 * (rng_n // 6)), "expected": rate,
                                                "new_symbol_shares": (nv / max(nv.sum(), 1)).round(4).tolist()}
    # crossover: share of genes taken from the first parent (both engines: 0.5, one child)
    ops = CategoricalOps(6, 5, 1.0, 0.0)
    g = np.random.default_rng(1)
    a, b = np.zeros(6, int), np.ones(6, int)
    share = np.mean([np.mean(ops.variation(a, b, g) == 0) for _ in range(20000)])
    out["uniform_crossover_share_from_parent_k"] = float(share)
    return out


def budget_checks():
    rows = []
    for inst, (sol, dist) in PROTOS.items():
        for v in AUTHORISED:
            ms, ds = _run(sol, v, BUDGET_SEED)
            md, dd = _run(dist, v, BUDGET_SEED)
            ts, td = _trace(ds), _trace(dd)
            e = ms["effective_parameters"]
            N, G = e["population_size"], e["num_generations"]
            cs, cd = ms["counters"], md["counters"]
            prefix = bool(np.array_equal(td["row"], ts["row"][:len(td["row"])]))
            rows.append({"instance": inst, "variant": v, "N": N, "G": G, "formula_N_times_G": N * G,
                         "B_sol_requests": cs["evaluation_requests"], "B_sol_engine": cs["engine_total_eval"],
                         "B_sol_status": ms["status"], "B_sol_distinct": cs["unique_architectures"],
                         "B_sol_forced_duplicates": (ms.get("dedup_stats") or {}).get("forced_duplicates"),
                         "B_dist_requests": cd["evaluation_requests"], "B_dist_engine": cd["engine_total_eval"],
                         "B_dist_distinct": cd["unique_architectures"], "B_dist_stopped_by": cd.get("stopped_by"),
                         "B_dist_status": md["status"], "B_dist_trace_is_prefix_of_B_sol": prefix,
                         "requests_per_generation": np.bincount(ts["generation"]).tolist()[:3] + ["..."]})
    return rows


def xcheck():
    table = BenchmarkTable.load(os.path.join(ROOT, "data", "benchmarks", "tables", "nats_tss.npz"))
    ref = I.load_reference(os.path.join(ROOT, "data", "benchmarks", "references", "tss_c10_err_flops.json"), table)
    res = {}
    for label, v in XCHECK.items():
        recs = []
        for s in XSEEDS:
            m, d = _run(PROTOS["P-EF200"][1], v, s)
            t = _trace(d)
            F = np.asarray(t["objectives"], float).copy()
            F[:, 0] = -F[:, 0]
            rec = {"seed": s, "status": m["status"]}
            for u in US:
                r, Fb, ok = first_distinct(t["row"], F, n_distinct=u)
                rec[f"igd_plus_{u}"] = I.igd_plus_to_front(Fb, ref)
                rec[f"hv_{u}"] = I.hv_ratio(Fb, ref)
            recs.append(rec)
        res[label] = recs
    return res


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    data = {"operators": operators(), "budget": budget_checks(), "xcheck": xcheck()}
    with open(os.path.join(OUT, "checks.json"), "w") as f:
        json.dump(data, f, indent=1, default=str)
    cmd_summary(a)


def _a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))


def cmd_summary(a):
    from scipy.stats import mannwhitneyu
    with open(os.path.join(OUT, "checks.json")) as f:
        data = json.load(f)
    L = ["# MOEA/D — pre-Stage-A checks", "", "## 1. Operators (empirical, 200k gene draws)", "", "```",
         json.dumps(data["operators"], indent=1), "```", "", "## 2. Budget accounting (seed 501)", "",
         "| instance | variant | N | G | N*G | B_sol req. / engine / distinct / forced | B_dist req. / engine / distinct / stop | B_dist prefix of B_sol | status |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in data["budget"]:
        L.append(f"| {r['instance']} | {r['variant']} | {r['N']} | {r['G']} | {r['formula_N_times_G']} | "
                 f"{r['B_sol_requests']} / {r['B_sol_engine']} / {r['B_sol_distinct']} / {r['B_sol_forced_duplicates']} | "
                 f"{r['B_dist_requests']} / {r['B_dist_engine']} / {r['B_dist_distinct']} / {r['B_dist_stopped_by']} | "
                 f"{r['B_dist_trace_is_prefix_of_B_sol']} | {r['B_sol_status']}/{r['B_dist_status']} |")
    L += ["", "## 3. Cross-check moead.py vs moead_zl2007.py (P-EF200 B_dist, seeds 501-530)", "",
          "| configuration | " + " | ".join(f"IGD+ U{u}" for u in US) + " |", "|---|" + "---|" * len(US)]
    x = data["xcheck"]
    for label, recs in x.items():
        L.append(f"| {label} | " + " | ".join(f"{np.median([r[f'igd_plus_{u}'] for r in recs]):.4f}" for u in US) + " |")
    base = list(x)[0]
    tests = []
    L += ["", "Mann-Whitney (two-sided) and A12 = P(moead.py IGD+ > other), per cut:", "",
          "| vs | U | p | A12 |", "|---|---|---|---|"]
    for other in list(x)[1:]:
        for u in US:
            xa = [r[f"igd_plus_{u}"] for r in x[base]]
            xb = [r[f"igd_plus_{u}"] for r in x[other]]
            p = float(mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
            tests.append({"vs": other, "U": u, "p": p, "A12": _a12(xa, xb)})
            L.append(f"| {other} | {u} | {p:.3f} | {_a12(xa, xb):.2f} |")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"budget": data["budget"], "operators": data["operators"], "xcheck_tests": tests,
                   "xcheck_medians": {k: {u: float(np.median([r[f'igd_plus_{u}'] for r in v])) for u in US}
                                      for k, v in x.items()}}, f, indent=1, default=str)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
