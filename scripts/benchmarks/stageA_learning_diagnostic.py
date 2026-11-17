"""Stage A: diagnostic of what the PMFs retain (read-only, offline).

Question: when the PMFs concentrate, do they retain the architectural patterns
that produced good architectures, and can they regenerate them later?

Reads the Stage 2 runs (TSS C-10, T-2b / T-3 / T-4; E0, E3, E3n, E4, E6;
seeds 1-10). Nothing is re-run, the optimizer is not imported for search,
and the exact front / ideal / nadir are used only here, offline.

Metrics per run (all medians over generations unless stated):
- elite_jaccard: mean Jaccard similarity of each individual's K direction elites
  between consecutive generations (persistence of the guiding set);
- elite_life: mean number of consecutive generations a genotype stays in the
  elite set of an individual;
- recall_now: probability that one draw of P_i(g) regenerates one of the
  current elites E_i(g), divided by the uniform probability (lift);
- recall_ml: the same lift under the maximum-likelihood product of marginals
  of E_i(g) itself (ceiling of a fully learned per-gene model);
  recall_gap = recall_ml / recall_now (learning gap, not representation);
- recall_past10: same lift for the elites E_i(g-10) that are no longer elites
  at g (patterns that had been good and were displaced);
- p_regen_best: probability per draw of regenerating the best own-direction
  archive member at the last generation (absolute);
- concentration: 1 - mean normalised entropy at the last generation;
- own_dir_lift: mass of the individual's own-direction top 0.5 % set at the
  last generation, divided by uniform (useful learning);
- misplaced_share: among rows with max p > 0.5 at the last generation, the
  share whose dominant operator differs from the most frequent operator of
  that gene in the individual's own-direction top 0.5 % set;
- jsd_pmf: mean pairwise JSD between the PMFs of the individuals (last gen);
- distinct_geno / distinct_func: distinct genotypes / distinct functional
  graphs (dead edges removed) among the children of a generation, divided by
  the number of children.

Usage:
    python scripts/benchmarks/stageA_learning_diagnostic.py run [--out DIR]
    python scripts/benchmarks/stageA_learning_diagnostic.py summary [--out DIR]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, HERE)

from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.diagnostics import holm, mean_pairwise_jsd  # noqa: E402
from pmf_historical_audit import code_of, md_table, protocol_context, top_rows, write_csv  # noqa: E402

DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "benchmarks", "analysis", "stageA_learning")
RUNS = os.path.join(PROJECT_ROOT, "data", "benchmarks", "runs", "stage2")
PROTOCOLS = ("tss_c10_acc_edgegpu", "tss_c10_acc_flops_edgegpu", "tss_c10_acc_flops_edgegpu_pixel3")
VARIANTS = ("moqnas_frozen_noxover", "moqnas_topk_directed_noxover", "moqnas_topk_directed_noxover__neutral",
            "moqnas_frozen_xover", "moqnas_topk_directed_xover")
METRICS = ("elite_jaccard", "elite_life", "recall_now", "recall_ml", "recall_gap", "recall_past10", "p_regen_best", "concentration",
           "own_dir_lift", "misplaced_share", "jsd_pmf", "distinct_geno", "distinct_func")


def _entropy_norm(P):
    F = P.shape[-1]
    Pc = np.clip(P, 1e-12, 1)
    return float(np.mean(-(Pc * np.log(Pc)).sum(-1) / np.log(F)))


def analyze(run_dir, ctx):
    run = A.load_run(run_dir)
    eff = run.eff
    Nq, F, L = eff["num_quantum_ind"], ctx["F"], ctx["L"]
    helper = A.helper_for(run)
    gens = run.gens
    uni = 1.0 / F ** L
    E = {g: [set(map(tuple, e.tolist())) for e in A.direction_elites(run, helper, g)] for g in gens}

    jac, now, past, ml = [], [], [], []
    life = []
    for i in range(Nq):
        streak = {}
        for g in gens:
            cur = E[g][i]
            for e in list(streak):
                if e not in cur:
                    life.append(streak.pop(e))
            for e in cur:
                streak[e] = streak.get(e, 0) + 1
        life.extend(streak.values())
    for a, b in zip(gens[:-1], gens[1:]):
        for i in range(Nq):
            u = E[a][i] | E[b][i]
            jac.append(len(E[a][i] & E[b][i]) / len(u) if u else 1.0)
    for g in gens:
        P = run.P[g]
        for i in range(Nq):
            Ei = np.array(sorted(E[g][i]))
            now.append(A.set_mass(P[i], Ei) / (len(Ei) * uni))
            ml.append(A.set_mass(A.marginals(Ei, F), Ei) / (len(Ei) * uni))
            if g - 10 in E:
                lost = E[g - 10][i] - E[g][i]
                if lost:
                    past.append(A.set_mass(P[i], np.array(sorted(lost))) / (len(lost) * uni))

    last = run.P[gens[-1]]
    dirs = [eff["reference_directions"][eff["individual_to_direction"][k]] for k in range(Nq)]
    own, mis, regen = [], [], []
    pool = run.pool[gens[-1]]
    pool_g = None
    if len(pool):
        objs = np.stack([run.fit[tuple(int(x) for x in a)] for a in pool])
        pool_g = helper._normalize_objectives_01(objs)
    for k in range(Nq):
        top = ctx["G"][top_rows(ctx, dirs[k])]
        own.append(A.set_mass(last[k], top) / (len(np.unique(top, axis=0)) * uni))
        best_op = np.array([np.bincount(top[:, j], minlength=F).argmax() for j in range(L)])
        strong = np.where(last[k].max(1) > 0.5)[0]
        if strong.size:
            mis.append(float(np.mean(last[k][strong].argmax(1) != best_op[strong])))
        if pool_g is not None:
            b = pool[int(np.argmax(pool_g @ np.asarray(dirs[k], dtype=float)))]
            regen.append(float(A.genotype_prob(last[k], b[None, :])[0]))

    tr = run.trace
    dg, df = [], []
    for g in np.unique(tr["generation"]):
        rows = tr["row"][tr["generation"] == g]
        G = ctx["G"][rows]
        dg.append(len({tuple(x) for x in G}) / len(G))
        df.append(len({A.tss_canonical(x) for x in G}) / len(G))

    variant = run.meta["variant"]["name"] + ("__neutral" if run.meta.get("neutral_objectives") else "")
    return {"protocol": ctx["proto"], "variant": variant, "code": code_of(variant), "seed": run.meta["seed"],
            "elite_jaccard": float(np.mean(jac)), "elite_life": float(np.mean(life)),
            "recall_now": float(np.median(now)), "recall_ml": float(np.median(ml)),
            "recall_gap": float(np.median(np.asarray(ml) / np.asarray(now))), "recall_past10": float(np.median(past)) if past else float("nan"),
            "p_regen_best": float(np.median(regen)) if regen else float("nan"),
            "concentration": 1 - _entropy_norm(last), "own_dir_lift": float(np.mean(own)),
            "misplaced_share": float(np.mean(mis)) if mis else float("nan"),
            "jsd_pmf": mean_pairwise_jsd(last), "distinct_geno": float(np.median(dg)),
            "distinct_func": float(np.median(df))}


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for proto in PROTOCOLS:
        ctx = protocol_context(proto)
        for v in VARIANTS:
            for d in sorted(glob.glob(os.path.join(RUNS, proto, v, "seed_*"))):
                if int(d[-3:]) > 10:
                    continue
                rows.append(analyze(d, ctx))
                print(proto, v, d[-8:], flush=True)
    write_csv(os.path.join(args.out, "runs.csv"), rows)
    with open(os.path.join(args.out, "runs.json"), "w") as f:
        json.dump(rows, f, indent=1)
    cmd_summary(args)


def cmd_summary(args):
    from scipy.stats import spearmanr, wilcoxon
    with open(os.path.join(args.out, "runs.json")) as f:
        rows = json.load(f)
    med_rows = []
    for proto in PROTOCOLS:
        for code in ("E0", "E3", "E3n", "E4", "E6"):
            sel = [r for r in rows if r["protocol"] == proto and r["code"] == code]
            if not sel:
                continue
            m = {"protocol": proto, "code": code, "n": len(sel)}
            for k in METRICS:
                v = [r[k] for r in sel if r[k] is not None and np.isfinite(r[k])]
                m[k] = float(np.median(v)) if v else float("nan")
            med_rows.append(m)
    # paired contrasts (same seed): E3 vs E3n and E3 vs E0 on persistence / recall
    tests = []
    for proto in PROTOCOLS:
        for a, b in (("E3", "E3n"), ("E3", "E0"), ("E6", "E4")):
            for k in ("recall_now", "recall_past10", "recall_gap", "own_dir_lift", "concentration", "elite_jaccard"):
                xa = {r["seed"]: r[k] for r in rows if r["protocol"] == proto and r["code"] == a}
                xb = {r["seed"]: r[k] for r in rows if r["protocol"] == proto and r["code"] == b}
                s = sorted(set(xa) & set(xb))
                d = np.array([xa[i] - xb[i] for i in s])
                p = float(wilcoxon(d).pvalue) if len(s) >= 5 and np.any(d != 0) else float("nan")
                tests.append({"protocol": proto, "contrast": f"{a}-{b}", "metric": k, "n": len(s),
                              "median_diff": float(np.median(d)) if len(d) else float("nan"), "p": p})
    fam = {}
    for t in tests:
        fam.setdefault((t["contrast"], t["metric"]), []).append(t)
    for ts in fam.values():  # Holm within each (contrast, metric) family over the 3 protocols
        adj = holm([t["p"] if np.isfinite(t["p"]) else 1.0 for t in ts])
        for t, h in zip(ts, adj):
            t["p_holm"] = float(h)
    # concentration vs usefulness across learning runs and their neutral twins
    learn = [r for r in rows if r["code"] in ("E3", "E3n", "E6")]
    rho, p = spearmanr([r["concentration"] for r in learn], [np.log(r["own_dir_lift"]) for r in learn])
    corr = {"spearman_concentration_vs_log_own_dir_lift": float(rho), "p": float(p), "n": len(learn)}
    rho2, p2 = spearmanr([r["jsd_pmf"] for r in rows], [r["distinct_func"] for r in rows])
    corr.update({"spearman_jsd_vs_distinct_func": float(rho2), "p_jsd": float(p2), "n_all": len(rows)})
    write_csv(os.path.join(args.out, "medians.csv"), med_rows)
    write_csv(os.path.join(args.out, "contrasts.csv"), tests)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"medians": med_rows, "contrasts": tests, "correlations": corr}, f, indent=1)
    lines = ["# Stage A — learning persistence diagnostic (medians of 10 seeds)", ""]
    lines += md_table(med_rows, ["protocol", "code"] + list(METRICS))
    lines += ["", "## Paired contrasts (Wilcoxon signed-rank, same seed; Holm within each contrast x metric over the 3 protocols)", ""]
    lines += md_table(tests, ["protocol", "contrast", "metric", "n", "median_diff", "p", "p_holm"], d=4)
    lines += ["", "## Correlations", "", "```", json.dumps(corr, indent=1), "```"]
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
