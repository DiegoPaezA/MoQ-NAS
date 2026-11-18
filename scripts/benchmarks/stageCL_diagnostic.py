"""Stage CL, diagnostic CL-D (docs/stages/stageCL_design.md §4, pre-registered). Offline only; nothing is used by
any search policy.

    python scripts/benchmarks/stageCL_diagnostic.py run        # per-case table (parallel over runs)
    python scripts/benchmarks/stageCL_diagnostic.py analyze    # aggregation, decision rule, landscape

Reads the B1c runs of C5 (sb_reest10_u1nr, seeds 61-100, P-EF200 / P-EF12) and its neutral twin, and the complete
TSS development table (validation error at 200 / 12 epochs, FLOPs; never a test column). Writes
data/benchmarks/analysis/stageCL/diagnostic/.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks import contextual as CX  # noqa: E402
from benchmarks import dependency_models as D  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.pareto_tools import nondominated_mask  # noqa: E402
from benchmarks.spaces import NATS_TSS  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB1c")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", "diagnostic")
INST = {"P-EF200": ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err_flops"),
        "P-EF12": ("tss_c10_err12_flops__dist1000_cap2000", "tss_c10_err12_flops")}
NEUTRAL = ("tss_c10_err_flops", "sb_reest10_u1nr__neutral")
VARIANT = "sb_reest10_u1nr"
SEEDS = range(61, 101)
L, F = 6, 5
SPACE = CX.Space([F] * L)
STRUCT = {"edges": CX.TSS_EDGES}
N_SAMPLES, STEP, AHEAD, H = 300, 5, 10, 20
BETA = 2.0
MODELS = {"PROD": {"model": "product"},
          "CHAIN": {"model": "bayesnet", "graph": "chain", "beta": BETA},
          "CHAINR": {"model": "bayesnet", "graph": "chain_random", "beta": BETA},
          "FOREST": {"model": "bayesnet", "graph": "series_forest", "beta": BETA},
          "CL": {"model": "bayesnet", "graph": "chow_liu", "beta": BETA},
          "CLS": {"model": "bayesnet", "graph": "chow_liu_struct", "beta": BETA},
          "MIX2": {"model": "mixture", "K": 2},
          "HMM2": {"model": "hmm", "chi": 2}}
PERMUTED = ("CL", "FOREST")


def table_ctx(ref):
    with open(os.path.join(ROOT, "benchmark_configs", "protocols", ref + ".yaml")) as f:
        proto = yaml.safe_load(f)
    table = BenchmarkTable.load(os.path.join(ROOT, proto["table"]))
    G = np.array([NATS_TSS.from_arch_str(s) for s in table.arch_strs], dtype=int)
    acc = table.column(proto["objectives"][0]["column"]).astype(float)
    flops = table.column(proto["objectives"][1]["column"]).astype(float)
    objmin = np.stack([100.0 - acc, flops], 1)
    row_of = np.full(F ** L, -1, dtype=int)
    row_of[D.index(G, F)] = np.arange(len(G))
    return {"G": G, "objmin": objmin, "front": nondominated_mask(objmin), "row_of": row_of, "err": 100.0 - acc,
            "flops": flops}


def _h_elites(helper, objs, i, K):
    gg = helper._normalize_objectives_01(objs)
    cons = helper._quantile_thresholds(gg)
    lam = helper._ref_dirs[helper._ind_to_dir[i]]
    return helper.elite_indices(gg, cons, lam, K)


def _weakly_dominated(X, A_):
    le = (A_[None, :, :] <= X[:, None, :]).all(2)
    lt = (A_[None, :, :] < X[:, None, :]).any(2)
    return (le & lt).any(1) | (A_[None, :, :] == X[:, None, :]).all(2).any(1)


def _mi_perm(X, n_perm, rng):
    """Plug-in MI of every pair and its permutation p-value (columns permuted independently)."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    mi = np.array([CX.mutual_information(X[:, a], X[:, b], F, F) for a, b in pairs])
    ge = np.zeros(len(pairs))
    for _ in range(n_perm):
        Xp = CX.permute_columns(X, rng)
        ge += np.array([CX.mutual_information(Xp[:, a], Xp[:, b], F, F) for a, b in pairs]) >= mi - 1e-12
    return pairs, mi, (ge + 1) / (n_perm + 1)


def one_run(job):
    inst, seed, neutral = job
    proto = NEUTRAL[0] if neutral else INST[inst][0]
    var = NEUTRAL[1] if neutral else VARIANT
    run = A.load_run(os.path.join(RUNS, proto, var, f"seed_{seed:03d}"))
    helper = A.helper_for(run)
    ctx = table_ctx(INST[inst][1])
    tr = run.trace
    rows, gen, tobj = tr["row"], tr["generation"], tr["objectives"]
    Nq, K = run.eff["num_quantum_ind"], run.eff["k_elites"]
    gmax = int(gen.max())
    rec, mis, fid = [], [], []

    def evaluated(g):
        sel = gen <= g
        r, first = np.unique(rows[sel], return_index=True)
        return r, tobj[sel][first]

    for g in [g for g in run.gens if g % STEP == 0 and g + AHEAD <= gmax]:
        r_g, o_g = evaluated(g)
        seen = np.zeros(len(ctx["G"]), bool)
        seen[r_g] = True
        arch = ctx["objmin"][r_g][nondominated_mask(ctx["objmin"][r_g])]
        r_f, o_f = evaluated(g + AHEAD)
        E5 = A.direction_elites(run, helper, g)
        for i in range(Nq):
            h20 = ctx["G"][r_g[_h_elites(helper, o_g, i, H)]]
            fut_rows = r_f[_h_elites(helper, o_f, i, H)]
            fut = ctx["G"][fut_rows[~seen[fut_rows]]]
            fid.append(float(np.abs(CX.Product(SPACE, 1.0).fit(E5[i]).p[0] - run.P[g][i][0]).max()))
            nb = []
            lam = helper._ref_dirs[helper._ind_to_dir[i]]
            for j in range(Nq):
                lj = helper._ref_dirs[helper._ind_to_dir[j]]
                if j != i and abs(lj[0] - lam[0]) < 0.26:
                    nb.append(ctx["G"][r_g[_h_elites(helper, o_g, j, H)]])
            for dname, X in (("E5", np.asarray(E5[i], int)), ("H20", h20)):
                specs = dict(MODELS)
                variants = [(m, s, X, None) for m, s in specs.items()]
                prng = np.random.RandomState(seed * 100003 + g * 101 + i)
                Xp = CX.permute_columns(X, prng)
                variants += [(m + "-P", MODELS[m], Xp, None) for m in PERMUTED]
                if dname == "H20" and nb:
                    Xn = np.vstack([X] + nb)
                    wn = np.concatenate([np.ones(len(X))] + [np.full(len(b), 0.5) for b in nb])
                    variants += [("PROD+NB", MODELS["PROD"], Xn, wn), ("CL+NB", MODELS["CL"], Xn, wn)]
                for mname, spec, Xfit, w in variants:
                    rng = np.random.RandomState(seed * 7919 + g * 31 + i * 7 + len(mname))
                    m = CX.make_model(spec, SPACE, Xfit, w, STRUCT, rng)
                    S = m.sample(N_SAMPLES, rng)
                    sr = ctx["row_of"][D.index(S, F)]
                    new = ~seen[sr]
                    row = {"inst": inst, "seed": seed, "neutral": neutral, "g": g, "i": i, "data": dname,
                           "model": mname, "n_new": float(new.mean()),
                           "n_distinct_new": int(len(np.unique(sr[new]))),
                           "logp_future": float(np.mean(m.logp(fut))) if len(fut) else None,
                           "n_future": int(len(fut)), "n_params": int(m.n_params())}
                    if not neutral:
                        if new.any():
                            on = ctx["objmin"][sr[new]]
                            row["u_arch"] = float(np.mean(~_weakly_dominated(on, arch)))
                            row["u_front"] = float(np.mean(ctx["front"][sr[new]]))
                        else:
                            row["u_arch"] = row["u_front"] = 0.0
                    rec.append(row)
    # dependence in the final direction sets
    r_g, o_g = evaluated(gmax)
    prng = np.random.RandomState(seed)
    for i in range(Nq):
        X = ctx["G"][r_g[_h_elites(helper, o_g, i, H)]]
        pairs, mi, p = _mi_perm(X, 200, prng)
        ph = D.holm(list(p))
        for (a, b), v, pv, pvh in zip(pairs, mi, p, ph):
            mis.append({"inst": inst, "seed": seed, "neutral": neutral, "i": i, "a": a, "b": b, "mi": float(v),
                        "p": float(pv), "p_holm": float(pvh)})
    return rec, mis, fid


# ---- CL-D2 (POST HOC, declared in stageCL.md): concentration-matched comparison --------------------------------
FRONTIER = {**{f"PROD-l{l}": {"model": "product", "laplace": l} for l in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02)},
            **{f"FOREST-b{b}": {"model": "bayesnet", "graph": "series_forest", "beta": b} for b in (0.5, 2.0, 8.0)},
            **{f"CL-b{b}": {"model": "bayesnet", "graph": "chow_liu", "beta": b} for b in (0.5, 2.0, 8.0)},
            **{f"CHAINR-b{b}": {"model": "bayesnet", "graph": "chain_random", "beta": b} for b in (2.0,)}}


def one_run_frontier(job):
    inst, seed = job
    run = A.load_run(os.path.join(RUNS, INST[inst][0], VARIANT, f"seed_{seed:03d}"))
    helper = A.helper_for(run)
    ctx = table_ctx(INST[inst][1])
    tr = run.trace
    rows, gen, tobj = tr["row"], tr["generation"], tr["objectives"]
    gmax = int(gen.max())
    rec = []
    for g in [g for g in run.gens if g % STEP == 0 and g + AHEAD <= gmax]:
        sel = gen <= g
        r_g, first = np.unique(rows[sel], return_index=True)
        o_g = tobj[sel][first]
        seen = np.zeros(len(ctx["G"]), bool)
        seen[r_g] = True
        arch = ctx["objmin"][r_g][nondominated_mask(ctx["objmin"][r_g])]
        E5 = A.direction_elites(run, helper, g)
        for i in range(run.eff["num_quantum_ind"]):
            for dname, X in (("E5", np.asarray(E5[i], int)), ("H20", ctx["G"][r_g[_h_elites(helper, o_g, i, H)]])):
                Xp = CX.permute_columns(X, np.random.RandomState(seed * 100003 + g * 101 + i))
                for mname, spec in list(FRONTIER.items()) + [("CL-P-b2.0", FRONTIER["CL-b2.0"]),
                                                            ("FOREST-P-b2.0", FRONTIER["FOREST-b2.0"])]:
                    rng = np.random.RandomState(seed * 7919 + g * 31 + i * 7 + len(mname))
                    m = CX.make_model(spec, SPACE, Xp if "-P-" in mname else X, None, STRUCT, rng)
                    sr = ctx["row_of"][D.index(m.sample(N_SAMPLES, rng), F)]
                    new = ~seen[sr]
                    ua = float(np.mean(~_weakly_dominated(ctx["objmin"][sr[new]], arch))) if new.any() else 0.0
                    rec.append({"inst": inst, "seed": seed, "g": g, "i": i, "data": dname, "model": mname,
                                "n_new": float(new.mean()), "u_arch": ua,
                                "u_arch_per_draw": ua * float(new.mean()),
                                "distinct_new": int(len(np.unique(sr[new])))})
    return rec


def cmd_frontier():
    jobs = [(inst, s) for inst in INST for s in SEEDS]
    rec = []
    with Pool(14) as pool:
        for r in pool.imap_unordered(one_run_frontier, jobs):
            rec += r
    with open(os.path.join(OUT, "frontier_cases.json"), "w") as f:
        json.dump(rec, f)
    res = {"label": "CL-D2 POST HOC: concentration-matched comparison (stageCL.md)"}
    for inst in INST:
        for dname in ("E5", "H20"):
            R = [r for r in rec if r["inst"] == inst and r["data"] == dname]
            seeds = sorted({r["seed"] for r in R})
            per = {}
            for r in R:
                per.setdefault(r["model"], {}).setdefault(r["seed"], []).append(r)
            agg = {m: {"n_new": np.array([np.mean([x["n_new"] for x in v[s]]) for s in seeds]),
                       "u_arch": np.array([np.mean([x["u_arch"] for x in v[s]]) for s in seeds])}
                   for m, v in per.items()}
            prods = sorted([m for m in agg if m.startswith("PROD-l")], key=lambda m: -float(m[6:]))
            out = {}
            for m, v in agg.items():
                # product frontier interpolated at the model's novelty, per seed (n_new decreases with sharpening)
                fr = []
                for k in range(len(seeds)):
                    xs = np.array([agg[p]["n_new"][k] for p in prods])
                    ys = np.array([agg[p]["u_arch"][k] for p in prods])
                    o = np.argsort(xs)
                    fr.append(np.interp(v["n_new"][k], xs[o], ys[o]))
                fr = np.array(fr)
                out[m] = {"n_new_median": float(np.median(v["n_new"])), "u_arch_median": float(np.median(v["u_arch"])),
                          "u_arch_ratio_vs_matched_product": _boot_ratio(v["u_arch"], fr)}
            res[f"{inst}|{dname}"] = out
    with open(os.path.join(OUT, "frontier_CLD2.json"), "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        if k == "label":
            continue
        print(k)
        for m, x in v.items():
            print("  ", m, round(x["n_new_median"], 3), round(x["u_arch_median"], 4),
                  [round(y, 3) for y in x["u_arch_ratio_vs_matched_product"]])


def cmd_run():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(inst, s, False) for inst in INST for s in SEEDS] + [("P-EF200", s, True) for s in SEEDS]
    rec, mis, fid = [], [], []
    with Pool(14) as pool:
        for k, (r, m, f) in enumerate(pool.imap_unordered(one_run, jobs)):
            rec += r
            mis += m
            fid += f
            if (k + 1) % 20 == 0:
                print(f"[{k + 1}/{len(jobs)}]", flush=True)
    with open(os.path.join(OUT, "cases.json"), "w") as f:
        json.dump(rec, f)
    with open(os.path.join(OUT, "mi.json"), "w") as f:
        json.dump(mis, f)
    with open(os.path.join(OUT, "fidelity.json"), "w") as f:
        json.dump({"max_abs_diff_product_E5_vs_logged_P": float(max(fid)), "n": len(fid)}, f)
    print("cases", len(rec), "fidelity max diff", max(fid))


# ------------------------------------------------------------------------------------------- analysis --

def _boot_ratio(a, b, B=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(a), (B, len(a)))
    r = a[idx].mean(1) / np.maximum(b[idx].mean(1), 1e-12)
    return float(a.mean() / max(b.mean(), 1e-12)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _boot_mean(d, B=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.RandomState(seed)
    m = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def landscape():
    rel = CX.structural_relations(CX.TSS_EDGES)
    out = {}
    for inst, (_, ref) in INST.items():
        ctx = table_ctx(ref)
        res = {}
        for scale in ("raw", "rank"):
            y = ctx["err"] if scale == "raw" else np.argsort(np.argsort(ctx["err"])).astype(float)
            full = D.anova_shares(D.to_cube(y, ctx["G"], F))
            keep = np.all(ctx["G"] != A.TSS_NONE, axis=1)
            sub = D.anova_shares(D.to_cube(y[keep], ctx["G"][keep] - 1, F - 1))
            by = {}
            for key, sh in (("all", full), ("no_none", sub)):
                cls = {}
                for (a, b), r in rel.items():
                    cls.setdefault(r, []).append(float(sh["pair"][a, b]))
                adj = [float(sh["pair"][a, a + 1]) for a in range(L - 1)]
                nonadj = [float(sh["pair"][a, b]) for a in range(L) for b in range(a + 2, L)]
                by[key] = {"order": {str(k): v for k, v in sh["order"].items()},
                           "pair_share_by_relation_sum": {r: float(np.sum(v)) for r, v in cls.items()},
                           "pair_share_by_relation_mean": {r: float(np.mean(v)) for r, v in cls.items()},
                           "encoding_adjacent_mean": float(np.mean(adj)), "non_adjacent_mean": float(np.mean(nonadj)),
                           "top_pairs": sorted([[round(float(sh["pair"][a, b]), 4), [a, b], rel[(a, b)]]
                                                for (a, b) in rel], reverse=True)[:5]}
            res[scale] = by
        out[inst] = res
    return out


def cmd_analyze():
    with open(os.path.join(OUT, "cases.json")) as f:
        rec = json.load(f)
    with open(os.path.join(OUT, "mi.json")) as f:
        mis = json.load(f)
    res = {"label": "CL-D (pre-registered, stageCL_design.md §4)", "per_instance": {}}
    models = sorted({r["model"] for r in rec})
    for inst in INST:
        R = [r for r in rec if r["inst"] == inst and not r["neutral"]]
        Rn = [r for r in rec if r["inst"] == inst and r["neutral"]]
        block = {}
        for dname in ("E5", "H20"):
            per = {}
            for m in models:
                rows = [r for r in R if r["data"] == dname and r["model"] == m]
                if not rows:
                    continue
                by_seed = {}
                for r in rows:
                    by_seed.setdefault(r["seed"], []).append(r)
                seeds = sorted(by_seed)
                per[m] = {"seeds": seeds,
                          "u_arch": [np.mean([r["u_arch"] for r in by_seed[s]]) for s in seeds],
                          "u_front": [np.mean([r["u_front"] for r in by_seed[s]]) for s in seeds],
                          "n_new": [np.mean([r["n_new"] for r in by_seed[s]]) for s in seeds],
                          "logp": [np.mean([r["logp_future"] for r in by_seed[s] if r["logp_future"] is not None])
                                   for s in seeds],
                          "n_params": int(np.median([r["n_params"] for r in rows]))}
                rn = [r for r in Rn if r["data"] == dname and r["model"] == m and r["logp_future"] is not None]
                bsn = {}
                for r in rn:
                    bsn.setdefault(r["seed"], []).append(r["logp_future"])
                per[m]["logp_neutral"] = [np.mean(v) for _, v in sorted(bsn.items())]
            summ = {}
            base = per["PROD"]
            for m, v in per.items():
                d = {"u_arch_median": float(np.median(v["u_arch"])), "u_front_median": float(np.median(v["u_front"])),
                     "n_new_median": float(np.median(v["n_new"])), "n_params": v["n_params"]}
                if m != "PROD":
                    d["u_arch_ratio_vs_PROD"] = _boot_ratio(v["u_arch"], base["u_arch"])
                    d["u_front_ratio_vs_PROD"] = _boot_ratio(v["u_front"], base["u_front"])
                    d["logp_gain_vs_PROD"] = _boot_mean(np.array(v["logp"]) - np.array(base["logp"]))
                    if v["logp_neutral"] and base["logp_neutral"]:
                        d["logp_gain_vs_PROD_neutral"] = _boot_mean(np.array(v["logp_neutral"]) -
                                                                    np.array(base["logp_neutral"]))
                    if m + "-P" in per:
                        d["u_arch_ratio_vs_permuted"] = _boot_ratio(v["u_arch"], per[m + "-P"]["u_arch"])
                summ[m] = d
            block[dname] = summ
        res["per_instance"][inst] = block
    # decision rule (design §4.4)
    dec = {}
    for dname in ("E5", "H20"):
        for m in models:
            s200 = res["per_instance"]["P-EF200"][dname].get(m, {})
            s12 = res["per_instance"]["P-EF12"][dname].get(m, {})
            if m == "PROD" or m.endswith("-P") or "u_arch_ratio_vs_PROD" not in s200:
                continue
            r1 = s200["u_arch_ratio_vs_PROD"]
            c1 = r1[0] >= 1.10 and r1[1] > 1.0
            perm = s200.get("u_arch_ratio_vs_permuted")
            c2 = perm is not None and perm[0] >= 1.05 and perm[1] > 1.0
            lg = s200["logp_gain_vs_PROD"]
            c3 = lg[1] > 0
            c4 = s12.get("u_arch_ratio_vs_PROD", [0])[0] >= 1.0
            dec[f"{m}|{dname}"] = {"ratio": r1, "vs_permuted": perm, "logp_gain": lg,
                                   "ratio_P-EF12": s12.get("u_arch_ratio_vs_PROD"),
                                   "c1": c1, "c2": c2 if perm is not None else "n/a (no permuted control)",
                                   "c3": c3, "c4": c4,
                                   "useful": bool(c1 and c3 and c4 and (c2 is True or perm is None)),
                                   "near": bool(r1[0] >= 1.05)}
    useful = [k for k, v in dec.items() if v["useful"]]
    near = [k for k, v in dec.items() if v["near"]]
    res["decision"] = {"cells": dec, "useful": useful,
                       "answer": "yes" if useful else ("insufficient" if near else "no")}
    # MI by relation (final H20 sets)
    rel = CX.structural_relations(CX.TSS_EDGES)
    mi_sum = {}
    for key, sel in (("P-EF200", lambda r: r["inst"] == "P-EF200" and not r["neutral"]),
                     ("P-EF12", lambda r: r["inst"] == "P-EF12" and not r["neutral"]),
                     ("neutral", lambda r: r["neutral"])):
        rows = [r for r in mis if sel(r)]
        by = {}
        for r in rows:
            by.setdefault(rel[(r["a"], r["b"])], []).append(r)
        n_sets = len({(r["seed"], r["i"]) for r in rows})
        mi_sum[key] = {"n_sets": n_sets,
                       "share_sets_with_any_holm_pair": float(np.mean([any(r["p_holm"] < 0.05 for r in rows
                                                                           if (r["seed"], r["i"]) == k)
                                                                       for k in {(r["seed"], r["i"]) for r in rows}])),
                       "by_relation": {k: {"mean_mi": float(np.mean([r["mi"] for r in v])),
                                           "share_p_lt_0.05": float(np.mean([r["p"] < 0.05 for r in v])),
                                           "share_holm_lt_0.05": float(np.mean([r["p_holm"] < 0.05 for r in v]))}
                                       for k, v in by.items()},
                       "encoding_adjacent_share_p_lt_0.05": float(np.mean([r["p"] < 0.05 for r in rows
                                                                            if r["b"] == r["a"] + 1])),
                       "non_adjacent_share_p_lt_0.05": float(np.mean([r["p"] < 0.05 for r in rows
                                                                       if r["b"] > r["a"] + 1]))}
    res["mi_final_H20"] = mi_sum
    res["landscape"] = landscape()
    with open(os.path.join(OUT, "fidelity.json")) as f:
        res["fidelity"] = json.load(f)
    with open(os.path.join(OUT, "results_CLD.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["decision"]["answer"]), res["decision"]["useful"])
    for dname in ("E5", "H20"):
        for m, v in res["per_instance"]["P-EF200"][dname].items():
            print(dname, m, {k: (np.round(x, 3).tolist() if not isinstance(x, (int, str)) else x)
                             for k, x in v.items()})


if __name__ == "__main__":
    {"run": cmd_run, "analyze": cmd_analyze, "frontier": cmd_frontier}[sys.argv[1]]()
