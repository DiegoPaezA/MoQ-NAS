"""Stage 4D.1 (offline): are gene-independent PMFs a relevant limitation? Landscape vs selected-set dependence.

    python scripts/benchmarks/stage4d1_dependency.py [--quick]

Reads benchmark_configs/matrices/stage4d1_dependency.yaml (frozen), the complete TSS development tables of
T-2b/T-3/T-4 (validation accuracy, FLOPs, latency; never a test column) and the logged PMFs / pools of the Q5R4
reference runs (stage 2). Writes only to data/benchmarks/analysis/stage4d1/. No search is run; MoQ-NAS is untouched.
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

from benchmarks import dependency_models as D  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.pareto_tools import nondominated_mask  # noqa: E402
from pmf_historical_audit import protocol_context, top_rows  # noqa: E402

SPEC = os.path.join(ROOT, "benchmark_configs", "matrices", "stage4d1_dependency.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stage4d1")
F, L = 5, 6
NONE = A.TSS_NONE
ALPHA = 0.5


def fitters(n_init=10, ks=(2, 3, 4)):
    out = {"P": lambda T: D.fit_product(T, F, ALPHA), "CL": lambda T: D.fit_chow_liu(T, F, ALPHA)}
    for k in ks:
        out[f"MIX{k}"] = (lambda kk: lambda T: D.fit_mixture(T, F, kk, ALPHA, n_init=n_init))(k)
    return out


# ------------------------------------------------------------------ landscape

def structural_square(gs, pair, ops):
    """Square is structural if it involves op none on a or b, or a/b is dead, or liveness differs."""
    a, b = pair
    if NONE in (gs[0][a], gs[0][b], ops[0], ops[1]):
        return True
    lives = [A.tss_live_edges(g) for g in gs]
    return len(set(lives)) > 1 or not all(lv[a] and lv[b] for lv in lives)


def anova_block(y, G):
    full = D.anova_shares(D.to_cube(y, G, F))
    keep = np.all(G != NONE, axis=1)
    sub = D.anova_shares(D.to_cube(y[keep], G[keep] - 1, F - 1))
    iu = np.triu_indices(L, 1)
    top = sorted(zip(full["pair"][iu], zip(*iu)), reverse=True)[:3]
    return {"main_share": full["order"][1], "pair_share": full["order"][2],
            "higher_share": sum(v for k, v in full["order"].items() if k >= 3),
            "main_share_no_none": sub["order"][1], "interaction_share_no_none": 1 - sub["order"][1],
            "top_pairs": [[round(float(v), 4), [int(i), int(j)]] for v, (i, j) in top]}


def landscape(ctx, S, tops, cols):
    G = ctx["G"]
    out = {"objectives": {}, "scalarised": {}}
    for j, c in enumerate(cols):
        y = ctx["Fmin"][:, j]
        out["objectives"][c] = {"raw": anova_block(y, G), "rank": anova_block(rankdata(y), G)}
    canon = np.array([D.index(np.array([A.tss_canonical(g)]), F)[0] for g in G])
    acc = ctx["Fmin"][:, 0]
    _, inv = np.unique(canon, return_inverse=True)
    cnt, sm_ = np.bincount(inv), np.bincount(inv, acc)
    within = float((np.bincount(inv, acc ** 2) - sm_ ** 2 / cnt).sum() / len(acc))
    out["structure"] = {"functional_classes": int(inv.max() + 1), "share_noncanonical": float(np.mean(canon != D.index(G, F))),
                        "within_class_var_share_obj0": float(within / acc.var())}
    eps = []
    for d in range(S.shape[1]):
        s = S[:, d]
        tau = 0.01 * (s.max() - np.median(s))
        e = D.sign_epistasis(D.to_cube(s, G, F), G[tops[d]], tau, structural_square)
        out["scalarised"][f"d{d}"] = {"raw": anova_block(s, G), "rank": anova_block(rankdata(s), G),
                                      "tau": float(tau), **{k: v for k, v in e.items()}}
        eps.append(e)
    tot = {k: sum(e[k] for e in eps) for k in eps[0]}
    out["sign_epistasis_top"] = {"squares": tot["squares"], "sign_rate": tot["sign"] / tot["squares"],
                                 "operational_rate": (tot["sign"] - tot["sign_structural"]) / tot["squares"],
                                 "structural_share_of_sign": tot["sign_structural"] / max(1, tot["sign"]),
                                 "reciprocal_rate": tot["reciprocal"] / tot["squares"],
                                 "eps_over_single": tot["abs_eps"] / tot["abs_single"]}
    return out


# --------------------------------------------------------------- target sets

def set_analysis(X, n_perm=1000, models=None, reps=5, seed=0):
    X = np.asarray(X, int)
    obs, null, p = D.mi_permutation(X, F, n_perm=n_perm, seed=seed)
    iu = np.triu_indices(L, 1)
    ph = D.holm(p[iu])
    sig = [(int(a), int(b)) for a, b, q in zip(*iu, ph) if q < 0.05]
    struct = [D.pointwise_share(X, a, b, F, lambda i, j: i == NONE or j == NONE) for a, b in sig]
    rng = np.random.default_rng(seed + 1)
    tc = D.total_correlation(X, F)
    tc_null = np.mean([D.total_correlation(np.column_stack([rng.permutation(X[:, l]) for l in range(L)]), F)
                       for _ in range(200)])
    cl = D.fit_chow_liu(X, F, ALPHA)
    tree_mi = sorted([obs[c, pp] for c, pp in enumerate(cl["parent"]) if pp >= 0], reverse=True)
    tree_pairs = sorted([((obs[c, pp]), (min(c, pp), max(c, pp))) for c, pp in enumerate(cl["parent"]) if pp >= 0],
                        reverse=True)
    rec = {"n": len(X), "distinct_functions": int(len({A.tss_canonical(x) for x in X})),
           "dead_edges_mean": float(np.mean([L - sum(A.tss_live_edges(x)) for x in X])),
           "sig_pairs": sig, "n_sig_pairs": len(sig), "structural_share_sig": struct,
           "mi_excess_sum": float((obs - null)[iu].sum()), "tc": tc, "tc_null": float(tc_null),
           "tc_excess": float(tc - tc_null), "tc_residual_after_tree": float(tc - sum(tree_mi)),
           "tree_top3_share": float(sum(tree_mi[:3]) / max(1e-12, sum(tree_mi))),
           "tree_top_pairs": [[round(float(v), 4), list(pq)] for v, pq in tree_pairs[:3]]}
    ho = D.cv_heldout(X, F, models or fitters(), reps=reps, seed=seed)
    base = ho["P"]
    pm = {k: np.exp(v) for k, v in ho.items()}
    for k, v in ho.items():
        if k == "P":
            continue
        rec[f"gain_{k}"] = float(np.mean(v - base))
        rec[f"gain_{k}_ci"] = D.boot_ci_mean(v - base)
        rec[f"mass_ratio_{k}"] = float(pm[k].mean() / pm["P"].mean())
        rec[f"mass_ratio_{k}_ci"] = D.boot_ci_ratio_of_means(pm[k], pm["P"])
    dep = [k for k in ho if k != "P"]
    best = max(dep, key=lambda k: rec[f"gain_{k}"])
    rec["best_model"] = best
    mix = [k for k in dep if k.startswith("MIX")]
    if mix and "CL" in ho:
        bm = max(mix, key=lambda k: rec[f"gain_{k}"])
        rec["mix_minus_cl_ci"] = D.boot_ci_mean(ho[bm] - ho["CL"])
    rec["heldout_mass_P"] = float(pm["P"].mean())      # mean p(x_test) under P; x N = mass ratio
    rec["heldout_mass"] = {k: float(v.mean()) for k, v in pm.items()}
    return rec


def model_probs(model, G):
    return np.exp(D.logp(model, G))


def search_metrics(probs, S, tops, front_rows, N):
    """probs: list over directions of probability vectors over the table."""
    mix = np.mean(probs, axis=0)
    own = [probs[d][tops[d]].sum() / (len(tops[d]) / N) for d in range(len(probs))]
    reg = []
    for d, p in enumerate(probs):
        s = S[:, d]
        reg.append(float(p @ (s.max() - s) / (s.max() - s.mean())))
    return {"front_mass_ratio": float(mix[front_rows].sum() / (len(front_rows) / N)),
            "own_top_mass_ratio": [float(v) for v in own], "regret": reg}


# ------------------------------------------------------------------ traces

def q5r4_runs(proto, seeds):
    base = os.path.join(RUNS, "stage2", proto, "moqnas_topk_directed_noxover")
    return [os.path.join(base, f"seed_{s:03d}") for s in seeds]


def trace_part(ctx, run_dirs, tops, S, n_perm, reps):
    G, N = ctx["G"], len(ctx["G"])
    key = {tuple(int(x) for x in g): i for i, g in enumerate(G)}
    actual, elites = [], []
    for d_ in run_dirs:
        run = A.load_run(d_)
        if run.eff["num_quantum_ind"] != 5 or run.eff["repetition"] != 4 or len(run.gens) != 99:
            raise RuntimeError(f"not Q5R4: {d_}")
        P = run.P[99]
        probs = [np.exp(np.log(P[k][np.arange(L)[None, :], G]).sum(1)) for k in range(5)]
        actual.append(search_metrics(probs, S, tops, ctx["front_rows"], N))
        h = A.helper_for(run)
        sets = [set() for _ in range(5)]
        for g in run.gens:
            if g >= 50:
                for k, e in enumerate(A.direction_elites(run, h, g)):
                    sets[run.eff["individual_to_direction"][k]] |= {tuple(int(x) for x in r) for r in e}
        for k, st in enumerate(sets):
            X = np.array(sorted(st))
            r = set_analysis(X, n_perm=n_perm, models={k_: v for k_, v in fitters(3, (2,)).items()},
                             reps=reps, seed=k)
            r["top_overlap"] = float(np.mean([key[t] in set(tops[k]) for t in st]))
            elites.append(r)
    return actual, elites


# --------------------------------------------------------------- synthetic

def synthetic(reps, sizes, n_perm, cv_reps):
    G = D.full_factorial(L, F)
    canon = np.array([A.tss_canonical(g) for g in G])
    out = {}
    for name in ("S0_independent", "S1_additive_selection", "S2_planted_pair", "S3_connectivity"):
        for n in sizes:
            res = []
            for r in range(reps):
                rng = np.random.default_rng(1000 * r + n)
                W = rng.normal(size=(L, F))
                add = W[np.arange(L)[None, :], G].sum(1)
                extra = {}
                if name == "S0_independent":
                    P = rng.dirichlet(np.full(F, 0.5), size=L)
                    st = set()
                    while len(st) < n:
                        st.add(tuple(int(rng.choice(F, p=P[l])) for l in range(L)))
                    X = np.array(sorted(st))
                else:
                    if name == "S1_additive_selection":
                        cost = rng.normal(size=(L, F))[np.arange(L)[None, :], G].sum(1)
                        y = 0.5 * (add - add.min()) / np.ptp(add) - 0.5 * (cost - cost.min()) / np.ptp(cost)
                    elif name == "S2_planted_pair":
                        # genes 0 and 3 carry no additive effect, so (2, 2) and (3, 3) tie and both enter the set
                        W0 = W.copy()
                        W0[[0, 3]] = 0.0
                        add0 = W0[np.arange(L)[None, :], G].sum(1)
                        hit = ((G[:, 0] == 2) & (G[:, 3] == 2)) | ((G[:, 0] == 3) & (G[:, 3] == 3))
                        y = 0.3 * add0 + 6.0 * hit
                    else:
                        y = W[np.arange(L)[None, :], canon].sum(1)
                    rows = np.argsort(-y, kind="stable")[:n]
                    X = G[rows]
                    if name == "S3_connectivity" and r < 3:
                        cube = D.to_cube(y, G, F)
                        keep = np.all(G != NONE, axis=1)
                        sub = D.anova_shares(D.to_cube(y[keep], G[keep] - 1, F - 1))
                        e = D.sign_epistasis(cube, X[:20], 0.0, structural_square)
                        extra = {"no_none_interaction": 1 - sub["order"][1],
                                 "sign": e["sign"], "sign_structural": e["sign_structural"]}
                a = set_analysis(X, n_perm=n_perm, models=fitters(3, (2,)), reps=cv_reps, seed=r)
                a.update(extra)
                a["planted_pair_sig"] = (0, 3) in a["sig_pairs"] if name == "S2_planted_pair" else None
                res.append(a)
            out[f"{name}_n{n}"] = {
                "reps": reps,
                "cl_gain_ci_pos": float(np.mean([x["gain_CL_ci"][0] > 0 for x in res])),
                "mix2_gain_ci_pos": float(np.mean([x["gain_MIX2_ci"][0] > 0 for x in res])),
                "any_sig_pair": float(np.mean([x["n_sig_pairs"] > 0 for x in res])),
                "gain_CL_median": float(np.median([x["gain_CL"] for x in res])),
                "mass_ratio_CL_median": float(np.median([x["mass_ratio_CL"] for x in res])),
                "mass_ratio_MIX2_median": float(np.median([x["mass_ratio_MIX2"] for x in res])),
                "planted_pair_sig": (float(np.mean([x["planted_pair_sig"] for x in res]))
                                     if name == "S2_planted_pair" else None),
                "structural_share_median": float(np.median([s for x in res for s in x["structural_share_sig"]]))
                if any(x["structural_share_sig"] for x in res) else None,
                "s3_checks": [{k: x[k] for k in ("no_none_interaction", "sign", "sign_structural")}
                              for x in res if "no_none_interaction" in x]}
            print("synthetic", name, n, {k: v for k, v in out[f"{name}_n{n}"].items() if k != "s3_checks"},
                  flush=True)
    return out


# -------------------------------------------------------------------- main

def instance(code, proto, spec, quick):
    ctx = protocol_context(proto)
    G, N = ctx["G"], len(ctx["G"])
    cols = ctx["ref"]["objective_columns"]
    seeds = list(range(1, 11)) if not quick else [1, 2]
    runs = q5r4_runs(proto, seeds)
    with open(os.path.join(runs[0], "run_meta.json")) as f:
        lam = np.asarray(json.load(f)["effective_parameters"]["reference_directions"], float)
    S = ctx["g"] @ lam.T
    tops = [top_rows(ctx, l_) for l_ in lam]
    front = ctx["front_rows"]
    # additive surrogate (selection null)
    Fadd = np.column_stack([D.additive_values(ctx["Fmin"][:, j], G, F) for j in range(ctx["M"])])
    frows_add = np.flatnonzero(nondominated_mask(Fadd))
    ideal, nadir = Fadd[frows_add].min(0), Fadd[frows_add].max(0)
    g_add = 1 - (Fadd - ideal) / np.where(nadir > ideal, nadir - ideal, 1.0)
    S_add = g_add @ lam.T
    n_top = len(tops[0])
    tops_add = [np.argsort(-S_add[:, d], kind="stable")[:n_top] for d in range(len(lam))]
    n_perm = 200 if quick else 1000
    reps = 1 if quick else 5
    out = {"proto": proto, "directions": lam.tolist(), "front_size": int(len(front)),
           "front_size_additive": int(len(frows_add))}
    print(code, "landscape", flush=True)
    out["landscape"] = landscape(ctx, S, tops, cols)
    sa = landscape({**ctx, "Fmin": Fadd}, S_add, tops_add, cols)["sign_epistasis_top"]
    out["landscape"]["sign_epistasis_top_additive_surrogate"] = sa
    print(code, "sets", flush=True)
    fit = fitters(3 if quick else 10)
    sets = {"front": front, **{f"top_d{d}": tops[d] for d in range(len(lam))}}
    sets_add = {"front": frows_add, **{f"top_d{d}": tops_add[d] for d in range(len(lam))}}
    out["sets"] = {k: set_analysis(G[v], n_perm, fit, reps) for k, v in sets.items()}
    out["sets_additive"] = {k: set_analysis(G[v], n_perm, fit, reps) for k, v in sets_add.items()}
    for k in out["sets"]:
        print(code, k, {m: round(out["sets"][k][f"gain_{m}"], 4) for m in ("CL", "MIX2", "MIX3", "MIX4")},
              "| add", {m: round(out["sets_additive"][k][f"gain_{m}"], 4) for m in ("CL", "MIX2")}, flush=True)
    # search metrics of models fitted on the whole top_d (in-sample) and gaps (held-out)
    sm = {}
    for name, fitter in [("E_engine_mode", lambda T: D.capped_mode(T, F, 0.9)), ("P", fit["P"]),
                         ("CL", fit["CL"]), ("MIX2", fit["MIX2"]), ("MIX3", fit["MIX3"])]:
        probs = [model_probs(fitter(G[tops[d]]), G) for d in range(len(lam))]
        sm[name] = search_metrics(probs, S, tops, front, N)
    uni = [np.full(N, 1.0 / N)] * len(lam)
    sm["uniform"] = search_metrics(uni, S, tops, front, N)
    print(code, "traces", flush=True)
    actual, elites = trace_part(ctx, runs, tops, S, n_perm, reps)
    sm["actual_Q5R4_g99"] = {
        "front_mass_ratio": float(np.median([a["front_mass_ratio"] for a in actual])),
        "own_top_mass_ratio": [float(np.median([a["own_top_mass_ratio"][d] for a in actual])) for d in range(5)],
        "regret": [float(np.median([a["regret"][d] for a in actual])) for d in range(5)]}
    out["search_metrics"] = sm
    gaps = []
    for d in range(len(lam)):
        r = out["sets"][f"top_d{d}"]
        P_ho = r["heldout_mass"]["P"] * N
        best = max(r["heldout_mass"][k] for k in r["heldout_mass"] if k != "P") * N
        A_ = sm["actual_Q5R4_g99"]["own_top_mass_ratio"][d]
        gaps.append({"A": A_, "P_ho": P_ho, "best_dep_ho": best, "learning_gap": P_ho / A_,
                     "representation_gap": best / P_ho, "E_insample": sm["E_engine_mode"]["own_top_mass_ratio"][d],
                     "P_insample": sm["P"]["own_top_mass_ratio"][d]})
    out["gaps"] = gaps
    out["elites"] = {
        "sets": len(elites), "n_median": float(np.median([e["n"] for e in elites])),
        "share_with_sig_pair": float(np.mean([e["n_sig_pairs"] > 0 for e in elites])),
        "n_sig_pairs_median": float(np.median([e["n_sig_pairs"] for e in elites])),
        "structural_share_median": (float(np.median([s for e in elites for s in e["structural_share_sig"]]))
                                    if any(e["structural_share_sig"] for e in elites) else None),
        "tc_excess_median": float(np.median([e["tc_excess"] for e in elites])),
        "cl_gain_ci_pos": float(np.mean([e["gain_CL_ci"][0] > 0 for e in elites])),
        "mix2_gain_ci_pos": float(np.mean([e["gain_MIX2_ci"][0] > 0 for e in elites])),
        "gain_CL_median": float(np.median([e["gain_CL"] for e in elites])),
        "mass_ratio_CL_median": float(np.median([e["mass_ratio_CL"] for e in elites])),
        "top_overlap_median": float(np.median([e["top_overlap"] for e in elites])),
        "distinct_functions_share_median": float(np.median([e["distinct_functions"] / e["n"] for e in elites])),
        "sig_pair_counts": {str(p): int(sum(tuple(p) in [tuple(q) for q in e["sig_pairs"]] for e in elites))
                            for p in [(a, b) for a in range(L) for b in range(a + 1, L)]}}
    return out


def gate(res, syn):
    v_s0 = all(syn[k]["cl_gain_ci_pos"] <= 0.10 for k in syn if k.startswith("S0"))
    s2 = syn["S2_planted_pair_n78"]
    v_s2 = s2["cl_gain_ci_pos"] >= 0.8 and s2["planted_pair_sig"] >= 0.8
    s3 = [c for k in syn if k.startswith("S3") for c in syn[k]["s3_checks"]]
    v_s3 = all(c["no_none_interaction"] < 1e-9 and c["sign"] == c["sign_structural"] for c in s3)
    out = {"V_pipeline": {"S0_specificity": v_s0, "S2_power": v_s2, "S3_structural": v_s3,
                          "valid": v_s0 and v_s2 and v_s3}, "instances": {}}
    for code, r in res.items():
        c2 = 0
        for k in r["sets"]:
            t, a = r["sets"][k], r["sets_additive"][k]
            bt, ba = t["best_model"], a["best_model"]
            c2 += int(t[f"gain_{bt}_ci"][0] > a[f"gain_{ba}_ci"][1])
        c3 = 0
        for d in range(5):
            t = r["sets"][f"top_d{d}"]
            bt = t["best_model"]
            c3 += int(t[f"mass_ratio_{bt}"] >= 1.25 and t[f"mass_ratio_{bt}_ci"][0] > 1)
        shares = [s for k in r["sets"] for s in r["sets"][k]["structural_share_sig"]]
        op_rate = r["landscape"]["sign_epistasis_top"]["operational_rate"]
        c4 = (np.median(shares) < 0.5 if shares else False) and op_rate >= 0.05
        rep = np.median([g["representation_gap"] for g in r["gaps"]])
        lrn = np.median([g["learning_gap"] for g in r["gaps"]])
        mix_cl = sum(int(r["sets"][f"top_d{d}"].get("mix_minus_cl_ci", (0, 0))[0] > 0) for d in range(5))
        out["instances"][code] = {"C2_sets": c2, "C2": c2 >= 3, "C3_sets": c3, "C3": c3 >= 3,
                                  "C4": bool(c4), "structural_share_median": float(np.median(shares)) if shares else None,
                                  "operational_sign_rate": op_rate, "C5": bool(rep >= lrn),
                                  "representation_gap_median": float(rep), "learning_gap_median": float(lrn),
                                  "mix_beats_cl_top_sets": mix_cl,
                                  "tree_top3_share_median": float(np.median([r["sets"][k]["tree_top3_share"]
                                                                              for k in r["sets"]]))}
    I = out["instances"]
    n = lambda f: sum(bool(f(v)) for v in I.values())  # noqa: E731
    lim = n(lambda v: v["C2"] and v["C3"] and v["C4"] and v["C5"]) >= 2
    sec = n(lambda v: v["C2"] and v["C3"]) >= 2
    label = "limiting" if lim else "secondary" if sec else "not_limiting"
    if not out["V_pipeline"]["valid"]:
        label += " (pipeline check failed: inconclusive)"
    out["label"] = label
    out["evidence_4C1"] = n(lambda v: v["mix_beats_cl_top_sets"] >= 3) >= 2
    concentrated = n(lambda v: v["tree_top3_share_median"] >= 0.5) >= 2
    out["justifies_4D2"] = lim or (sec and concentrated and n(lambda v: v["C4"]) >= 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke run (fewer permutations/seeds); not for the report")
    args = ap.parse_args()
    with open(SPEC) as f:
        spec = yaml.safe_load(f)
    out_dir = OUT + ("_quick" if args.quick else "")
    os.makedirs(out_dir, exist_ok=True)
    sy = spec["analyses"]["D_synthetic"]
    syn = synthetic(3 if args.quick else sy["reps"], sy["sizes"], 200 if args.quick else 1000, 1 if args.quick else 2)
    res = {code: instance(code, proto, spec, args.quick) for code, proto in spec["instances"].items()}
    g = gate(res, syn)
    dump = lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o))  # noqa: E731
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"synthetic": syn, "instances": res}, f, indent=1, default=dump)
    with open(os.path.join(out_dir, "gate.json"), "w") as f:
        json.dump(g, f, indent=1, default=dump)
    print(json.dumps(g, indent=1, default=dump))


if __name__ == "__main__":
    main()
