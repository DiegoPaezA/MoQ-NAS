"""Stage 4E.1 (offline): per-direction update targets of Q5R4 under alternative elite selections.

    python scripts/benchmarks/stage4e1_elite_selection.py [--quick]

Reads benchmark_configs/matrices/stage4e1_elite_selection.yaml (frozen), the TSS development tables (validation
accuracy, FLOPs, latency; never a test column) and the logged guiding pools of the 30 Q5R4 runs of stage 2. Replays,
on the SAME pools, the elites each arm would select (one-step counterfactual). Writes only to
data/benchmarks/analysis/stage4e1/. No search is run; MoQ-NAS is untouched.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

from benchmarks import dependency_models as D  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.diagnostics import region_directions  # noqa: E402
from pmf_historical_audit import protocol_context  # noqa: E402

SPEC = os.path.join(ROOT, "benchmark_configs", "matrices", "stage4e1_elite_selection.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stage2")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stage4e1")
INSTANCES = {"T-2b": "tss_c10_acc_edgegpu", "T-3": "tss_c10_acc_flops_edgegpu",
             "T-4": "tss_c10_acc_flops_edgegpu_pixel3"}
ARMS = ["WS", "TCH", "WS_F", "TCH_F", "WS_Q50", "WS_FD"]
PRIMARY = ["empty_share", "functions_per_dir", "elite_igd_plus", "elite_hv_ratio", "target_front_mass"]
LOWER_IS_BETTER = {"empty_share", "elite_igd_plus"}
F, L, K = 5, 6, 5


# ------------------------------------------------------------------ selectors (pure functions of g, lam)

def is_empty(genotype):
    return sum(A.tss_live_edges(genotype)) == 0


def ws_score(g, lam):
    return g @ lam


def tch_score(g, lam):
    lp = np.maximum(np.asarray(lam, float), 1e-6)
    return -np.max(lp[None, :] * (1.0 - g), axis=1)


def ranked(g, lam, scal):
    """Pool indices in decreasing preference; Tchebycheff ties broken by the weighted sum, then by index."""
    ws = ws_score(g, lam)
    if scal == "WS":
        return np.lexsort((np.arange(len(g)), -ws))
    return np.lexsort((np.arange(len(g)), -ws, -tch_score(g, lam)))


def floor_mask(g, kind):
    if kind is None:
        return np.ones(len(g), bool)
    if kind == "acc":
        m = g[:, 0] >= np.median(g[:, 0])
    elif kind == "q50":
        m = np.all(g >= np.quantile(g, 0.5, axis=0)[None, :], axis=1)
    else:
        raise ValueError(kind)
    return m if m.sum() >= K else np.ones(len(g), bool)


def select(arm, g, lam, genotypes, k=K):
    scal = "TCH" if arm.startswith("TCH") else "WS"
    floor = {"WS_F": "acc", "TCH_F": "acc", "WS_Q50": "q50"}.get(arm)
    allowed = floor_mask(g, floor)
    order = [i for i in ranked(g, lam, scal) if allowed[i]]
    if arm != "WS_FD":
        return np.array(order[:k], int)
    seen, pick = set(), []
    for i in order:
        c = A.tss_canonical(genotypes[i])
        if c not in seen:
            seen.add(c)
            pick.append(i)
        if len(pick) == k:
            break
    rest = [i for i in order if i not in pick]
    return np.array((pick + rest)[:k], int)


# ------------------------------------------------------------------ metrics

def regions_of(gtab):
    R = region_directions(gtab.shape[1])
    gn = gtab / np.maximum(np.linalg.norm(gtab, axis=1, keepdims=True), 1e-12)
    return np.argmax(gn @ (R / np.linalg.norm(R, axis=1, keepdims=True)).T, axis=1)


def target_probs(elite_sets, G):
    probs = []
    for X in elite_sets:
        P = D.capped_mode(np.asarray(X), F)["P"]
        probs.append(np.exp(np.log(P[np.arange(L)[None, :], G]).sum(1)))
    return np.mean(probs, axis=0)


def entropy_q(X):
    H = []
    for l in range(L):
        q = np.bincount(np.asarray(X)[:, l], minlength=F) / len(X)
        q = q[q > 0]
        H.append(float(-(q * np.log(q)).sum()))
    return float(np.mean(H))


def gen_metrics(rows_per_dir, ctx, front_set):
    G, N = ctx["G"], len(ctx["G"])
    slots = [r for rs in rows_per_dir for r in rs]
    union = sorted(set(slots))
    acc = -ctx["Fmin"][:, 0]
    mix = target_probs([G[rs] for rs in rows_per_dir], G)
    fr = ctx["front_rows"]
    return {
        "empty_share": float(np.mean([is_empty(G[r]) for r in slots])),
        "functions_per_dir": float(np.mean([len({A.tss_canonical(G[r]) for r in rs}) for rs in rows_per_dir])),
        "elite_acc_median": float(np.median(acc[slots])),
        "elite_igd_plus": float(I.igd_plus_to_front(ctx["Fmin"][union], ctx["ref"])),
        "elite_hv_ratio": float(I.hv_ratio(ctx["Fmin"][union], ctx["ref"])),
        "elite_regions": int(len(set(regions_of(ctx["g"][union]).tolist()))),
        "elite_front_share": float(np.mean([r in front_set for r in slots])),
        "target_front_mass": float(mix[fr].sum() / (len(fr) / N)),
        "target_entropy": float(np.mean([entropy_q(G[rs]) for rs in rows_per_dir])),
    }


# ------------------------------------------------------------------ replay over the Q5R4 traces

def replay_run(run_dir, ctx, gens):
    run = A.load_run(run_dir)
    eff = run.eff
    if eff["num_quantum_ind"] != 5 or eff["repetition"] != 4 or len(run.gens) != 99 or eff["k_elites"] != K \
            or eff["topP_mult"] != 1 or eff["moead_q_low"] != 0:
        raise RuntimeError(f"not the Q5R4 reference configuration: {run_dir}")
    h = A.helper_for(run)
    key = {tuple(int(x) for x in g): i for i, g in enumerate(ctx["G"])}
    front_set = set(ctx["front_rows"].tolist())
    dirs = [h._ref_dirs[h._ind_to_dir[i]] for i in range(eff["num_quantum_ind"])]
    per_arm = {a: [] for a in ARMS}
    agree = []
    for gen in gens:
        pool = run.pool[gen]
        objs = np.stack([run.fit[tuple(int(x) for x in a)] for a in pool])
        gg = h._normalize_objectives_01(objs)
        cons = h._quantile_thresholds(gg)
        rows = np.array([key[tuple(int(x) for x in a)] for a in pool])
        for arm in ARMS:
            if arm == "WS":
                sel = [h.elite_indices(gg, cons, lam, K) for lam in dirs]
                mine = [select("WS", gg, lam, pool) for lam in dirs]
                agree.append(np.mean([set(a) == set(b) for a, b in zip(sel, mine)]))
            else:
                sel = [select(arm, gg, lam, pool) for lam in dirs]
            per_arm[arm].append(gen_metrics([rows[s] for s in sel], ctx, front_set))
    return per_arm, float(np.mean(agree))


def summarise(per_arm, gens, g_from):
    out = {}
    for arm, lst in per_arm.items():
        keep = [m for gen, m in zip(gens, lst) if gen >= g_from]
        out[arm] = {k: float(np.mean([m[k] for m in keep])) for k in keep[0]}
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def compare(seed_summ):
    """seed_summ: list over seeds of {arm: {metric: value}}. Paired Wilcoxon arm vs WS + Holm (5 arms x 5)."""
    tests, keys = [], []
    res = {}
    for arm in ARMS[1:]:
        res[arm] = {}
        for m in seed_summ[0]["WS"]:
            a = np.array([s[arm][m] for s in seed_summ])
            b = np.array([s["WS"][m] for s in seed_summ])
            ratio = float(np.median(a / np.where(b == 0, np.nan, b))) if np.any(b != 0) else float("nan")
            d = a - b
            better = (np.median(d) < 0) if m in LOWER_IS_BETTER else (np.median(d) > 0)
            r = {"arm_median": float(np.median(a)), "ws_median": float(np.median(b)),
                 "median_ratio": ratio, "median_diff": float(np.median(d)), "direction_better": bool(better)}
            if m in PRIMARY:
                p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
                r["p"] = p
                tests.append(p)
                keys.append((arm, m))
            res[arm][m] = r
    for (arm, m), pa in zip(keys, holm(tests)):
        res[arm][m]["p_holm"] = float(pa)
    return res


# ------------------------------------------------------------------ full-table reading and problem-change check

def full_table(ctx, dirs):
    G, g, acc = ctx["G"], ctx["g"], -ctx["Fmin"][:, 0]
    front_set = set(ctx["front_rows"].tolist())
    n_top = int(round(0.005 * len(G)))
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for k, tag in ((K, "K5"), (n_top, "top0.5%")):
            sets = [select(arm, g, np.asarray(lam, float), G, k=k) for lam in dirs]
            out[arm][tag] = {
                "empty_share": float(np.mean([is_empty(G[r]) for s in sets for r in s])),
                "functions_per_dir": [int(len({A.tss_canonical(G[r]) for r in s})) for s in sets],
                "acc_median_per_dir": [float(np.median(acc[s])) for s in sets],
                "front_share_per_dir": [float(np.mean([r in front_set for r in s])) for s in sets],
            }
    ref, Ff = ctx["ref"], ctx["Fmin"][ctx["front_rows"]]
    gf = ctx["g"][ctx["front_rows"]]
    acc_floor = gf[:, 0] >= np.median(gf[:, 0])
    q50 = np.all(gf >= np.quantile(gf, 0.5, axis=0)[None, :], axis=1)
    out["problem_check"] = {
        "acc_floor_front_hv_ratio": float(I.hv_ratio(Ff[acc_floor], ref)),
        "q50_floor_front_hv_ratio": float(I.hv_ratio(Ff[q50], ref)) if q50.any() else 0.0,
        "acc_floor_front_points": int(acc_floor.sum()), "q50_floor_front_points": int(q50.sum()),
        "front_points": int(len(Ff))}
    return out


# ------------------------------------------------------------------ gate

def gate(inst):
    res = {}
    for arm in ARMS[1:]:
        per = {}
        for code, r in inst.items():
            c = r["compare_1_99"][arm]
            tfm, igd, hv = c["target_front_mass"], c["elite_igd_plus"], c["elite_hv_ratio"]
            s1 = (tfm["median_ratio"] >= 1.25 and tfm["p_holm"] < 0.05 and tfm["direction_better"]) or \
                 (igd["median_ratio"] <= 0.8 and igd["p_holm"] < 0.05 and igd["direction_better"])
            hv_worse = hv["p_holm"] < 0.05 and not hv["direction_better"]
            reg = c["elite_regions"]
            s2 = (not hv_worse) and hv["median_ratio"] >= 0.99 and reg["arm_median"] >= reg["ws_median"]
            pc = r["full_table"]["problem_check"]
            if arm in ("TCH", "WS_FD"):
                s3 = True
            elif arm == "WS_Q50":
                s3 = pc["q50_floor_front_hv_ratio"] >= 0.95
            else:
                s3 = pc["acc_floor_front_hv_ratio"] >= 0.95
            per[code] = {"S1": bool(s1), "S2": bool(s2), "S3": bool(s3), "all": bool(s1 and s2 and s3)}
        n = sum(v["all"] for v in per.values())
        res[arm] = {"per_instance": per, "instances_passing": n, "evidence": n >= 2}
    return {"arms": res, "any_evidence": any(v["evidence"] for v in res.values()),
            "recommendation": "describe minimal modification" if any(v["evidence"] for v in res.values())
            else "close this line in TSS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 seeds, every 10th generation")
    args = ap.parse_args()
    import hashlib
    with open(SPEC, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    seeds = [1, 2] if args.quick else list(range(1, 11))
    gens = list(range(1, 100, 10)) if args.quick else list(range(1, 100))
    os.makedirs(OUT, exist_ok=True)
    result = {"spec_sha256": sha, "quick": args.quick, "seeds": seeds, "instances": {}}
    for code, proto in INSTANCES.items():
        ctx = protocol_context(proto)
        summ_all, summ_late, agree, dirs = [], [], [], None
        for s in seeds:
            d = os.path.join(RUNS, proto, "moqnas_topk_directed_noxover", f"seed_{s:03d}")
            per_arm, ag = replay_run(d, ctx, gens)
            agree.append(ag)
            summ_all.append(summarise(per_arm, gens, 1))
            summ_late.append(summarise(per_arm, gens, 50))
            if dirs is None:
                eff = A.load_run(d).eff
                dirs = [eff["reference_directions"][j] for j in eff["individual_to_direction"]]
        result["instances"][code] = {
            "directions": dirs, "ws_replay_agreement": float(np.mean(agree)),
            "per_seed_1_99": summ_all,
            "compare_1_99": compare(summ_all), "compare_50_99": compare(summ_late),
            "full_table": full_table(ctx, dirs)}
        print(code, "replay agreement", round(float(np.mean(agree)), 4), flush=True)
    result["gate"] = gate(result["instances"])
    name = "results_quick.json" if args.quick else "results.json"
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["gate"], indent=1))


if __name__ == "__main__":
    main()
