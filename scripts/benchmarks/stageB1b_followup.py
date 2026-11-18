"""Stage B1b follow-up analyses (EXPLORATORY / POST HOC, not pre-registered; docs/stages/stageB1b.md §7-§8).

    python scripts/benchmarks/stageB1b_followup.py

Reads only the B1b runs and analysis CSVs (no run is executed) and writes
data/benchmarks/analysis/stageB1b/followup.json:
  1. factorial interaction (update x variation) on log median IGD+, bootstrap CI;
  2. duplicates by slot type (variation children vs PMF draws) and whether the duplicate repeats an archive member;
  3. operator choice of the variation children: does the new value already appear among the direction elites?
     (S2 under S5 copies elite values; U1 does not) and the success of each slot type;
  4. null concentration of the S5 estimator as a function of K and the Laplace pseudo-count (drift-control design);
  5. B5 / B6 against the competitors on the shared seeds 21-40 (descriptive, unadjusted);
  6. saturation of the Hamming-1 neighbourhood of the front members (room for a duplicate-avoiding operator).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
import stageB1b_campaign as C  # noqa: E402


def boot_median(x, B, rng):
    x = np.asarray(x, float)
    return np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)


def interaction(rows, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for inst in ("P-EF200", "P-EF12"):
        v = {a: [float(r["igd_plus_U1000"]) for r in rows if r["instance"] == inst and r["arm"] == a]
             for a in ("B1", "B2", "B3", "B4", "B5", "B6")}
        bm = {a: boot_median(x, B, rng) for a, x in v.items()}
        m = {a: float(np.median(x)) for a, x in v.items()}
        for tag, (lo_v, hi_v) in {"U1": ("B3", "B5"), "S2": ("B4", "B6")}.items():
            # log-ratio interaction: [log B(S5,var) - log B(S5,none)] - [log B(E3,var) - log B(E3,none)]
            point = np.log(m[hi_v] / m["B2"]) - np.log(m[lo_v] / m["B1"])
            bs = np.log(bm[hi_v] / bm["B2"]) - np.log(bm[lo_v] / bm["B1"])
            out[f"{inst}|{tag}"] = {
                "variation_effect_under_E3": m[lo_v] / m["B1"], "variation_effect_under_S5": m[hi_v] / m["B2"],
                "S5_effect_without_variation": m["B2"] / m["B1"], "S5_effect_with_variation": m[hi_v] / m[lo_v],
                "interaction_ratio": float(np.exp(point)),
                "interaction_ci95": [float(np.exp(np.quantile(bs, 0.025))), float(np.exp(np.quantile(bs, 0.975)))]}
    return out


def slot_analysis(mx):
    """Per run (P-EF200, first 1000 distinct + the duplicates before the 1000th distinct)."""
    from benchmarks.spaces import NATS_TSS
    from benchmarks.table import BenchmarkTable
    import yaml
    proto = mx["instances"]["P-EF200"]["protocol"]
    with open(S.proto_path(mx["instances"]["P-EF200"]["reference"])) as f:
        p = yaml.safe_load(f)
    table = BenchmarkTable.load(os.path.join(ROOT, p["table"]))
    G = np.array([NATS_TSS.from_arch_str(s) for s in table.arch_strs])
    out = {}
    for arm in ("B3", "B4", "B5", "B6"):
        spec = mx["lineB"]["arms"][arm]
        agg = {"var_dup": [], "pmf_dup": [], "var_new_value_in_elites": [], "var_success": [], "pmf_success": []}
        for s in C.seeds(mx["lineB"]["seeds"]):
            d = C.run_dir(mx, spec, proto, s)
            z = np.load(os.path.join(d, "eval_trace.npz"))
            rows, gen, pos = z["row"], z["generation"], z["position"]
            F = S.to_min(z["objectives"], z["objective_senses"])
            from benchmarks.budget import requests_to_reach
            need = requests_to_reach(rows, 1000)
            seen = set()
            vd = vn = pd_ = pn = 0
            in_el, vs, ps_ = [], [], []
            arch_F = np.zeros((0, 2))
            arch_G = np.zeros((0, G.shape[1]), int)
            for k in range(need):
                is_var = gen[k] >= 1 and pos[k] < 10
                dup = int(rows[k]) in seen
                if is_var:
                    vn += 1
                    vd += dup
                else:
                    pn += 1
                    pd_ += dup
                g = G[rows[k]]
                if is_var and len(arch_G):
                    # the parent is an archive member at Hamming 1; does the new gene value occur in the archive's
                    # other members at that gene (copied value) ?
                    h = np.sum(arch_G != g, axis=1)
                    par = np.where(h == 1)[0]
                    if len(par):
                        pa = arch_G[par[0]]
                        l = int(np.where(pa != g)[0][0])
                        in_el.append(bool(np.any(np.delete(arch_G, par[0], axis=0)[:, l] == g[l])))
                if not dup:
                    seen.add(int(rows[k]))
                    f = F[k]
                    dom = len(arch_F) and np.any(np.all(arch_F <= f, axis=1) & np.any(arch_F < f, axis=1))
                    (vs if is_var else ps_).append(not dom)
                    if not dom:
                        keep = ~(np.all(f <= arch_F, axis=1) & np.any(f < arch_F, axis=1)) if len(arch_F) else \
                            np.zeros(0, bool)
                        arch_F = np.vstack([arch_F[keep], f])
                        arch_G = np.vstack([arch_G[keep], g])
            agg["var_dup"].append(vd / max(1, vn))
            agg["pmf_dup"].append(pd_ / max(1, pn))
            agg["var_new_value_in_elites"].append(float(np.mean(in_el)) if in_el else np.nan)
            agg["var_success"].append(float(np.mean(vs)) if vs else np.nan)
            agg["pmf_success"].append(float(np.mean(ps_)) if ps_ else np.nan)
        out[arm] = {k: float(np.nanmedian(v)) for k, v in agg.items()}
    return out


def null_grid():
    out = {}
    for K in (5, 10, 20):
        for lap in (1.0, 2.0, 5.0):
            v = C.null_concentration(K=K, laplace=lap, n=40000)
            out[f"K{K}_laplace{lap:g}"] = {"mean": float(v.mean()), "q99": float(np.quantile(v, 0.99))}
    return out


def vs_competitors(mx, rowsB, rowsA, B=10000, seed=0):
    from scipy.stats import mannwhitneyu
    out = {}
    for inst in mx["instances"]:
        for arm in ("B3", "B5", "B6"):
            x = [float(r["igd_plus_U1000"]) for r in rowsB if r["instance"] == inst and r["arm"] == arm
                 and int(r["seed"]) <= 40]
            for comp in ("N3D", "LOMONAS", "N2D", "IMS-LOMONAS", "MOEAD"):
                y = [float(r["igd_plus_U1000"]) for r in rowsA if r["instance"] == inst and r["arm"] == comp]
                rr, lo, hi = C.ratio_ci(x, y, 0.95, B, seed)
                out[f"{inst}|{arm}/{comp}"] = {"ratio": rr, "ci95": [lo, hi],
                                               "p_unadjusted": float(mannwhitneyu(x, y).pvalue)}
    return out


def neighbourhood_saturation(mx):
    """Share of the 24 Hamming-1 neighbours of every front member (first 1000 distinct, P-EF200) already evaluated."""
    import yaml
    from benchmarks.budget import requests_to_reach
    from benchmarks.spaces import NATS_TSS
    from benchmarks.table import BenchmarkTable
    proto = mx["instances"]["P-EF200"]["protocol"]
    with open(S.proto_path(mx["instances"]["P-EF200"]["reference"])) as f:
        p = yaml.safe_load(f)
    T = BenchmarkTable.load(os.path.join(ROOT, p["table"]))
    G = np.array([NATS_TSS.from_arch_str(a) for a in T.arch_strs])
    idx = {tuple(g): i for i, g in enumerate(G)}
    L, F = G.shape[1], int(G.max()) + 1
    out = {}
    for arm in ("B3", "B4", "B5", "B6"):
        sat = []
        for s in C.seeds(mx["lineB"]["seeds"]):
            z = np.load(os.path.join(C.run_dir(mx, mx["lineB"]["arms"][arm], proto, s), "eval_trace.npz"))
            need = requests_to_reach(z["row"], 1000)
            rows = z["row"][:need]
            ev = set(rows.tolist())
            Fo = S.to_min(z["objectives"][:need], z["objective_senses"])
            u, first = np.unique(rows, return_index=True)
            Fu = Fo[first]
            for i in range(len(Fu)):
                if np.any(np.all(Fu <= Fu[i], 1) & np.any(Fu < Fu[i], 1)):
                    continue
                g, c = G[u[i]], 0
                for l in range(L):
                    for o in range(F):
                        if o != g[l]:
                            h = g.copy()
                            h[l] = o
                            c += idx[tuple(h)] in ev
                sat.append(c / (L * (F - 1)))
        out[arm] = {"median_evaluated_share": float(np.median(sat)), "share_saturated": float(np.mean(np.array(sat) == 1))}
    return out


def main():
    mx = C.load_matrix()
    rowsB = C.read_csv(os.path.join(C.OUT, "lineB_per_seed.csv"))
    rowsA = C.read_csv(os.path.join(C.OUT, "lineA_per_seed.csv"))
    res = {"label": "EXPLORATORY / POST HOC (not pre-registered)",
           "interaction": interaction(rowsB), "slots_P-EF200": slot_analysis(mx), "null_grid": null_grid(),
           "vs_competitors_seeds_21_40": vs_competitors(mx, rowsB, rowsA),
           "neighbourhood_saturation_P-EF200": neighbourhood_saturation(mx)}
    with open(os.path.join(C.OUT, "followup.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
