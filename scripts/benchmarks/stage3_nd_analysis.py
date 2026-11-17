"""Stage 3A.4: analysis of the number of directions Nd with Nq = 20, R = 1 (D5 / D10 / D20) and the F4b control
D5 vs Q5R4 (same 5 G0 directions). Diagnostic study: do PMFs that share a direction (and its elites) diversify?

    python scripts/benchmarks/stage3_nd_analysis.py

Reads benchmark_configs/matrices/stage3_nd.yaml (frozen) and the traces / PMF histories of the new runs
(data/benchmarks/runs/stage3_nd) and of the reused ones (stage 2, stage3_nq, X1). Never writes into a run directory.
Outputs in data/benchmarks/runs/stage3_nd/_analysis/: per_seed.csv, summary.csv, contrasts.csv, paired.csv,
gate.json. Quality, learning and drift indicators and the between-cell statistics are those of X2 / 3A.3; the exact
front, the regions and the offline normalisation are used only here, never by the search.
"""
import json
import os
import sys

import numpy as np
import yaml
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stage3_nq_analysis as NQ  # noqa: E402
import x2_learning_rate as X2  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.diagnostics import front_regions, jsd, region_recall  # noqa: E402
from pmf_historical_audit import protocol_context, top_rows  # noqa: E402

RUNS = NQ.RUNS
OUT = os.path.join(RUNS, "stage3_nd", "_analysis")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stage3_nd.yaml")
SOURCE = {"reused stage2": "stage2", "reused x1": "x1", "reused stage3_nq": "stage3_nq", "new": "stage3_nd"}
U_LIST = NQ.U_LIST
GENS = (25, 99)
PRIMARY = [("igd_plus", 500), ("igd_plus", 1000), ("front_found", 1000), ("igd_plus_sol2000", ""),
           ("front_mass_ratio_g25", ""), ("front_mass_ratio_g99", ""), ("regions_mass_gt1_g99", ""),
           ("recall_acc_axis_1000", "")]
X2.LOWER_IS_BETTER.update({
    "hv_ratio_sol2000": False, "spec5_log_ratio_g99": False, "spec_log_ratio_g99": False,
    "jsd_between_dir_g99": False, "jsd_within_dir_g99": False, "jsd_cross_seed_dir_g99": False,
    "rep_ratio_g99": False, "within_modes_frac_g99": False, "elite_jaccard_between_mean": True,
    "elite_jaccard_nn_dir": True, "distinct_modes_g99": False, "modes_on_front_g99": False,
    "mode_regions_g99": False})


def cells(mx):
    out = {}
    for group, neutral in (("configs", False), ("controls", False), ("neutral", True)):
        for code, spec in mx[group].items():
            v = spec["variant"]
            out[code] = (v + ("__neutral" if neutral else ""), SOURCE[spec["source"]], neutral,
                         v.startswith("moqnas") and v != "moqnas_frozen_noxover")
    return out


def mean_jsd(Pa, Pb):
    return float(np.mean([jsd(Pa[l], Pb[l]) for l in range(Pa.shape[0])]))


def dir_elites(run, helper, g):
    """K elite genotypes of every DIRECTION at generation g (deterministic, as the engine)."""
    pool = run.pool[g]
    objs = np.stack([run.fit[tuple(int(x) for x in a)] for a in pool])
    gg = helper._normalize_objectives_01(objs)
    cons = helper._quantile_thresholds(gg)
    return [set(map(tuple, pool[helper.elite_indices(gg, cons, lam, run.eff["k_elites"])].tolist()))
            for lam in helper._ref_dirs]


def structure(run, ctx, fixed5, top, regions, front_region):
    """Within/between-direction structure, specialisation (own Nd and fixed 5), modes and target redundancy."""
    Nq = run.eff["num_quantum_ind"]
    D = np.asarray(run.eff["reference_directions"], float)
    dmap = np.asarray(run.eff["individual_to_direction"], int)
    Nd = len(D)
    uni = 1.0 / ctx["F"] ** ctx["L"]
    out = {"Nd": Nd}
    # nearest fixed (Q5R4) direction of every PMF's direction, for spec5
    ang5 = NQ.angles(np.vstack([D, fixed5]))[:Nd, Nd:]
    own5 = np.argmin(ang5, axis=1)                    # first on ties
    for g in GENS:
        P = run.P[g]
        same = [(a, b) for a in range(Nq) for b in range(a + 1, Nq) if dmap[a] == dmap[b]]
        diff = [(a, b) for a in range(Nq) for b in range(a + 1, Nq) if dmap[a] != dmap[b]]
        if same:
            out[f"jsd_within_dir_g{g}"] = float(np.mean([mean_jsd(P[a], P[b]) for a, b in same]))
        out[f"jsd_between_dir_g{g}"] = float(np.mean([mean_jsd(P[a], P[b]) for a, b in diff]))
        # specialisation over the run's own directions (as 3A.3) and over the fixed 5 directions
        Ts = [top[tuple(np.round(lam, 12))] for lam in D]
        Mk = np.array([[A.set_mass(P[k], T) for T in Ts] for k in range(Nq)])
        out[f"spec_log_ratio_g{g}"] = float(np.mean(
            [np.log(Mk[k, dmap[k]] / np.mean([Mk[k, j] for j in range(Nd) if j != dmap[k]])) for k in range(Nq)]))
        T5 = [top[tuple(np.round(lam, 12))] for lam in fixed5]
        M5 = np.array([[A.set_mass(P[k], T) for T in T5] for k in range(Nq)])
        o = own5[dmap]
        out[f"spec5_log_ratio_g{g}"] = float(np.mean(
            [np.log(M5[k, o[k]] / np.mean([M5[k, j] for j in range(len(fixed5)) if j != o[k]])) for k in range(Nq)]))
        n_gt1 = 0
        for r in np.unique(regions):
            Gr = ctx["front_G"][regions == r]
            n_gt1 += int(np.mean([A.set_mass(P[k], Gr) for k in range(Nq)]) > len(Gr) * uni)
        out[f"regions_mass_gt1_g{g}"] = n_gt1
    P = run.P[99]
    modes = [tuple(int(x) for x in P[k].argmax(-1)) for k in range(Nq)]
    out["distinct_modes_g99"] = len(set(modes))
    on_front = {m for m in modes if m in front_region}
    out["modes_on_front_g99"] = len(on_front)
    out["mode_regions_g99"] = len({front_region[m] for m in on_front})
    if Nd < Nq:
        fr, hm = [], []
        for d in range(Nd):
            grp = np.flatnonzero(dmap == d)
            fr.append((len({modes[k] for k in grp}) - 1) / (len(grp) - 1))
            hm += [np.mean(np.array(modes[a]) != np.array(modes[b])) for i, a in enumerate(grp) for b in grp[i + 1:]]
        out["within_modes_frac_g99"] = float(np.mean(fr))
        out["within_hamming_g99"] = float(np.mean(hm))
    # target redundancy between distinct directions; within-direction identity (verification)
    helper = A.helper_for(run)
    ang = NQ.angles(D)
    nn = [int(np.argsort(ang[d])[1]) for d in range(Nd)]
    jb, jn, jw = [], [], []
    for g in run.gens:
        E = dir_elites(run, helper, g)
        J = lambda a, b: len(E[a] & E[b]) / len(E[a] | E[b])  # noqa: E731
        jb.append(np.mean([J(a, b) for a in range(Nd) for b in range(a + 1, Nd)]))
        jn.append(np.mean([J(d, nn[d]) for d in range(Nd)]))
        if Nd < Nq:
            Ei = A.direction_elites(run, helper, g)
            jw.append(np.mean([np.array_equal(Ei[a], Ei[b]) for a in range(Nq) for b in range(a + 1, Nq)
                               if dmap[a] == dmap[b]]))
    out["elite_jaccard_between_mean"] = float(np.mean(jb))
    out["elite_jaccard_nn_dir"] = float(np.mean(jn))
    if jw:
        out["elite_jaccard_within"] = float(np.mean(jw))
    return out


def quality(t, ref):
    rec = {}
    F = X2.to_min(t["objectives"], t["objective_senses"])
    for u in U_LIST:
        r, Fb, ok = first_distinct(t["row"], F, n_distinct=u)
        rec[f"reached_{u}"] = int(ok)
        rec[f"requests_to_{u}"] = requests_to_reach(t["row"], u) or ""
        if ok:
            rec[f"igd_plus_{u}"] = I.igd_plus_to_front(Fb, ref)
            rec[f"hv_ratio_{u}"] = I.hv_ratio(Fb, ref)
            rec[f"front_found_{u}"] = I.exact_front_found(r, Fb, ref)
        if u == 1000 and ok:
            rr = region_recall(r, ref)
            rec["recall_acc_axis_1000"] = rr["region_found"][0] / rr["region_front_sizes"][0]
            rec["regions_uncovered_1000"] = rr["regions_uncovered"]
    r, Fb, _ = first_distinct(t["row"], F, n_requests=2000)
    rec["igd_plus_sol2000"] = I.igd_plus_to_front(Fb, ref)
    rec["hv_ratio_sol2000"] = I.hv_ratio(Fb, ref)
    rec["front_found_sol2000"] = I.exact_front_found(r, Fb, ref)
    return rec


def per_seed(mx):
    rows = []
    seeds = X2.seeds(mx["seeds"])
    for inst, proto in mx["instances"].items():
        ctx = protocol_context(proto)
        ctx["L"] = ctx["G"].shape[1]
        ref = ctx["ref"]
        regions = front_regions(ref)
        front_region = {tuple(int(x) for x in gnt): int(r) for gnt, r in zip(ctx["front_G"], regions)}
        top = {}
        q5 = os.path.join(RUNS, "stage2", proto, mx["configs"]["Q5R4"]["variant"], "seed_001", "run_meta.json")
        with open(q5) as f:
            fixed5 = np.asarray(json.load(f)["effective_parameters"]["reference_directions"], float)
        for code, (vdir, base, neutral, has_pmf) in cells(mx).items():
            last = {}
            for seed in seeds:
                d = os.path.join(RUNS, base, proto, vdir, f"seed_{seed:03d}")
                with np.load(os.path.join(d, "eval_trace.npz")) as z:
                    t = {k: z[k] for k in z.files}
                with open(os.path.join(d, "run_meta.json")) as f:
                    meta = json.load(f)
                if bool(meta.get("neutral_objectives")) != neutral or meta["status"] != "ok":
                    raise RuntimeError(f"unexpected run state in {d}")
                req = len(t["row"])
                rec = {"instance": inst, "code": code, "variant": vdir, "seed": seed, "requests_total": req,
                       "distinct_total": int(len(np.unique(t["row"]))), "wall_time_s": meta.get("wall_time_s")}
                rec["duplicate_fraction"] = 1 - rec["distinct_total"] / req
                if not neutral:
                    rec.update(quality(t, ref))
                if has_pmf:
                    run = A.load_run(d)
                    eff = run.eff
                    nd = eff.get("ref_dir_count") or eff["num_quantum_ind"]
                    if (len(run.gens) != 99 or eff["num_quantum_ind"] * eff["repetition"] != 20
                            or eff["individual_to_direction"] != [i % nd for i in range(eff["num_quantum_ind"])]):
                        raise RuntimeError(f"unexpected configuration in {d}")
                    rec["Nq"], rec["R"] = eff["num_quantum_ind"], eff["repetition"]
                    for lam in list(np.asarray(eff["reference_directions"], float)) + list(fixed5):
                        key = tuple(np.round(lam, 12))
                        if key not in top:
                            top[key] = ctx["G"][top_rows(ctx, lam)]
                    m, _ = X2.pmf_metrics(d, ctx, neutral)
                    rec.update(m)
                    rec.update(structure(run, ctx, fixed5, top, regions, front_region))
                    last[seed] = (run.P, np.asarray(eff["individual_to_direction"], int),
                                  np.round(np.asarray(eff["reference_directions"], float), 12))
                rows.append(rec)
            if last:    # cross-seed reference: same direction, seed s vs s + 1 (cyclic)
                for i, s in enumerate(seeds):
                    s2 = seeds[(i + 1) % len(seeds)]
                    (Pa, ma, Da), (Pb, mb, Db) = last[s], last[s2]
                    if not np.array_equal(Da, Db):
                        raise RuntimeError("directions differ between seeds of the same cell")
                    rec = next(r for r in rows if r["instance"] == inst and r["code"] == code and r["seed"] == s)
                    for g in GENS:
                        v = [mean_jsd(Pa[g][a], Pb[g][b]) for a in range(len(ma)) for b in range(len(mb))
                             if ma[a] == mb[b]]
                        rec[f"jsd_cross_seed_dir_g{g}"] = float(np.mean(v))
                        if f"jsd_within_dir_g{g}" in rec:
                            rec[f"rep_ratio_g{g}"] = rec[f"jsd_within_dir_g{g}"] / rec[f"jsd_cross_seed_dir_g{g}"]
            print(inst, code, "done", flush=True)
    return rows


KEYS = (NQ.KEYS + [f"{m}_g{g}" for g in GENS for m in (
    "jsd_within_dir", "jsd_between_dir", "jsd_cross_seed_dir", "rep_ratio", "spec5_log_ratio")]
    + ["within_modes_frac_g99", "within_hamming_g99", "modes_on_front_g99", "mode_regions_g99",
       "elite_jaccard_between_mean", "elite_jaccard_nn_dir", "elite_jaccard_within", "Nd"])
KEYS = list(dict.fromkeys(k for k in KEYS if k not in ("elite_jaccard_mean", "elite_jaccard_nn")))


def summary(rows, mx):
    out = []
    for inst in mx["instances"]:
        for code in cells(mx):
            sub = [r for r in rows if r["instance"] == inst and r["code"] == code]
            rec = {"instance": inst, "code": code}
            for k in KEYS:
                v = [r[k] for r in sub if r.get(k) not in (None, "")]
                if v:
                    rec[f"{k}_n"] = len(v)
                    rec[f"{k}_median"] = float(np.median(v))
                    q1, q3 = np.percentile(v, [25, 75])
                    rec[f"{k}_iqr"] = float(q3 - q1)
            out.append(rec)
    return out


def boot_ci_median(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    med = np.median(x[rng.integers(0, len(x), size=(n, len(x)))], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def paired(rows, mx):
    out = []
    for fam, spec in mx["paired"].items():
        block = []
        for inst in mx["instances"]:
            for code in spec["cells"]:
                sub = sorted((r for r in rows if r["instance"] == inst and r["code"] == code), key=lambda r: r["seed"])
                a = np.array([r[spec["a"]] for r in sub], float)
                b = np.array([r[spec["b"]] for r in sub], float)
                p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
                rec = {"family": fam, "instance": inst, "cell": code, "a": spec["a"], "b": spec["b"],
                       "median_a": float(np.median(a)), "median_b": float(np.median(b)),
                       "median_ratio_a_over_b": float(np.median(a / b)), "a_lt_b_seeds": int(np.sum(a < b)),
                       "p": float(p)}
                block.append(rec)
                out.append(rec)
        for r, q in zip(block, X2.holm([r["p"] for r in block])):
            r["p_holm"], r["significant_0.05"] = float(q), bool(q < 0.05)
    return out


def gate(rows, sm, con, pr, mx):
    insts = list(mx["instances"])

    def s(inst, code, key):
        return next((r.get(key) for r in sm if r["instance"] == inst and r["code"] == code), None)

    def find(fam, pair, metric, inst, u=""):
        for c in con:
            if (c["family"], c["pair"], c["metric"], c["instance"], c["U"]) == (fam, pair, metric, inst, u):
                return c if c.get("status") == "tested" else None

    def sig(c, better=True):
        return bool(c and c["significant_0.05"] and ((c["a12_a_better"] > 0.5) == better))

    def fam_of(metric, prefix):
        if prefix == "F4":
            if metric in ("igd_plus", "front_found"):
                return "F4_nd_quality"
            return "F4_nd_bsol" if metric == "igd_plus_sol2000" else "F4_nd_coverage"
        return "F4b_quality" if metric in ("igd_plus", "front_found") else "F4b_other"

    def equivalent(c):
        return bool(c and abs(c["median_b"]) > 0 and c["ci_lo"] >= -0.1 * abs(c["median_b"])
                    and c["ci_hi"] <= 0.1 * abs(c["median_b"]))

    def effects(pair, prefix):
        res = {}
        for m, u in PRIMARY:
            key = f"{m}_{u}" if u else m
            cs = {i: find(fam_of(m, prefix), pair, m, i, u) for i in insts}
            better = [i for i in insts if sig(cs[i])]
            worse = [i for i in insts if sig(cs[i], better=False)]
            signs = {np.sign(cs[i]["median_a"] - cs[i]["median_b"]) for i in insts if cs[i]}
            res[key] = {"better_in": better, "worse_in": worse, "coherent_sign": len(signs) == 1,
                        "ratio_medians": {i: cs[i]["ratio_medians"] if cs[i] else None for i in insts},
                        "equivalent_10pct": {i: equivalent(cs[i]) for i in insts}}
        return res

    out = {}
    # R: replication within direction
    R = {}
    for code in ("D5", "D10", "D5n", "D10n"):
        lab = {}
        for i in insts:
            v = [r["rep_ratio_g99"] for r in rows if r["instance"] == i and r["code"] == code]
            lo, hi = boot_ci_median(v)
            w = next(p for p in pr if p["family"] == "W_within_vs_cross" and p["instance"] == i and p["cell"] == code)
            med = float(np.median(v))
            within_lower = w["significant_0.05"] and w["median_a"] < w["median_b"]
            label = ("replicate" if med <= 0.5 and within_lower else "independent" if lo >= 0.8 else "partial")
            lab[i] = {"rep_ratio_median": med, "ci": [lo, hi], "within_lt_cross_holm": within_lower,
                      "label": label}
        labels = {lab[i]["label"] for i in insts}
        lab["overall"] = labels.pop() if len(labels) == 1 else "partial"
        R[code] = lab
    out["R_replication"] = R
    # H_dir
    hdir = {}
    for pair in ("D5:D20", "D10:D20"):
        eff = effects(pair, "F4")
        hits = {k: v for k, v in eff.items() if (v["better_in"] or v["worse_in"]) and v["coherent_sign"]}
        hdir[pair] = {"effects": eff, "significant_primary": sorted(hits),
                      "fewer_directions_help": any(v["better_in"] for v in hits.values()),
                      "fewer_directions_hurt": any(v["worse_in"] for v in hits.values())}
        hdir[pair]["mechanism_less_redundancy"] = {
            i: sig(find("F4_nd_structure", pair, "elite_jaccard_between_mean", i)) for i in insts}
    out["H_dir"] = {**hdir, "supported": any(v["significant_primary"] for v in hdir.values())}
    # F4b
    eff = effects("D5:Q5R4", "F4b")
    add = [k for k, v in eff.items() if v["better_in"] and v["coherent_sign"]]
    harm = [k for k, v in eff.items() if v["worse_in"]]
    equiv = all(eff[k]["equivalent_10pct"][i] for k in ("igd_plus_500", "igd_plus_1000") for i in insts)
    out["F4b"] = {"effects": eff, "label": ("add" if add else "harm" if harm else
                                            "equivalent" if equiv else "no_detected_effect_inconclusive"),
                  "add": add, "harm": harm}
    # learning, drift
    lk = {}
    for code in ("D5", "D10"):
        lk[code] = {}
        for i in insts:
            fm = [find("F3_learning_vs_neutral", f"{code}:{code}n", m, i)
                  for m in ("front_mass_ratio_g25", "front_mass_ratio_g99")]
            k1 = all(sig(c) for c in fm) and (s(i, code, "front_mass_ratio_g99_median") or 0) > 1
            k4 = not ((s(i, code + "n", "entropy_last_median") or 1) < 0.5
                      or (s(i, code + "n", "share_rows_maxp_gt_0p8_last_median") or 0) >= 0.25)
            lk[code][i] = {"K1": k1, "K4": k4}
    out["learning_and_drift"] = lk
    # diagnosis
    r5 = R["D5"]["overall"]
    rep = r5 == "replicate" or (r5 == "partial" and out["F4b"]["label"] != "add")
    dirs = out["H_dir"]["supported"]
    out["diagnosis"] = {"replication_supported": rep, "replication_strength": r5, "directions_supported": dirs,
                        "label": "both" if rep and dirs else "replication" if rep else
                        "directions" if dirs else "neither"}
    # configuration rule
    conf = {}
    for code in ("D5", "D10"):
        better, worse = [], []
        for m, u in (("igd_plus", 500), ("igd_plus", 1000), ("front_found", 1000)):
            cs = {i: find("F5_vs_reference", f"{code}:Q5R4", m, i, u) for i in insts}
            signs = {np.sign(cs[i]["median_a"] - cs[i]["median_b"]) for i in insts if cs[i]}
            if any(sig(cs[i]) for i in insts) and len(signs) == 1:
                better.append(f"{m}_{u}")
            worse += [f"{m}_{u}@{i}" for i in insts if sig(cs[i], better=False)]
        ok = bool(better) and not worse and all(lk[code][i]["K1"] and lk[code][i]["K4"] for i in insts)
        conf[code] = {"better_than_Q5R4": better, "worse_than_Q5R4": worse, "replaces_Q5R4": ok}
    out["configuration"] = conf
    return out


def main():
    with open(MATRIX) as f:
        mx = yaml.safe_load(f)
    os.makedirs(OUT, exist_ok=True)
    rows = per_seed(mx)
    X2.write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    sm = summary(rows, mx)
    X2.write_csv(os.path.join(OUT, "summary.csv"), sm)
    con = X2.contrasts(rows, {"instances": mx["instances"], "contrasts": mx["contrasts"]})
    X2.write_csv(os.path.join(OUT, "contrasts.csv"), con)
    pr = paired(rows, mx)
    X2.write_csv(os.path.join(OUT, "paired.csv"), pr)
    g = gate(rows, sm, con, pr, mx)
    dump = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731
    with open(os.path.join(OUT, "gate.json"), "w") as f:
        json.dump(g, f, indent=1, default=dump)
    print(json.dumps({k: g[k] for k in ("R_replication", "F4b", "diagnosis", "configuration")}, indent=1,
                     default=dump))
    print(f"{len(rows)} runs; {sum(c['status'] == 'tested' for c in con)} tested contrasts")


if __name__ == "__main__":
    main()
