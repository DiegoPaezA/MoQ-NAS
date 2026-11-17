"""Stage 3A.3: analysis of Nq x R (Q5R4 / Q10R2 / Q20R1; N = 20, Nd = Nq, G0, no crossover).

    python scripts/benchmarks/stage3_nq_analysis.py

Reads benchmark_configs/matrices/stage3_nq.yaml (frozen) and the traces / PMF histories of the new runs
(data/benchmarks/runs/stage3_nq) and of the reused ones (stage 2, X1). Never writes into a run directory.
Outputs in data/benchmarks/runs/stage3_nq/_analysis/: per_seed.csv, summary.csv, contrasts.csv, gate.json.
Quality, learning and drift indicators and the statistics are those of X2 (scripts/benchmarks/x2_learning_rate.py);
the exact front, the regions and the offline normalisation are used only here, never by the search.
"""
import json
import os
import sys

import numpy as np
import yaml
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import x2_learning_rate as X2  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.diagnostics import front_regions, jsd, region_recall  # noqa: E402
from pmf_historical_audit import protocol_context, top_rows  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
OUT = os.path.join(RUNS, "stage3_nq", "_analysis")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stage3_nq.yaml")
SOURCE = {"reused stage2": "stage2", "reused x1": "x1", "new": "stage3_nq"}
U_LIST = (250, 500, 1000)
SPEC_GENS = (25, 99)
X2.LOWER_IS_BETTER.update({
    "igd_plus_sol2000": True, "recall_acc_axis_1000": False, "regions_uncovered_1000": True,
    "duplicate_fraction": True, "requests_to_1000": True, "front_mass_ratio_g25": False,
    "front_mass_ratio_g99": False, "regions_mass_gt1_g25": False, "regions_mass_gt1_g99": False,
    "distinct_modes_g99": False, "jsd_between_individuals_last": False, "spec_log_ratio_g99": False,
    "dir_jsd_corr_g99": False, "elite_jaccard_mean": True})


def cells(mx):
    out = {}
    for group, neutral in (("configs", False), ("controls", False), ("neutral", True)):
        for code, spec in mx[group].items():
            v = spec["variant"]
            out[code] = (v + ("__neutral" if neutral else ""), SOURCE[spec["source"]], neutral,
                         v.startswith("moqnas") and v != "moqnas_frozen_noxover")
    return out


def angles(D):
    Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    return np.arccos(np.clip(Dn @ Dn.T, -1.0, 1.0))


def structure_metrics(d, ctx, top_sets, regions):
    """Multimodality, specialisation and target redundancy of one MOQNAS run."""
    run = A.load_run(d)
    Nq = run.eff["num_quantum_ind"]
    D = np.asarray(run.eff["reference_directions"], float)
    dmap = np.asarray(run.eff["individual_to_direction"], int)
    ang = angles(D)
    uni = 1.0 / ctx["F"] ** ctx["L"]
    out = {}
    for g in SPEC_GENS:
        P = run.P[g]
        # mixture mass per fixed region of the exact front, relative to the uniform mass
        n_gt1 = 0
        for r in np.unique(regions):
            Gr = ctx["front_G"][regions == r]
            mix = np.mean([A.set_mass(P[k], Gr) for k in range(Nq)])
            n_gt1 += int(mix > len(Gr) * uni)
        out[f"regions_mass_gt1_g{g}"] = n_gt1
        # own vs alien direction mass (T_d = top 0.5 % of the table by offline g . lambda_d)
        Ts = [top_sets[tuple(np.round(lam, 12))] for lam in D]
        Mkd = np.array([[A.set_mass(P[k], T) for T in Ts] for k in range(Nq)])
        lr = [np.log(Mkd[k, dmap[k]] / np.mean([Mkd[k, j] for j in range(len(D)) if j != dmap[k]]))
              for k in range(Nq)]
        out[f"spec_log_ratio_g{g}"] = float(np.mean(lr))
        # do PMF differences follow direction differences?
        pj, pa = [], []
        for a in range(Nq):
            for b in range(a + 1, Nq):
                pj.append(np.mean([jsd(P[a, l], P[b, l]) for l in range(P.shape[1])]))
                pa.append(ang[dmap[a], dmap[b]])
        rho = spearmanr(pj, pa).correlation if len(pj) > 2 and np.ptp(pj) > 0 else 0.0
        out[f"dir_jsd_corr_g{g}"] = float(rho) if np.isfinite(rho) else 0.0
        out[f"distinct_modes_g{g}"] = int(len({tuple(P[k].argmax(-1)) for k in range(Nq)}))
    # Jaccard of the K = 5 elite sets received by different directions (what the update targets)
    helper = A.helper_for(run)
    nn = [int(np.argsort(ang[dmap[k]])[1]) for k in range(Nq)]
    jac_all, jac_nn = [], []
    for g in run.gens:
        E = [set(map(tuple, e.tolist())) for e in A.direction_elites(run, helper, g)]
        J = lambda a, b: len(E[a] & E[b]) / len(E[a] | E[b])  # noqa: E731
        jac_all.append(np.mean([J(a, b) for a in range(Nq) for b in range(a + 1, Nq)]))
        jac_nn.append(np.mean([J(k, int(np.flatnonzero(dmap == nn[k])[0])) for k in range(Nq)]))
    out["elite_jaccard_mean"] = float(np.mean(jac_all))
    out["elite_jaccard_nn"] = float(np.mean(jac_nn))
    return out


def per_seed(mx):
    rows = []
    for inst, proto in mx["instances"].items():
        ctx = protocol_context(proto)
        ref = ctx["ref"]
        regions = front_regions(ref)
        top_sets = {}
        for code, (vdir, base, neutral, has_pmf) in cells(mx).items():
            for seed in X2.seeds(mx["seeds"]):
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
                if has_pmf:
                    eff = meta["effective_parameters"]
                    if len(A.load_run(d).gens) != 99 or eff["num_quantum_ind"] * eff["repetition"] != 20:
                        raise RuntimeError(f"unexpected configuration in {d}")
                    rec["Nq"], rec["R"] = eff["num_quantum_ind"], eff["repetition"]
                    for lam in np.asarray(eff["reference_directions"], float):
                        key = tuple(np.round(lam, 12))
                        if key not in top_sets:
                            top_sets[key] = ctx["G"][top_rows(ctx, lam)]
                    m, _ = X2.pmf_metrics(d, ctx, neutral)
                    rec.update(m)
                    rec.update(structure_metrics(d, ctx, top_sets, regions))
                rows.append(rec)
            print(inst, code, "done", flush=True)
    return rows


KEYS = ([f"{m}_{u}" for m in ("igd_plus", "hv_ratio", "front_found") for u in U_LIST]
        + ["igd_plus_sol2000", "hv_ratio_sol2000", "front_found_sol2000", "recall_acc_axis_1000",
           "regions_uncovered_1000", "reached_1000", "requests_to_500", "requests_to_1000", "distinct_total",
           "duplicate_fraction", "wall_time_s", "front_mass_ratio_g10", "front_mass_ratio_g25",
           "front_mass_ratio_g50", "front_mass_ratio_g99", "gen_half_front_mass_gain", "entropy_last",
           "share_rows_maxp_gt_0p8_last", "jsd_between_individuals_last", "share_rows_argmax_stable_mid_to_last",
           "argmax_flips_per_row", "tv_step_mean"]
        + [f"{m}_g{g}" for g in SPEC_GENS for m in ("regions_mass_gt1", "spec_log_ratio", "dir_jsd_corr",
                                                   "distinct_modes")]
        + ["elite_jaccard_mean", "elite_jaccard_nn"])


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
                    if k == "reached_1000":
                        rec[f"{k}_sum"] = int(np.sum(v))
            out.append(rec)
    return out


def gate(sm, con, mx):
    insts = list(mx["instances"])

    def s(inst, code, key):
        for r in sm:
            if r["instance"] == inst and r["code"] == code:
                return r.get(key)

    def find(fam, pair, metric, inst, u=""):
        for c in con:
            if (c["family"], c["pair"], c["metric"], c["instance"], c["U"]) == (fam, pair, metric, inst, u):
                return c if c.get("status") == "tested" else None

    def sig(c, better=True):
        return bool(c and c["significant_0.05"] and ((c["a12_a_better"] > 0.5) == better))

    def not_worse(c, lower):
        if c is None:
            return False
        med_ok = c["median_a"] <= c["median_b"] if lower else c["median_a"] >= c["median_b"]
        return med_ok and not sig(c, better=False)

    out = {}
    for q in ("Q10R2", "Q20R1"):
        res = {}
        for i in insts:
            fm = [find("F3_learning_vs_neutral", f"{q}:{q}n", m, i) for m in ("front_mass_ratio_g25",
                                                                           "front_mass_ratio_g99")]
            k1 = all(sig(c) for c in fm) and (s(i, q, "front_mass_ratio_g99_median") or 0) > 1
            k2 = (not_worse(find("F1_quality", f"{q}:Q5R4", "igd_plus", i, 500), True)
                  and not_worse(find("F1_quality", f"{q}:Q5R4", "igd_plus", i, 1000), True)
                  and not_worse(find("F1_coverage", f"{q}:Q5R4", "recall_acc_axis_1000", i), False))
            prim = [("F1_quality", "igd_plus", 500), ("F1_quality", "igd_plus", 1000),
                    ("F1_quality", "front_found", 1000), ("F2_multimodality", "front_mass_ratio_g25", ""),
                    ("F2_multimodality", "front_mass_ratio_g99", ""), ("F2_multimodality", "regions_mass_gt1_g99", ""),
                    ("F1_coverage", "recall_acc_axis_1000", "")]
            k3 = [f"{m}{'_' + str(u) if u else ''}" for fam, m, u in prim if sig(find(fam, f"{q}:Q5R4", m, i, u))]
            worse = {f"{m}{'_' + str(u) if u else ''}": sig(find(fam, f"{q}:Q5R4", m, i, u), better=False)
                     for fam, m, u in (("F1_quality", "igd_plus", 500), ("F1_quality", "igd_plus", 1000),
                                       ("F1_coverage", "recall_acc_axis_1000", ""))}
            k4 = not ((s(i, q + "n", "entropy_last_median") or 1) < 0.5
                      or (s(i, q + "n", "share_rows_maxp_gt_0p8_last_median") or 0) >= 0.25)
            spec = [sig(find("F3_learning_vs_neutral", f"{q}:{q}n", m, i)) for m in ("spec_log_ratio_g99",
                                                                                   "dir_jsd_corr_g99")]
            res[i] = {"K1": k1, "K2": k2, "K3_metrics": k3, "K4": k4, "worse": worse, "spec_vs_neutral": spec}

        def coherent(metric):
            key = {"igd_plus_500": ("F1_quality", "igd_plus", 500), "igd_plus_1000": ("F1_quality", "igd_plus", 1000),
                   "front_found_1000": ("F1_quality", "front_found", 1000)}.get(metric)
            fam, m, u = key if key else (("F1_coverage" if metric.startswith("recall") else "F2_multimodality"),
                                         metric, "")
            c3, c4 = find(fam, f"{q}:Q5R4", m, "T-3", u), find(fam, f"{q}:Q5R4", m, "T-4", u)
            return bool(c3 and c4 and np.sign(c3["median_a"] - c3["median_b"]) == np.sign(c4["median_a"] - c4["median_b"]))

        for i in insts:
            res[i]["K3"] = any(coherent(m) for m in res[i]["K3_metrics"])
        full = {i: res[i]["K1"] and res[i]["K2"] and res[i]["K3"] for i in ("T-3", "T-4")}
        keep = ((full["T-3"] and full["T-4"]) or (full["T-3"] and res["T-4"]["K2"])
                or (full["T-4"] and res["T-3"]["K2"])) and res["T-3"]["K4"] and res["T-4"]["K4"]
        w = {i: res[i]["worse"] for i in ("T-3", "T-4")}
        discard = (all(w[i]["igd_plus_500"] or w[i]["igd_plus_1000"] for i in w)
                   or all(w[i]["recall_acc_axis_1000"] for i in w))
        res["decision"] = "Keep" if keep else ("Discard" if discard else "Investigate")
        n_spec = sum(all(res[i]["spec_vs_neutral"]) for i in insts)
        n_any = sum(any(res[i]["spec_vs_neutral"]) for i in insts)
        res["replication"] = ("different_direction_organised" if n_spec >= 2 else
                              "replicate" if n_any == 0 else "partial")
        out[q] = res
    q20 = out["Q20R1"]
    k1n = sum(q20[i]["K1"] for i in insts)
    out["continue_to_3A4"] = {
        "justified": q20["decision"] != "Discard" and k1n >= 2,
        "role": ("diagnostic_of_4C" if (q20["replication"] == "replicate" or not any(q20[i]["K3"] for i in insts))
                 else "configuration_search"),
        "Q20R1_K1_instances": k1n}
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
    g = gate(sm, con, mx)
    with open(os.path.join(OUT, "gate.json"), "w") as f:
        json.dump(g, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(g, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"{len(rows)} runs; {sum(c['status'] == 'tested' for c in con)} tested contrasts")


if __name__ == "__main__":
    main()
