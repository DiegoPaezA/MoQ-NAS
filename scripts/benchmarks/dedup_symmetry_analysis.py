"""Symmetry test: analysis of the real confirmation runs (frozen section `confirmation` of the matrix).

    python scripts/benchmarks/dedup_symmetry_analysis.py

Reads benchmark_configs/matrices/dedup_symmetry.yaml and the traces / PMF histories / dedup stats of the new
runs (data/benchmarks/runs/symmetry) and the reused ones (stage 2, X1, X2). Never writes into a run directory.
Outputs in data/benchmarks/runs/symmetry/_analysis/: per_seed.csv, summary.csv, contrasts.csv, gate.json.
Statistics and indicators are those of X2 (scripts/benchmarks/x2_learning_rate.py).
"""
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import x2_learning_rate as X2  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from pmf_historical_audit import protocol_context  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
OUT = os.path.join(RUNS, "symmetry", "_analysis")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "dedup_symmetry.yaml")
X2.LOWER_IS_BETTER["igd_plus_sol2000"] = True

# code -> (run directory name, base directory, neutral, has PMF)
CELLS = {
    "E3c1D": ("moqnas_topk_directed_noxover_dedup", "symmetry", False, True),
    "E3c4D": ("moqnas_topk_directed_noxover_c4_dedup", "symmetry", False, True),
    "E0D": ("moqnas_frozen_noxover_dedup", "symmetry", False, False),
    "L1": ("moqnas_topk_directed_noxover", "stage2", False, True),
    "L4": ("moqnas_topk_directed_noxover_c4", "x2", False, True),
    "E0": ("moqnas_frozen_noxover", "stage2", False, False),
    "RS": ("random_search", "stage2", False, False),
    "N3D": ("nsga3_finite_dedup", "x1", False, False),
    "E3c1Dn": ("moqnas_topk_directed_noxover_dedup__neutral", "symmetry", True, True),
    "E3c4Dn": ("moqnas_topk_directed_noxover_c4_dedup__neutral", "symmetry", True, True),
    "L1n": ("moqnas_topk_directed_noxover__neutral", "stage2", True, True),
    "L4n": ("moqnas_topk_directed_noxover_c4__neutral", "x2", True, True),
}
U_LIST = (100, 250, 500, 1000)


def per_seed(mx):
    rows = []
    for inst, proto in mx["instances"].items():
        ctx = protocol_context(proto)
        for code, (vdir, base, neutral, has_pmf) in CELLS.items():
            for seed in X2.seeds(mx["confirmation"]["seeds"]):
                d = os.path.join(RUNS, base, proto, vdir, f"seed_{seed:03d}")
                with np.load(os.path.join(d, "eval_trace.npz")) as z:
                    t = {k: z[k] for k in z.files}
                with open(os.path.join(d, "run_meta.json")) as f:
                    meta = json.load(f)
                if bool(meta.get("neutral_objectives")) != neutral or meta["status"] != "ok":
                    raise RuntimeError(f"unexpected run state in {d}")
                req = len(t["row"])
                rec = {"instance": inst, "code": code, "variant": vdir, "seed": seed, "requests_total": req,
                       "distinct_total": int(len(np.unique(t["row"])))}
                rec["duplicate_fraction"] = 1 - rec["distinct_total"] / req
                ds = meta.get("dedup_stats")
                if ds:
                    rec.update(rejected_samples=ds.get("rejected_samples", ds.get("rejected_children")),
                               forced_duplicates=ds["forced_duplicates"],
                               forced_share=ds["forced_duplicates"] / req,
                               sampling_rounds=ds.get("sampling_rounds", ds.get("mating_rounds")),
                               resampling_cost=ds.get("candidate_samples", ds.get("candidate_children")) / req)
                if not neutral:
                    F = X2.to_min(t["objectives"], t["objective_senses"])
                    for u in U_LIST:
                        r, Fb, ok = first_distinct(t["row"], F, n_distinct=u)
                        rec[f"reached_{u}"] = int(ok)
                        rec[f"requests_to_{u}"] = requests_to_reach(t["row"], u) or ""
                        if ok:
                            rec[f"igd_plus_{u}"] = I.igd_plus_to_front(Fb, ctx["ref"])
                            rec[f"hv_ratio_{u}"] = I.hv_ratio(Fb, ctx["ref"])
                            rec[f"front_found_{u}"] = I.exact_front_found(r, Fb, ctx["ref"])
                    r, Fb, _ = first_distinct(t["row"], F, n_requests=2000)
                    rec["igd_plus_sol2000"] = I.igd_plus_to_front(Fb, ctx["ref"])
                    rec["hv_ratio_sol2000"] = I.hv_ratio(Fb, ctx["ref"])
                    rec["front_found_sol2000"] = I.exact_front_found(r, Fb, ctx["ref"])
                if has_pmf:
                    m, _ = X2.pmf_metrics(d, ctx, neutral)
                    rec.update(m)
                rows.append(rec)
    return rows


KEYS = ([f"{m}_{u}" for m in ("igd_plus", "hv_ratio", "front_found") for u in U_LIST]
        + ["igd_plus_sol2000", "hv_ratio_sol2000", "front_found_sol2000", "distinct_total", "duplicate_fraction",
           "reached_500", "reached_1000", "requests_to_500", "requests_to_1000", "rejected_samples", "forced_duplicates", "forced_share",
           "sampling_rounds", "resampling_cost", "front_mass_ratio_g10", "entropy_last",
           "share_rows_maxp_gt_0p8_last", "tv_step_first10", "jsd_between_individuals_last"])


def summary(rows, mx):
    out = []
    for inst in mx["instances"]:
        for code in CELLS:
            sub = [r for r in rows if r["instance"] == inst and r["code"] == code]
            rec = {"instance": inst, "code": code}
            for k in KEYS:
                v = [r[k] for r in sub if r.get(k) not in (None, "")]
                if v:
                    rec[f"{k}_n"] = len(v)
                    rec[f"{k}_median"] = float(np.median(v))
                    if k.startswith("reached_") or k == "forced_duplicates":
                        rec[f"{k}_sum"] = float(np.sum(v))
            out.append(rec)
    return out


def gate(sm, con, mx):
    insts = list(mx["instances"])

    def s(inst, code, key):
        for r in sm:
            if r["instance"] == inst and r["code"] == code:
                return r.get(key)

    def sig_better(fam, pair, metric, u, inst):
        for c in con:
            if (c["family"], c["pair"], c["metric"], c["instance"], c["U"]) == (fam, pair, metric, inst, u):
                return c.get("status") == "tested" and c["significant_0.05"] and c["a12_a_better"] > 0.5
        return False

    reach = all(s(i, "E3c4D", "reached_1000_sum") == 10 and s(i, "E3c4D", "forced_share_median") <= 0.05
                for i in insts)
    q = sum(sig_better("Q_vs_original", "E3c4D:L1", "igd_plus", 500, i)
            and sig_better("Q_vs_original", "E3c4D:L1", "igd_plus", 1000, i) for i in insts)
    p = sum(sig_better("P_learning_effect", "E3c4D:E0D", "igd_plus", 500, i) for i in insts)
    n3d_worse = []
    for i in insts:
        for c in con:
            if (c["family"], c["pair"], c["metric"], c["instance"], c["U"]) == ("G_gap_to_N3D", "E3c4D:N3D",
                                                                                "igd_plus", i, 500):
                n3d_worse.append(bool(c["significant_0.05"] and c["a12_a_better"] < 0.5))
    fix = {code: [bool((s(i, code, "entropy_last_median") or 1) < 0.5
                       or (s(i, code, "share_rows_maxp_gt_0p8_last_median") or 0) >= 0.25) for i in insts]
           for code in ("E3c1Dn", "E3c4Dn", "L1n", "L4n")}
    return {"C_reach": reach, "C_quality_vs_L1_instances": q, "C_learning_vs_E0D_instances": p,
            "C_confirm": bool(reach and q >= 2 and p >= 2),
            "E3c4D_significantly_worse_than_N3D_at_U500": n3d_worse,
            "symmetric_explained": not any(n3d_worse), "neutral_fixation": fix}


def main():
    with open(MATRIX) as f:
        mx = yaml.safe_load(f)
    os.makedirs(OUT, exist_ok=True)
    rows = per_seed(mx)
    X2.write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    sm = summary(rows, mx)
    X2.write_csv(os.path.join(OUT, "summary.csv"), sm)
    con = X2.contrasts(rows, {"instances": mx["instances"], "contrasts": mx["confirmation"]["contrasts"]})
    X2.write_csv(os.path.join(OUT, "contrasts.csv"), con)
    g = gate(sm, con, mx)
    with open(os.path.join(OUT, "gate.json"), "w") as f:
        json.dump(g, f, indent=1)
    print(json.dumps(g, indent=1))
    print(f"{len(rows)} runs; {sum(c['status'] == 'tested' for c in con)} tested contrasts")


if __name__ == "__main__":
    main()
