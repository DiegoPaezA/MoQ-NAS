"""Stage X2: analysis of the PMF step / frequency variants (no crossover).

    python scripts/benchmarks/x2_learning_rate.py

Reads benchmark_configs/matrices/x2_learning_rate.yaml (frozen) and the traces and PMF histories of
reused (stage 2, x1) and new (x2) runs. Never writes into a run directory. Outputs in
data/benchmarks/runs/x2/_analysis/: per_seed.csv, summary.csv, contrasts.csv, pmf_curves.csv.
"""
import csv
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.diagnostics import a12, bootstrap_ci_median_diff, holm  # noqa: E402
from pmf_historical_audit import pmf_dynamics, protocol_context  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
OUT = os.path.join(RUNS, "x2", "_analysis")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "x2_learning_rate.yaml")
SOURCE = {"reused stage2": os.path.join(RUNS, "stage2"), "reused x1": os.path.join(RUNS, "x1"),
          "new": os.path.join(RUNS, "x2")}
U_LIST = (100, 250, 500, 1000)
FM_GENS = (10, 25, 50, 99)
LOWER_IS_BETTER = {"igd_plus": True, "hv_ratio": False, "front_found": False, "entropy_last": False,
                   "share_rows_maxp_gt_0p8_last": True, "distinct_total": False}


def load_matrix():
    with open(MATRIX) as f:
        return yaml.safe_load(f)


def seeds(spec):
    a, b = str(spec).split("-")
    return list(range(int(a), int(b) + 1))


def to_min(objs, senses):
    F = np.asarray(objs, float).copy()
    for j, s in enumerate(senses):
        if str(s) == "max":
            F[:, j] = -F[:, j]
    return F


def cells(mx):
    out = []
    for group, neutral in (("arms", False), ("controls", False), ("neutral", True)):
        for code, spec in mx[group].items():
            out.append((code, spec["variant"] + ("__neutral" if neutral else ""), SOURCE[spec["source"]],
                        neutral, spec["variant"].startswith("moqnas") and spec["variant"] != "moqnas_frozen_noxover"))
    return out


def pmf_metrics(d, ctx, neutral):
    run = A.load_run(d)
    eff = run.eff
    Nq = eff["num_quantum_ind"]
    P0 = A.previous_pmf(run, run.gens[0])
    seq = [P0] + [run.P[g] for g in run.gens]
    for P in seq:
        if not (np.all(np.isfinite(P)) and np.allclose(P.sum(-1), 1.0, atol=1e-9)):
            raise RuntimeError(f"invalid PMF in {d}")
    out = pmf_dynamics(seq, P0)
    gens_all = [0] + list(run.gens)
    uni = len(ctx["front_G"]) / ctx["F"] ** ctx["L"]
    fm = np.array([np.mean([A.set_mass(P[k], ctx["front_G"]) for k in range(Nq)]) / uni for P in seq])
    for g in FM_GENS:
        if g in gens_all:
            out[f"front_mass_ratio_g{g}"] = float(fm[gens_all.index(g)])
    out["front_mass_ratio_last"] = float(fm[-1])
    gain = fm[-1] - fm[0]
    out["gen_half_front_mass_gain"] = (int(gens_all[int(np.argmax(fm - fm[0] >= gain / 2))]) if gain > 0 else -1)
    for thr in (2, 5):
        hit = np.nonzero(fm >= thr)[0]
        out[f"gen_front_mass_ge_{thr}x"] = int(gens_all[hit[0]]) if len(hit) else ""
    tv = np.array([0.5 * np.abs(b - a).sum(-1).mean() for a, b in zip(seq, seq[1:])])
    out["tv_step_mean"] = float(tv.mean())
    out["tv_step_first10"] = float(tv[:10].mean())
    out["share_rows_at_cap_last"] = float(np.mean(seq[-1].max(-1) >= 0.9 - 1e-9))
    curve = {"fm": fm.tolist(), "entropy": [float((A.entropy_rows(P) / np.log(ctx["F"])).mean()) for P in seq]}
    return out, curve


def per_seed(mx):
    rows, curves, ctxs = [], [], {}
    for inst, proto in mx["instances"].items():
        ctx = ctxs.setdefault(proto, protocol_context(proto))
        ref = ctx["ref"]
        for code, vdir, base, neutral, has_pmf in cells(mx):
            for seed in seeds(mx["seeds"]):
                d = os.path.join(base, proto, vdir, f"seed_{seed:03d}")
                with np.load(os.path.join(d, "eval_trace.npz")) as z:
                    t = {k: z[k] for k in z.files}
                with open(os.path.join(d, "run_meta.json")) as f:
                    meta = json.load(f)
                if bool(meta.get("neutral_objectives")) != neutral or meta["status"] != "ok":
                    raise RuntimeError(f"unexpected run state in {d}")
                rec = {"instance": inst, "code": code, "variant": vdir, "seed": seed,
                       "requests_total": len(t["row"]), "distinct_total": int(len(np.unique(t["row"])))}
                rec["duplicate_fraction"] = 1 - rec["distinct_total"] / rec["requests_total"]
                if not neutral:
                    F = to_min(t["objectives"], t["objective_senses"])
                    for u in U_LIST:
                        r, Fb, ok = first_distinct(t["row"], F, n_distinct=u)
                        rec[f"reached_{u}"] = int(ok)
                        rec[f"requests_to_{u}"] = requests_to_reach(t["row"], u) or ""
                        if ok:
                            rec[f"igd_plus_{u}"] = I.igd_plus_to_front(Fb, ref)
                            rec[f"hv_ratio_{u}"] = I.hv_ratio(Fb, ref)
                            rec[f"front_found_{u}"] = I.exact_front_found(r, Fb, ref)
                    r, Fb, _ = first_distinct(t["row"], F, n_requests=2000)
                    rec["igd_plus_sol2000"] = I.igd_plus_to_front(Fb, ref)
                    rec["hv_ratio_sol2000"] = I.hv_ratio(Fb, ref)
                    rec["front_found_sol2000"] = I.exact_front_found(r, Fb, ref)
                if has_pmf:
                    m, curve = pmf_metrics(d, ctx, neutral)
                    rec.update(m)
                    curves.append({"instance": inst, "code": code, "seed": seed, **curve})
                rows.append(rec)
    return rows, curves


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def vals(rows, inst, code, metric):
    return [r.get(metric) for r in rows if r["instance"] == inst and r["code"] == code]


SUMMARY_KEYS = ([f"{m}_{u}" for m in ("igd_plus", "hv_ratio", "front_found") for u in U_LIST]
                + ["igd_plus_sol2000", "hv_ratio_sol2000", "front_found_sol2000", "distinct_total",
                   "duplicate_fraction", "requests_to_500", "requests_to_1000"]
                + [f"front_mass_ratio_g{g}" for g in FM_GENS]
                + ["gen_half_front_mass_gain", "gen_front_mass_ge_2x", "gen_front_mass_ge_5x", "tv_step_mean",
                   "tv_step_first10", "entropy_last", "share_rows_maxp_gt_0p8_last", "share_rows_at_cap_last",
                   "argmax_flips_per_row", "jsd_between_individuals_last"])


def summary(rows, mx):
    out = []
    for inst in mx["instances"]:
        for code in dict.fromkeys(r["code"] for r in rows):
            sub = [r for r in rows if r["instance"] == inst and r["code"] == code]
            rec = {"instance": inst, "code": code, "variant": sub[0]["variant"]}
            for k in SUMMARY_KEYS:
                v = [r[k] for r in sub if r.get(k) not in (None, "")]
                if not v:
                    continue
                rec[f"{k}_n"] = len(v)
                rec[f"{k}_median"] = float(np.median(v))
                q1, q3 = np.percentile(v, [25, 75])
                rec[f"{k}_iqr"] = float(q3 - q1)
            out.append(rec)
    return out


def contrasts(rows, mx):
    from scipy.stats import mannwhitneyu
    out = []
    for fam, spec in mx["contrasts"].items():
        metrics = spec.get("metrics", ["igd_plus", "hv_ratio", "front_found"])
        budgets = spec.get("at", [None])
        for metric in metrics:
            block = []
            for inst in mx["instances"]:
                for u in budgets:
                    key = metric if u is None else f"{metric}_{u}"
                    for pair in spec["pairs"]:
                        a, b = pair.split(":")
                        x, y = vals(rows, inst, a, key), vals(rows, inst, b, key)
                        rec = {"family": fam, "metric": metric, "instance": inst, "U": u or "", "pair": pair}
                        if not x or not y or any(v in (None, "") for v in x + y):
                            rec["status"] = "not reached"
                            out.append(rec)
                            continue
                        x, y = np.asarray(x, float), np.asarray(y, float)
                        p = mannwhitneyu(x, y, alternative="two-sided").pvalue if not (
                            np.all(x == x[0]) and np.all(y == x[0])) else 1.0
                        lo, hi = bootstrap_ci_median_diff(x, y)
                        better = a12(-x, -y) if LOWER_IS_BETTER[metric] else a12(x, y)
                        rec.update(status="tested", median_a=float(np.median(x)), median_b=float(np.median(y)),
                                   ratio_medians=float(np.median(x) / np.median(y)) if np.median(y) else "",
                                   ci_lo=lo, ci_hi=hi, a12_a_better=better, p=float(p))
                        block.append(rec)
                        out.append(rec)
            if block:
                for r, q in zip(block, holm([r["p"] for r in block])):
                    r["p_holm"] = float(q)
                    r["significant_0.05"] = bool(q < 0.05)
    return out


def main():
    mx = load_matrix()
    os.makedirs(OUT, exist_ok=True)
    rows, curves = per_seed(mx)
    write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    write_csv(os.path.join(OUT, "summary.csv"), summary(rows, mx))
    con = contrasts(rows, mx)
    write_csv(os.path.join(OUT, "contrasts.csv"), con)
    with open(os.path.join(OUT, "pmf_curves.json"), "w") as f:
        json.dump(curves, f)
    print(f"{len(rows)} runs; {sum(c['status'] == 'tested' for c in con)} tested contrasts; "
          f"{sum(c['status'] != 'tested' for c in con)} not reached")


if __name__ == "__main__":
    main()
