"""Stage X1: verification and analysis of the dual budget protocol (B_sol / B_dist).

    python scripts/benchmarks/x1_dual_budget.py verify   # V1 bit-identity, V2 prefix equivalence
    python scripts/benchmarks/x1_dual_budget.py analyze  # per-seed table, summaries, contrasts

Reads benchmark_configs/matrices/x1_dual_budget.yaml (frozen) and the traces of
reused (stage 2/3) and new (x1) runs. Never writes into a run directory.
Outputs go to data/benchmarks/runs/x1/_analysis/.
"""
import csv
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.diagnostics import a12, bootstrap_ci_median_diff, holm  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
X1 = os.path.join(RUNS, "x1")
OUT = os.path.join(X1, "_analysis")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "x1_dual_budget.yaml")
SOURCE_DIR = {"reused stage2": os.path.join(RUNS, "stage2"), "reused stage3": os.path.join(RUNS, "stage3"),
              "new": X1}
LOWER_IS_BETTER = {"igd_plus": True, "hv_ratio": False, "front_found": False}


def load_matrix():
    with open(MATRIX) as f:
        return yaml.safe_load(f)


def seeds(spec):
    a, b = str(spec).split("-")
    return list(range(int(a), int(b) + 1))


def arm_spec(mx, arm, inst):
    spec = (mx["arms"].get(arm) or mx["controls"].get(arm))
    return spec[inst] if inst in spec else spec


def run_dir(base, protocol, variant, seed):
    return os.path.join(base, protocol, variant, f"seed_{seed:03d}")


def load_trace(d):
    with np.load(os.path.join(d, "eval_trace.npz")) as z:
        return {k: z[k] for k in z.files}


def to_min(objs, senses):
    F = np.asarray(objs, float).copy()
    for j, s in enumerate(senses):
        if str(s) == "max":
            F[:, j] = -F[:, j]
    return F


# ------------------------------------------------------------------ verify --

def verify():
    mx = load_matrix()
    report = {"V1": [], "V2": []}
    for inst, proto in mx["instances"].items():
        for arm in ("A1", "A2", "A5", "A6", "C1", "C2"):
            s = arm_spec(mx, arm, inst)
            hist = load_trace(run_dir(SOURCE_DIR[s["source"]], proto, s["variant"], 1))
            new = load_trace(run_dir(os.path.join(X1, "_verify_sol"), proto, s["variant"], 1))
            same = all(np.array_equal(hist[k], new[k]) for k in ("row", "objectives", "generation", "position"))
            report["V1"].append({"instance": inst, "arm": arm, "variant": s["variant"], "bit_identical": bool(same)})
        for arm in ("A1", "A2", "A3", "A4", "A5", "A6", "C1", "C2"):
            s = arm_spec(mx, arm, inst)
            full = load_trace(run_dir(SOURCE_DIR[s["source"]], proto, s["variant"], 1))
            dist_dir = run_dir(os.path.join(X1, "_verify_dist"), proto + "__dist1000_cap2000", s["variant"], 1)
            dist = load_trace(dist_dir)
            with open(os.path.join(dist_dir, "run_meta.json")) as f:
                meta = json.load(f)
            n = len(dist["row"])
            need = requests_to_reach(full["row"], 1000)
            prefix = np.array_equal(dist["row"], full["row"][:n]) and np.array_equal(
                dist["objectives"], full["objectives"][:n])
            ok = prefix and (need is None and n == len(full["row"]) or need is not None and 0 <= n - need < 20)
            report["V2"].append({"instance": inst, "arm": arm, "variant": s["variant"], "status": meta["status"],
                                 "requests": n, "requests_to_1000_in_full_run": need, "prefix_equal": bool(ok)})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "verification.json"), "w") as f:
        json.dump(report, f, indent=1)
    v1 = sum(r["bit_identical"] for r in report["V1"])
    v2 = sum(r["prefix_equal"] for r in report["V2"])
    print(f"V1 bit-identical: {v1}/{len(report['V1'])}; V2 prefix-equivalent: {v2}/{len(report['V2'])}")
    return report


# ----------------------------------------------------------------- analyze --

def cells(mx):
    """(instance, arm, protocol_dir, variant, base_dir) for every analysed cell."""
    out = []
    for inst, proto in mx["instances"].items():
        for arm in list(mx["arms"]) + list(mx["controls"]):
            s = arm_spec(mx, arm, inst)
            out.append((inst, arm, proto, s["variant"], SOURCE_DIR[s["source"]]))
        for sarm, sspec in mx["sensitivity"].items():
            s = arm_spec(mx, sspec["arm"], inst)
            out.append((inst, sarm, proto + sspec["protocol_suffix"], s["variant"], X1))
    return out


def per_seed(mx):
    tables, refs, rows = {}, {}, []
    bs = mx["budgets"]
    for inst, arm, pdir, variant, base in cells(mx):
        proto = mx["instances"][inst]
        if proto not in refs:
            with open(os.path.join(ROOT, "benchmark_configs", "protocols", proto + ".yaml")) as f:
                p = yaml.safe_load(f)
            tpath = os.path.join(ROOT, p["table"])
            tables.setdefault(tpath, BenchmarkTable.load(tpath))
            refs[proto] = I.load_reference(os.path.join(ROOT, "data", "benchmarks", "references", proto + ".json"),
                                           tables[tpath])
        ref = refs[proto]
        for seed in seeds(mx["seeds"]):
            d = run_dir(base, pdir, variant, seed)
            t = load_trace(d)
            with open(os.path.join(d, "run_meta.json")) as f:
                meta = json.load(f)
            if meta.get("neutral_objectives"):
                raise RuntimeError(f"neutral run in the X1 matrix: {d}")
            F = to_min(t["objectives"], t["objective_senses"])
            rec = {"instance": inst, "arm": arm, "variant": variant, "protocol": pdir, "seed": seed,
                   "requests_total": len(t["row"]), "distinct_total": len(np.unique(t["row"])),
                   "status": meta["status"],
                   "forced_duplicates": (meta.get("dedup_stats") or {}).get("forced_duplicates", "")}
            for cur, key, values in (("dist", "n_distinct", bs["B_dist_distinct"]),
                                     ("sol", "n_requests", bs["B_sol_requests"])):
                for b in values:
                    r, Fb, reached = first_distinct(t["row"], F, **{key: b})
                    tag = f"{cur}{b}"
                    rec[f"reached_{tag}"] = int(reached)
                    if reached:
                        rec[f"igd_plus_{tag}"] = I.igd_plus_to_front(Fb, ref)
                        rec[f"hv_ratio_{tag}"] = I.hv_ratio(Fb, ref)
                        rec[f"front_found_{tag}"] = I.exact_front_found(r, Fb, ref)
                    if cur == "dist":
                        rec[f"requests_to_{b}"] = requests_to_reach(t["row"], b) or ""
            rec["duplicate_fraction_at_2000"] = (1 - rec["distinct_total"] / rec["requests_total"]
                                                 if rec["requests_total"] == 2000 else "")
            rows.append(rec)
    return rows


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def vals(rows, inst, arm, metric):
    return [r.get(metric) for r in rows if r["instance"] == inst and r["arm"] == arm]


def summary(rows, mx):
    out = []
    metrics = ["igd_plus", "hv_ratio", "front_found"]
    tags = [f"dist{u}" for u in mx["budgets"]["B_dist_distinct"]] + [f"sol{r}" for r in mx["budgets"]["B_sol_requests"]]
    for inst in mx["instances"]:
        arms = list(dict.fromkeys(r["arm"] for r in rows if r["instance"] == inst))
        for arm in arms:
            sub = [r for r in rows if r["instance"] == inst and r["arm"] == arm]
            rec = {"instance": inst, "arm": arm, "variant": sub[0]["variant"], "protocol": sub[0]["protocol"],
                   "distinct_total_median": float(np.median([r["distinct_total"] for r in sub])),
                   "requests_total_median": float(np.median([r["requests_total"] for r in sub]))}
            for tag in tags:
                reached = sum(r[f"reached_{tag}"] for r in sub)
                rec[f"reached_{tag}"] = f"{reached}/{len(sub)}"
                for m in metrics:
                    v = [r[f"{m}_{tag}"] for r in sub if f"{m}_{tag}" in r]
                    if len(v) == len(sub):
                        q1, med, q3 = np.percentile(v, [25, 50, 75])
                        rec[f"{m}_{tag}_median"] = med
                        rec[f"{m}_{tag}_iqr"] = q3 - q1
            for u in mx["budgets"]["B_dist_distinct"]:
                v = [r[f"requests_to_{u}"] for r in sub if r[f"requests_to_{u}"] != ""]
                rec[f"requests_to_{u}_median"] = float(np.median(v)) if len(v) == len(sub) else ""
            out.append(rec)
    return out


def contrasts(rows, mx):
    from scipy.stats import mannwhitneyu
    out = []
    for fam, spec in mx["contrasts"].items():
        for metric in ("igd_plus", "hv_ratio", "front_found"):
            block = []
            for inst in spec["instances"]:
                for cur, budgets in spec["at"].items():
                    for b in budgets:
                        tag = ("dist" if cur == "B_dist" else "sol") + str(b)
                        for pair in spec["pairs"]:
                            a, c = pair.split(":")
                            x = vals(rows, inst, a, f"{metric}_{tag}")
                            y = vals(rows, inst, c, f"{metric}_{tag}")
                            rec = {"family": fam, "metric": metric, "instance": inst, "budget": tag,
                                   "pair": pair, "n_a": sum(v is not None for v in x),
                                   "n_b": sum(v is not None for v in y)}
                            if None in x or None in y or not x or not y:
                                rec.update(status="not reached")
                                out.append(rec)
                                continue
                            x, y = np.asarray(x, float), np.asarray(y, float)
                            p = mannwhitneyu(x, y, alternative="two-sided").pvalue
                            lo, hi = bootstrap_ci_median_diff(x, y)
                            better = a12(-x, -y) if LOWER_IS_BETTER[metric] else a12(x, y)
                            rec.update(status="tested", median_a=float(np.median(x)), median_b=float(np.median(y)),
                                       median_diff=float(np.median(x) - np.median(y)), ci_lo=lo, ci_hi=hi,
                                       a12_a_better=better, p=float(p))
                            block.append(rec)
                            out.append(rec)
            if block:
                adj = holm([r["p"] for r in block])
                for r, q in zip(block, adj):
                    r["p_holm"] = float(q)
                    r["significant_0.05"] = bool(q < 0.05)
    return out


def analyze():
    mx = load_matrix()
    os.makedirs(OUT, exist_ok=True)
    rows = per_seed(mx)
    write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    summ = summary(rows, mx)
    write_csv(os.path.join(OUT, "summary.csv"), summ)
    con = contrasts(rows, mx)
    write_csv(os.path.join(OUT, "contrasts.csv"), con)
    print(f"{len(rows)} runs, {len(summ)} cells, {sum(c['status'] == 'tested' for c in con)} tested contrasts, "
          f"{sum(c['status'] != 'tested' for c in con)} not reached")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    {"verify": verify, "analyze": analyze}[cmd]()
