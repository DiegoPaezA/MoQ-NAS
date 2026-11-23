"""Quality of the N4 labels (F1 validation accuracy of the catalog) and cost-model recalibration. Reads the backed-up
campaign directory (results/<job>/<attempt>/result.json) and the campaign matrix; writes data/factory/analysis/<name>.json.
Validation split only: the official test split is never involved.

    python scripts/factory/nss_n4_analysis.py --results data/factory/vast/instance_<id> --matrix data/factory/queue/n4_catalog_c10_matrix.json
"""
import argparse
import glob
import json
import os
import statistics as st

from _common import ROOT


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float("nan")


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def load(results_dir):
    out = {}
    for f in glob.glob(os.path.join(results_dir, "results", "*", "*", "result.json")):
        r = json.load(open(f))
        out[r["job_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    mat = json.load(open(a.matrix))
    R = load(a.results)
    meta = {j["job_id"]: j for j in mat["jobs"]}
    missing = sorted(set(meta) - set(R))
    rows = []
    for jid, r in R.items():
        m = meta.get(jid, {})
        c = r["curves"]
        rows.append({"job_id": jid, "arch_id": r["contract"]["arch_id"], "role": m.get("role"), "batch": m.get("batch"),
                     "acc": r["metrics"]["val_accuracy"], "flops": r["static"]["flops"], "params": r["static"]["params"],
                     "wall_s": r["cost"]["wall_s"], "usd": r["cost"]["attributable_usd"], "mem_mb": r["cost"]["gpu_mem_peak_mb"],
                     "epoch_s": st.median(c["epoch_time_s"][1:]), "data_s": st.median(c["data_time_s"][1:]),
                     "loader": r["env"].get("loader"), "resumed": bool(r["cost"].get("resumed")), "instance": r["env"].get("instance_id"),
                     "val_curve": c["val_accuracy"]})
    acc = [r["acc"] for r in rows]
    scale = 100 if max(acc) <= 1 else 1                      # accuracy is stored as a fraction or in percent
    accp = [x * scale for x in acc]
    res = {"campaign": mat["campaign"], "protocol_id": mat["protocol_id"], "split_id": mat["split_id"], "n_expected": len(meta),
           "n_results": len(rows), "missing_jobs": missing, "unexpected_jobs": sorted(set(R) - set(meta)),
           "duplicate_arch_ids": len(rows) - len({r["arch_id"] for r in rows}),
           "acc": {"min": min(accp), "p05": q(accp, 0.05), "median": st.median(accp), "p95": q(accp, 0.95), "max": max(accp),
                   "mean": st.mean(accp), "sd": st.stdev(accp) if len(accp) > 1 else 0.0},
           "degenerate_below_20pct": sum(x < 20 for x in accp), "resumed_jobs": sum(r["resumed"] for r in rows),
           "loaders": sorted({str(r["loader"]) for r in rows}), "instances": sorted({str(r["instance"]) for r in rows}),
           "spearman_acc_vs_flops": spearman(accp, [r["flops"] for r in rows]),
           "spearman_acc_vs_params": spearman(accp, [r["params"] for r in rows]),
           "spearman_wall_vs_flops": spearman([r["wall_s"] for r in rows], [r["flops"] for r in rows]),
           "ties_in_accuracy": len(accp) - len(set(accp)),
           "time": {"wall_total_s": sum(r["wall_s"] for r in rows), "wall_median_s": st.median(r["wall_s"] for r in rows),
                    "wall_p90_s": q([r["wall_s"] for r in rows], 0.90), "wall_max_s": max(r["wall_s"] for r in rows),
                    "epoch_mean_s": st.mean(r["epoch_s"] for r in rows), "data_share": st.mean(r["data_s"] for r in rows) / st.mean(r["epoch_s"] for r in rows)},
           "cost": {"attributable_usd": sum(r["usd"] for r in rows), "mem_mb_max": max(r["mem_mb"] for r in rows)}, "by_group": {}}
    for key in ("role", "batch"):
        for g in sorted({str(r[key]) for r in rows}):
            xs = [r["acc"] * scale for r in rows if str(r[key]) == g]
            res["by_group"][f"{key}={g}"] = {"n": len(xs), "mean": st.mean(xs), "sd": st.stdev(xs) if len(xs) > 1 else 0.0}
    # cost-model recalibration with the measured catalog mix (F1 jobs; F2-F4 scaled by the number of training images)
    from nss_cost_model import load_results, measured_model_v3
    jobs = load_results(a.results)
    res["cost_model_v4"] = measured_model_v3(jobs, 0.4289, 0.20, a.results)
    name = a.name or mat["campaign"]
    out = os.path.join(ROOT, "data", "factory", "analysis", f"{name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res["rows"] = rows
    json.dump(res, open(out, "w"), indent=1)
    print(f"{res['n_results']}/{res['n_expected']} results; missing {len(missing)}; acc {res['acc']['min']:.1f}..{res['acc']['max']:.1f} (median {res['acc']['median']:.1f}); degenerate {res['degenerate_below_20pct']}; resumed {res['resumed_jobs']}")
    print(f"rho acc~flops {res['spearman_acc_vs_flops']:.2f}, acc~params {res['spearman_acc_vs_params']:.2f}; wall total {res['time']['wall_total_s']:.0f} s; cost {res['cost']['attributable_usd']:.3f} USD; loaders {res['loaders']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
