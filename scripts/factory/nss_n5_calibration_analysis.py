"""F1 -> F2 calibration (NSS_surrogate_validation_plan.md section 5): relation between the F1 label (10 000 training images, 25
epochs; N4) and the F2 accuracy (45 000, 50 epochs) of the 60 calibration architectures. Measures fixed in the plan: Spearman,
Kendall, recovery of the top 20 %, dominance errors in (accuracy, FLOPs). Threshold (dataset_protocols F-2): rho >= 0.80; between
0.60 and 0.80 the comparison with an F1 surrogate is exploratory; below 0.60 F1 is redefined. Validation split only.

    python scripts/factory/nss_n5_calibration_analysis.py --results data/factory/vast/instance_<id> --matrix data/factory/queue/n5_calibration_f2_c10_matrix.json
"""
import argparse
import json
import math
import os
import random
import statistics as st

from _common import ROOT
from nss_n4_analysis import load, spearman


def kendall(x, y):
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i] - x[j], y[i] - y[j]
            if a * b > 0:
                c += 1
            elif a * b < 0:
                d += 1
            else:
                tx += a == 0
                ty += b == 0
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else float("nan")


def boot(f, x, y, n=2000, seed=0):
    rng = random.Random(seed)
    v = []
    for _ in range(n):
        i = [rng.randrange(len(x)) for _ in x]
        a, b = [x[k] for k in i], [y[k] for k in i]
        if len(set(a)) > 1 and len(set(b)) > 1:
            v.append(f(a, b))
    v.sort()
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v))]]


def dominance(acc_ref, acc_prox, flops):
    pairs = bad = 0
    for a in range(len(acc_ref)):
        for b in range(len(acc_ref)):
            if a != b and acc_ref[a] >= acc_ref[b] and flops[a] <= flops[b] and (acc_ref[a] > acc_ref[b] or flops[a] < flops[b]):
                pairs += 1
                bad += acc_prox[a] < acc_prox[b]
    return (bad / pairs if pairs else 0.0), pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--n4", default=os.path.join(ROOT, "data", "factory", "analysis", "n4_catalog_c10.json"))
    ap.add_argument("--cost-v3", default=os.path.join(ROOT, "data", "factory", "cost_model_v3.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "factory", "analysis", "n5_calibration_f2_c10.json"))
    a = ap.parse_args()
    mat = json.load(open(a.matrix))
    R = load(a.results)
    f1 = {r["arch_id"]: r for r in json.load(open(a.n4))["rows"]}
    meta = {j["job_id"]: j for j in mat["jobs"]}
    rows = []
    for jid, r in R.items():
        aid = r["contract"]["arch_id"]
        acc = r["metrics"]["val_accuracy"]
        c = r["curves"]
        rows.append({"arch_id": aid, "role": meta[jid]["role"], "f1": f1[aid]["acc"], "f2": acc * (100 if acc <= 1 else 1), "flops": r["static"]["flops"],
                     "params": r["static"]["params"], "wall_s": r["cost"]["wall_s"], "usd": r["cost"]["attributable_usd"],
                     "epoch_s": st.median(c["epoch_time_s"][1:]), "train_s": st.median(c["train_time_s"][1:]), "val_s": st.median(c["val_time_s"][1:]),
                     "loader": r["env"].get("loader"), "f2_curve": c["val_accuracy"]})
    x, y, fl = [r["f1"] for r in rows], [r["f2"] for r in rows], [r["flops"] for r in rows]
    n = len(rows)
    k = max(1, math.ceil(0.2 * n))
    top = lambda v: set(sorted(range(n), key=lambda i: -v[i])[:k])
    rho = spearman(x, y)
    dom, pairs = dominance(y, x, fl)
    shift = [b - a for a, b in zip(x, y)]
    per_role = {role: {"n": sum(r["role"] == role for r in rows),
                       "rho": spearman([r["f1"] for r in rows if r["role"] == role], [r["f2"] for r in rows if r["role"] == role])}
                for role in ("train", "val", "test")}
    v3 = json.load(open(a.cost_v3)) if os.path.exists(a.cost_v3) else {}
    n4_train_s = st.median(r["train_s"] for r in json.load(open(a.n4))["rows"] if "train_s" in r) if any("train_s" in r for r in json.load(open(a.n4))["rows"]) else None
    obs_epoch = st.median(r["epoch_s"] for r in rows)
    out = {"campaign": mat["campaign"], "protocol_id": mat["protocol_id"], "split_id": mat["split_id"], "n": n, "n_expected": len(meta),
           "spearman": rho, "spearman_ci95": boot(spearman, x, y), "kendall": kendall(x, y), "kendall_ci95": boot(kendall, x, y),
           "pearson_like_shift": {"mean_f2_minus_f1": st.mean(shift), "sd": st.pstdev(shift), "min": min(shift), "max": max(shift)},
           "top20_recovery": len(top(x) & top(y)) / k, "top20_k": k, "dominance_error": dom, "dominance_pairs": pairs,
           "by_role": per_role, "f1_range": [min(x), max(x)], "f2_range": [min(y), max(y)],
           "verdict": "adequate (rho >= 0.80)" if rho >= 0.80 else ("exploratory (0.60 <= rho < 0.80)" if rho >= 0.60 else "F1 must be redefined (rho < 0.60)"),
           "time": {"wall_total_s": sum(r["wall_s"] for r in rows), "wall_median_s": st.median(r["wall_s"] for r in rows), "wall_max_s": max(r["wall_s"] for r in rows),
                    "epoch_median_s": obs_epoch, "usd": sum(r["usd"] for r in rows), "loaders": sorted({str(r["loader"]) for r in rows})},
           "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "spearman", "spearman_ci95", "kendall", "kendall_ci95", "top20_recovery", "top20_k", "dominance_error",
                                          "dominance_pairs", "pearson_like_shift", "by_role", "f1_range", "f2_range", "verdict", "time")}, indent=1))


if __name__ == "__main__":
    main()
