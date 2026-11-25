"""S1 (surrogate plan v2, §7): relation between F2 (50 epochs, seed 1) and F3 (200 epochs) on the 30 calibration architectures:
Spearman, Kendall, recovery of the top 20 %, dominance errors; if the F2 noise file exists, also against the mean F2 of the
three seeds. Gate fixed in the plan: rho(F2, F3) >= 0.80, otherwise propose F2 with more epochs. Validation split only.

    python scripts/factory/nss_n5_f3_calibration_analysis.py --results data/factory/vast/instance_<id>
"""
import argparse
import json
import math
import os
import statistics as st

import numpy as np
from _common import ROOT
from nss_n4_analysis import load, spearman
from nss_n5_calibration_analysis import boot, dominance, kendall
from nss_n5_f2_noise_analysis import percent

ANA = os.path.join(ROOT, "data", "factory", "analysis")
QUEUE = os.path.join(ROOT, "data", "factory", "queue")
GATE_RHO = 0.80


def analyse(matrix, results, noise_rows=None):
    missing = sorted(j["job_id"] for j in matrix["jobs"] if j["job_id"] not in results)
    if missing:
        raise ValueError(f"{len(missing)} jobs without result, e.g. {missing[:3]}")
    rows = []
    for j in matrix["jobs"]:
        r = results[j["job_id"]]
        if r["status"] != "completed" or r["contract"]["arch_id"] != j["arch_id"]:
            raise ValueError(f"result of {j['job_id']} does not match the matrix")
        rows.append({"arch_id": j["arch_id"], "f2": j["f2_acc"], "f3": percent(r["metrics"]["val_accuracy"]),
                     "flops": r["static"]["flops"], "wall_s": r["cost"]["wall_s"], "usd": r["cost"].get("attributable_usd")})
    x, y, fl = [r["f2"] for r in rows], [r["f3"] for r in rows], [r["flops"] for r in rows]
    n = len(rows)
    k = max(1, math.ceil(0.2 * n))
    top = lambda v: set(sorted(range(n), key=lambda i: -v[i])[:k])
    rho = spearman(x, y)
    dom, pairs = dominance(y, x, fl)
    shift = [b - a for a, b in zip(x, y)]
    out = {"n": n, "spearman": rho, "spearman_ci95": boot(spearman, x, y), "kendall": kendall(x, y),
           "kendall_ci95": boot(kendall, x, y), "top20_recovery": len(top(x) & top(y)) / k, "top20_k": k,
           "dominance_error": dom, "dominance_pairs": pairs,
           "shift_f3_minus_f2": {"mean": st.mean(shift), "sd": st.pstdev(shift), "min": min(shift), "max": max(shift)},
           "gate": {"threshold": GATE_RHO, "pass": bool(rho >= GATE_RHO)},
           "time": {"wall_total_s": sum(r["wall_s"] for r in rows), "wall_median_s": st.median(r["wall_s"] for r in rows),
                    "wall_max_s": max(r["wall_s"] for r in rows),
                    "usd": sum(r["usd"] for r in rows) if all(r["usd"] is not None for r in rows) else None},
           "rows": rows}
    if noise_rows is not None:
        mean = {r["arch_id"]: float(np.mean(r["acc"])) for r in noise_rows}
        out["spearman_mean_f2_f3"] = spearman([mean[r["arch_id"]] for r in rows], y)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--matrix", default=os.path.join(QUEUE, "n5_calibration_f3_c10_matrix.json"))
    ap.add_argument("--noise", default=os.path.join(ANA, "n5_label_noise_f2_c10.json"))
    ap.add_argument("--out", default=os.path.join(ANA, "n5_calibration_f3_c10.json"))
    a = ap.parse_args()
    mat = json.load(open(a.matrix))
    noise = json.load(open(a.noise))["rows"] if os.path.exists(a.noise) else None
    out = {"campaign": mat["campaign"], "protocol_id": mat["protocol_id"], "split_id": mat["split_id"],
           **analyse(mat, load(a.results), noise)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
