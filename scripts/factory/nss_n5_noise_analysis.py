"""Analysis of the F1 label-noise campaign (n5_noise_f1_c10): between-seed sd of the CIFAR-10 F1 accuracy on 60 architectures and the
resulting floors of the surrogate criteria A4 (dominance error) and A6 (MAE). Seed 1 is the original label (N4 / C003)."""
import json
import os
import sys

import numpy as np
from _common import paths

from benchmark_factory.surrogate import criteria as C

p = paths()
ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
lab = {r["arch_id"]: r for f in ("n4_catalog_c10.json", "n5_c003_f1_c10.json") for r in json.load(open(os.path.join(ana, f)))["rows"]}
mat = json.load(open(os.path.join(os.path.dirname(p["queue"]), "queue", "n5_noise_f1_c10_matrix.json")))
res_dir = sys.argv[1] if len(sys.argv) > 1 else "data/factory/vast/instance_62381760/results"
seed = {}
for row in mat["jobs"]:
    r = json.load(open(os.path.join(res_dir, row["job_id"], "1", "result.json")))
    assert r["status"] == "completed"
    seed.setdefault(row["arch_id"], {1: lab[row["arch_id"]]["acc"]})[row["seed"]] = r["metrics"]["val_accuracy"]
ids = sorted(seed)
A = np.array([[seed[i][s] for s in (1, 2, 3)] for i in ids])
fl = np.array([lab[i]["flops"] for i in ids], dtype=float)
out = {"n_arch": len(ids), "n_runs": int(A.size)}
var = A.var(axis=1, ddof=1)
out["sd_pooled"] = float(np.sqrt(var.mean()))
out["sd_per_arch_median"] = float(np.median(np.sqrt(var)))
out["sd_per_arch_p90"] = float(np.quantile(np.sqrt(var), 0.9))
mean = A.mean(1)
out["sd_vs_mean_acc_spearman"] = C.spearman(mean, np.sqrt(var))
lo = mean <= np.median(mean)
out["sd_pooled_low_half"], out["sd_pooled_high_half"] = float(np.sqrt(var[lo].mean())), float(np.sqrt(var[~lo].mean()))
out["mean_shift_seed2_minus_1"], out["mean_shift_seed3_minus_1"] = float((A[:, 1] - A[:, 0]).mean()), float((A[:, 2] - A[:, 0]).mean())
out["sd_n3_pilot"] = 0.345
# empirical ceiling: one seed used as the 'prediction' of another seed's label
pairs = {}
for a, b in ((0, 1), (0, 2), (1, 2)):
    pairs[f"seed{a + 1}_vs_seed{b + 1}"] = {"rho": C.spearman(A[:, a], A[:, b]), "mae": float(np.abs(A[:, a] - A[:, b]).mean()),
                                            "dominance_error": C.dominance_error(A[:, a], A[:, b], fl)[0]}
out["seed_vs_seed"] = pairs
# floors with the measured sd on the 150 validation architectures of the surrogate (as in the plan: perfect predictor of the true accuracy)
val = np.array([r["acc"] for r in lab.values() if r["role"] == "val"])
vf = np.array([r["flops"] for r in lab.values() if r["role"] == "val"], dtype=float)
rng = np.random.default_rng(0)
fl_out = {}
for name, s in (("sd_measured", out["sd_pooled"]), ("sd_n3", 0.345)):
    mae, dom = [], []
    for _ in range(200):
        meas = val + rng.normal(0, s, len(val))
        mae.append(np.abs(meas - val).mean()); dom.append(C.dominance_error(meas, val, vf)[0])
    fl_out[name] = {"sd": s, "mae_floor": float(np.mean(mae)), "dominance_floor": float(np.mean(dom))}
out["floors_on_validation"] = fl_out
out["limit_A6_mae"] = 1.5 * out["sd_pooled"]
out["rows"] = [{"arch_id": i, "flops": int(f), "acc": [float(v) for v in A[k]]} for k, (i, f) in enumerate(zip(ids, fl))]
json.dump(out, open(os.path.join(ana, "n5_label_noise_c10.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
