"""S1 (surrogate plan v2, §3): F2 label noise of the 60 calibration architectures (seed 1 = calibration label, seeds 2 and 3
= noise campaign): sigma_F2, seed-to-seed references, floors of a perfect predictor and the attainability check of A1'.
Validation split only. The output (rows with the three accuracies) is the noise file the version-2 criteria read.

    python scripts/factory/nss_n5_f2_noise_analysis.py --results data/factory/vast/instance_<id>
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from _common import ROOT
from nss_n4_analysis import load

from benchmark_factory.surrogate import criteria as C

ANA = os.path.join(ROOT, "data", "factory", "analysis")
QUEUE = os.path.join(ROOT, "data", "factory", "queue")


def percent(a):
    return a * 100 if a <= 1 else a


def analyse(calibration_rows, matrix, results):
    """calibration_rows: arch_id, f2, flops (seed 1); matrix: the noise campaign matrix; results: {job_id: result}."""
    missing = sorted(j["job_id"] for j in matrix["jobs"] if j["job_id"] not in results)
    if missing:
        raise ValueError(f"{len(missing)} jobs without result, e.g. {missing[:3]}")
    acc = {r["arch_id"]: {1: r["f2"]} for r in calibration_rows}
    gpus = Counter()
    for j in matrix["jobs"]:
        r = results[j["job_id"]]
        if r["status"] != "completed" or r["contract"]["arch_id"] != j["arch_id"] or r["contract"]["training_seed"] != j["seed"]:
            raise ValueError(f"result of {j['job_id']} does not match the matrix")
        acc[j["arch_id"]][j["seed"]] = percent(r["metrics"]["val_accuracy"])
        gpus[f"{r['env'].get('gpu')} / instance {r['env'].get('instance_id')}"] += 1
    flops = {r["arch_id"]: r["flops"] for r in calibration_rows}
    seeds = sorted({s for v in acc.values() for s in v})
    if any(sorted(v) != seeds for v in acc.values()):
        raise ValueError("every architecture needs the same seeds")
    rows = [{"arch_id": a, "flops": flops[a], "acc": [acc[a][s] for s in seeds]} for a in sorted(acc)]
    ref = C.noise_reference(rows)
    A = np.array([r["acc"] for r in rows])
    floors = C.perfect_predictor_floors(A.mean(1), [r["flops"] for r in rows], ref["sigma"], ref["min_gap"])
    T = C.THRESHOLDS_V2
    return {"n_arch": len(rows), "seeds": seeds, "reference": ref, "perfect_predictor_floors": floors,
            "mean_shift_vs_seed1": {str(s): float((A[:, k] - A[:, 0]).mean()) for k, s in enumerate(seeds) if k},
            "attainability": {"A1_seed_rho_reaches_absolute_threshold": bool(ref["rho"] >= T["A1_rho"]),
                              "A1_limit": max(T["A1_rho"], T["A1_rho_over_seed_rho"] * ref["rho"]),
                              "A4_limit": max(T["A4_dominance_floor"], T["A4_dominance_over_seed"] * ref["dominance_error"]),
                              "A6_limit": T["A6_mae_over_sigma"] * ref["sigma"]},
            "machines_seeds_2_3": dict(gpus), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--matrix", default=os.path.join(QUEUE, "n5_noise_f2_c10_matrix.json"))
    ap.add_argument("--calibration", default=os.path.join(ANA, "n5_calibration_f2_c10.json"))
    ap.add_argument("--out", default=os.path.join(ANA, "n5_label_noise_f2_c10.json"))
    a = ap.parse_args()
    mat = json.load(open(a.matrix))
    out = {"campaign": mat["campaign"], "protocol_id": mat["protocol_id"], "split_id": mat["split_id"],
           **analyse(json.load(open(a.calibration))["rows"], mat, load(a.results))}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
