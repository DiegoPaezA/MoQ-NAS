"""Stage B1c follow-up analyses (EXPLORATORY / POST HOC, not pre-registered; docs/stages/stageB1c.md §6).

    python scripts/benchmarks/stageB1c_followup.py

Reads only the B1c runs and analysis CSVs and writes data/benchmarks/analysis/stageB1c/followup.json:
  1. BCa sensitivity of the decision cells (the frozen rules use the percentile interval);
  2. 99 % percentile CI of C5 / C7 against N3D and LOMONAS (context family; non-inferiority is NOT a B1c hypothesis);
  3. origin of the U1-NR variation children (P-EF200): share at Hamming 1 of a direction elite of their individual at
     the previous generation vs elsewhere (other archive members or kept PMF draws), from the trace only.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageB1c_campaign as K  # noqa: E402

C = K.C


def vals(rows, inst, arm, key):
    return [float(r[key]) for r in rows if r["instance"] == inst and r["arm"] == arm]


def main():
    K._bind()
    mx = K.load_matrix()
    bs = mx["bootstrap"]
    rowsB = C.read_csv(os.path.join(K.OUT, "lineB_per_seed.csv"))
    rowsA = C.read_csv(os.path.join(K.OUT, "lineA_per_seed.csv"))
    rows = rowsB + rowsA
    out = {"label": "EXPLORATORY / POST HOC (not pre-registered)", "bca": {}, "context_ci99": {}}
    for tag, (a, b, key) in {"H-NR": ("C5", "C4", "igd_plus_UR1000"), "H-NR-Q": ("C5", "C4", "igd_plus_U1000"),
                             "H-NR C7/C6": ("C7", "C6", "igd_plus_UR1000"), "H-LAP-Q": ("C6", "C4", "igd_plus_U1000"),
                             "H-REP HB2": ("C4", "C2", "igd_plus_U1000"), "H-REP HB4": ("C2", "C1", "igd_plus_U1000")
                             }.items():
        for inst in mx["instances"]:
            r, lo, hi = C.ratio_ci_bca(vals(rows, inst, a, key), vals(rows, inst, b, key), 0.95, bs["replicates"],
                                       bs["seed"])
            out["bca"][f"{tag}|{inst}"] = {"ratio": r, "bca95": [lo, hi]}
    for a in ("C4", "C5", "C7"):
        for b in ("N3D", "LOMONAS"):
            for inst in mx["instances"]:
                r, lo, hi = C.ratio_ci(vals(rows, inst, a, "igd_plus_U1000"), vals(rows, inst, b, "igd_plus_U1000"),
                                       0.99, bs["replicates"], bs["seed"])
                out["context_ci99"][f"{inst}|{a}/{b}"] = {"ratio": r, "ci99": [lo, hi]}
    # origin of the U1-NR children: Hamming 1 of an earlier-evaluated architecture (any) vs not (kept PMF draw)
    from benchmarks.budget import requests_to_reach
    from benchmarks.spaces import NATS_TSS
    from benchmarks.table import BenchmarkTable
    import yaml
    ispec = mx["instances"]["P-EF200"]
    with open(C.S.proto_path(ispec["reference"])) as f:
        table = BenchmarkTable.load(os.path.join(ROOT, yaml.safe_load(f)["table"]))
    G = np.array([NATS_TSS.from_arch_str(s) for s in table.arch_strs])
    origin = {}
    for arm in ("C4", "C5", "C7"):
        loc = []
        for s in C.seeds(mx["lineB"]["seeds"]):
            z = np.load(os.path.join(K.run_dir(mx, mx["lineB"]["arms"][arm], ispec["protocol"], s), "eval_trace.npz"))
            rows_, gen, pos = z["row"], z["generation"], z["position"]
            need = requests_to_reach(rows_, 1000)
            n = h1 = 0
            for g in range(2, int(gen[:need].max()) + 1):
                prev = G[rows_[:need][gen[:need] < g]]
                for k in np.where((gen[:need] == g) & (pos[:need] < 10))[0]:
                    n += 1
                    h1 += bool(np.any(np.sum(prev != G[rows_[k]], axis=1) == 1))
            loc.append(h1 / max(1, n))
        origin[arm] = {"median_share_variation_slots_at_hamming1_of_an_earlier_evaluation": float(np.median(loc))}
    out["variation_origin_P-EF200"] = origin
    with open(os.path.join(K.OUT, "followup.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
