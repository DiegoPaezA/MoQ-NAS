"""A-V4 fidelity control for LOMONAS and IMS-LOMONAS (pre-registered in docs/stages/stageA_lomonas_fidelity.md).

For each method and seed rid*100 (rid = 0..4; the authors' convention), run the ORIGINAL code path and the
adapter in fidelity mode on the same exported data, and compare element by element the sequence of
evaluation calls, the final evaluation counter and the final elitist archive.

    python scripts/benchmarks/elo_lab_fidelity.py        (any env; spawns the elo_lab interpreter)
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.path.expanduser("~/miniconda3/envs/elo_lab/bin/python")
ADAPTER = os.path.join(ROOT, "scripts", "benchmarks", "elo_lab_adapter.py")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA_fidelity")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageA", "fidelity_A-V4.json")
SEEDS = [rid * 100 for rid in range(5)]


def main():
    rows = []
    for method in ("lomonas", "ims_lomonas"):
        for seed in SEEDS:
            res = {}
            for mode in ("original", "fidelity"):
                subprocess.run([PY, "-W", "ignore", ADAPTER, "--method", method, "--mode", mode, "--seed", str(seed),
                                "--max_eval", "3000"], check=True, capture_output=True)
                with open(os.path.join(RUNS, method, mode, f"seed_{seed:03d}", "calls.json")) as f:
                    res[mode] = json.load(f)
            o, a = res["original"], res["fidelity"]
            first_diff = next((i for i, (x, y) in enumerate(zip(o["calls"], a["calls"])) if x != y), None)
            rows.append({"method": method, "seed": seed, "calls_original": len(o["calls"]),
                         "calls_adapter": len(a["calls"]), "identical_sequence": o["calls"] == a["calls"],
                         "first_difference": first_diff,
                         "n_eval_equal": o["algorithm_n_eval"] == a["algorithm_n_eval"],
                         "archive_equal": sorted(map(tuple, o["archive_X"])) == sorted(map(tuple, a["archive_X"])),
                         "distinct_genotypes": len(set(o["calls"]))})
            print(rows[-1], flush=True)
    ok = {m: all(r["identical_sequence"] and r["n_eval_equal"] and r["archive_equal"] for r in rows if r["method"] == m)
          for m in ("lomonas", "ims_lomonas")}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"criterion": "identical call sequence, n_eval and final archive in 5/5 seeds", "passed": ok,
                   "rows": rows}, f, indent=1)
    print("A-V4 passed:", ok)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
