"""S2 (surrogate plan v2): prepare the F2 labeling queues WITHOUT running anything, in two independent campaigns so that they
can be launched separately and the test labels stay in their own directory:
  - n5_f2_s2_c10: the 500 architectures of the S2 selection (400 train + 100 val), seed 1;
  - n5_f2_test_c004_c10: the 200 architectures of C004 (test), seed 1.
Without --check-only both inputs must already exist on disk (nss_n5_s2_select.py, nss_c004_build.py).

    python scripts/factory/nss_n5_f2_s2_prepare.py [--check-only] [--part s2|test|all]
"""
import argparse
import json
import os

from _common import paths
import _prepare as Q
import nss_c004_build
import nss_n5_s2_select

CAMPAIGNS = {"s2": "n5_f2_s2_c10", "test": "n5_f2_test_c004_c10"}
SPLIT = "ea3844160e489f07"
PROTOCOL = "nss_f2_cifar10_v1"
SEED, ORDER_SEED = 1, 2037


def inputs(p, part, check_only):
    """(records by arch_id, [(arch_id, role)]) of one part."""
    root = os.path.join(p["catalog"], "NSS-v1a")
    if part == "s2":
        path = os.path.join(root, nss_n5_s2_select.NAME)
        if os.path.exists(path):
            sel = json.load(open(path))
        elif check_only:
            sel = nss_n5_s2_select.build(p)
        else:
            raise SystemExit(f"{path} missing: run nss_n5_s2_select.py first")
        return Q.records(p, ("C000", "C001", "C003")), [(r["arch_id"], r["role"]) for r in sel["rows"]]
    path = os.path.join(root, "C004.jsonl")
    if os.path.exists(path):
        recs = Q.records(p, ("C004",))
    elif check_only:
        recs = {r["arch_id"]: r for r in nss_c004_build.build(p)[3]}
    else:
        raise SystemExit(f"{path} missing: run nss_c004_build.py first")
    return recs, [(a, "test") for a in sorted(recs)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--part", choices=("s2", "test", "all"), default="all")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    cal = json.load(open(os.path.join(os.path.dirname(p["queue"]), "analysis", "n5_calibration_f2_c10.json")))
    done = {j["job_id"] for j in json.load(open(os.path.join(p["queue"], "n5_calibration_f2_c10_matrix.json")))["jobs"]}
    seen = set()
    for part in (("s2", "test") if a.part == "all" else (a.part,)):
        recs, rows = inputs(p, part, a.check_only)
        prot, jobs = Q.build_jobs(p, CAMPAIGNS[part], PROTOCOL, SPLIT, [(i, SEED) for i, _ in rows], recs, ORDER_SEED)
        ids_ = {j["job_id"] for j in jobs}
        if ids_ & (done | seen):
            raise SystemExit("a job repeats an evaluation of the calibration or of the other part")
        seen |= ids_
        role = dict(rows)
        e = Q.estimate(jobs, *Q.measured_f2_time(cal))
        print(f"[{part}] {len(jobs)} jobs; estimate {e['gpu_hours']:.1f} GPU h, {e['usd']:.2f} USD at "
              f"{e['usd_per_hour']:.3f} USD/h (execution only)")
        Q.finish(p, CAMPAIGNS[part], prot, jobs, [{"arch_id": j["arch_id"], "role": role[j["arch_id"]], "seed": SEED} for j in jobs],
                 {"order_seed": ORDER_SEED, "part": part}, a.check_only)


if __name__ == "__main__":
    main()
