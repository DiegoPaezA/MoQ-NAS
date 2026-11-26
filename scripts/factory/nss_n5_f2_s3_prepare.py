"""S3 (surrogate plan v2, S3 addendum): prepare the F2 labeling queues WITHOUT running anything, in two campaigns so that the
sealed front test stays apart:
  - n5_f2_s3_c10: the random block (s3_selection_v1.json: train + val) and the training part of the active block (C005);
  - n5_f2_front_c005_c10: the front-test part of C005.
Without --check-only the selection must already exist on disk (nss_n5_s3_select.py).

    python scripts/factory/nss_n5_f2_s3_prepare.py [--check-only]
"""
import argparse
import json
import os
from collections import Counter

from _common import paths
import _prepare as Q

CAMPAIGNS = {"s3": "n5_f2_s3_c10", "front": "n5_f2_front_c005_c10"}
EARLIER = ("n5_calibration_f2_c10", "n5_f2_s2_c10", "n5_f2_test_c004_c10")
SPLIT = "ea3844160e489f07"
PROTOCOL = "nss_f2_cifar10_v1"
SEED, ORDER_SEED = 1, 2047


def inputs(p):
    """(records by arch_id, {part: [(arch_id, role)]})."""
    root = os.path.join(p["catalog"], "NSS-v1a")
    sel = json.load(open(os.path.join(root, "s3_selection_v1.json")))["rows"]
    active = Q.records(p, ("C005",))
    rows = {"s3": [(r["arch_id"], r["role"]) for r in sel] +
                  [(a, r["surrogate_role"]) for a, r in sorted(active.items()) if r["surrogate_role"] == "train"],
            "front": [(a, r["surrogate_role"]) for a, r in sorted(active.items()) if r["surrogate_role"] == "front_test"]}
    return {**Q.records(p, ("C000", "C001", "C003")), **active}, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    cal = json.load(open(os.path.join(os.path.dirname(p["queue"]), "analysis", "n5_calibration_f2_c10.json")))
    done = {j["arch_id"] for c in EARLIER for j in json.load(open(os.path.join(p["queue"], f"{c}_matrix.json")))["jobs"]}
    recs, rows = inputs(p)
    ids_ = [i for v in rows.values() for i, _ in v]
    if len(set(ids_)) != len(ids_) or set(ids_) & done:
        raise SystemExit("an architecture is repeated or was already labeled with F2")
    for part, campaign in CAMPAIGNS.items():
        prot, jobs = Q.build_jobs(p, campaign, PROTOCOL, SPLIT, [(i, SEED) for i, _ in rows[part]], recs, ORDER_SEED)
        role = dict(rows[part])
        e = Q.estimate(jobs, *Q.measured_f2_time(cal))
        print(f"[{part}] {len(jobs)} jobs {dict(Counter(role.values()))}; estimate {e['gpu_hours']:.1f} GPU h, {e['usd']:.2f} USD at "
              f"{e['usd_per_hour']:.3f} USD/h (execution only)")
        Q.finish(p, campaign, prot, jobs, [{"arch_id": j["arch_id"], "role": role[j["arch_id"]], "seed": SEED} for j in jobs],
                 {"order_seed": ORDER_SEED, "part": part}, a.check_only)


if __name__ == "__main__":
    main()
