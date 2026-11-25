"""S1 (surrogate plan v2, §3): prepare the F2 label-noise queue WITHOUT running anything. The 60 architectures of the F1 -> F2
calibration (their seed-1 F2 label exists) are retrained with training seeds 2 and 3 under the same protocol and split.
Only the architecture ids are read from the calibration matrix. It changes no existing label.

    python scripts/factory/nss_n5_f2_noise_prepare.py [--check-only] [--campaign n5_noise_f2_c10]
"""
import argparse
import json
import os

from _common import paths
import _prepare as Q

CAMPAIGN = "n5_noise_f2_c10"
SOURCE = "n5_calibration_f2_c10"
SPLIT = "ea3844160e489f07"
PROTOCOL = "nss_f2_cifar10_v1"
SEEDS = (2, 3)
ORDER_SEED = 2036


def plan(p, campaign=CAMPAIGN):
    cal = json.load(open(os.path.join(p["queue"], f"{SOURCE}_matrix.json")))
    if (cal["split_id"], len({j["arch_id"] for j in cal["jobs"]})) != (SPLIT, 60):
        raise SystemExit("unexpected calibration matrix (split or number of architectures)")
    archs = sorted(j["arch_id"] for j in cal["jobs"])
    recs = Q.records(p, ("C000", "C001"))
    prot, jobs = Q.build_jobs(p, campaign, PROTOCOL, SPLIT, [(a, s) for a in archs for s in SEEDS], recs, ORDER_SEED)
    if prot["protocol_id"] != cal["protocol_id"]:
        raise SystemExit("the F2 protocol differs from the one of the seed-1 labels")
    if {j["job_id"] for j in jobs} & {j["job_id"] for j in cal["jobs"]}:
        raise SystemExit("a job repeats a seed-1 evaluation")
    return prot, jobs, [{"arch_id": j["arch_id"], "seed": j["training_seed"]} for j in jobs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    prot, jobs, rows = plan(p, a.campaign)
    cal = json.load(open(os.path.join(os.path.dirname(p["queue"]), "analysis", f"{SOURCE}.json")))
    e = Q.estimate(jobs, *Q.measured_f2_time(cal))
    print(f"{len({r['arch_id'] for r in rows})} architectures x seeds {SEEDS}; protocol {PROTOCOL} ({prot['status']}); "
          f"estimate {e['gpu_hours']:.1f} GPU h, {e['usd']:.2f} USD at {e['usd_per_hour']:.3f} USD/h (execution only)")
    Q.finish(p, a.campaign, prot, jobs, rows, {"order_seed": ORDER_SEED, "seed1_campaign": SOURCE}, a.check_only)


if __name__ == "__main__":
    main()
