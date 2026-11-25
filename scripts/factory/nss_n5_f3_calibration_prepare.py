"""S1 (surrogate plan v2, §4 A8): prepare the F2 -> F3 calibration queue WITHOUT running anything: 30 of the 60 F2 calibration
architectures, one seed, 200 epochs.

Rule, fixed before any F3 label: order the 60 by their seed-1 F2 accuracy (ties by arch_id) and take the evenly spaced
quantiles (i + 0.5) / 30, i = 0..29 (``select_by_role_quantiles`` with a single group). Only F2 is used.

BLOCKED until the author freezes the F3 protocol (status: frozen, recipe unchanged with respect to the draft written
before any label). --check-only reports the selection and the block; without it, a draft or changed recipe is refused.

    python scripts/factory/nss_n5_f3_calibration_prepare.py [--check-only] [--protocol nss_f3_cifar10_v1]
"""
import argparse
import json
import os

from _common import paths
import _prepare as Q

from benchmark_factory import ids
from benchmark_factory.catalog.calibration import select_by_role_quantiles

CAMPAIGN = "n5_calibration_f3_c10"
SOURCE = "n5_calibration_f2_c10"
SPLIT = "ea3844160e489f07"
PROTOCOL = "nss_f3_cifar10_v1"
N_ARCH, SEED, ORDER_SEED = 30, 1, 2041
RECIPE_ID = "0febed02aa244c3e"          # protocol_id of the recipe (status excluded) as drafted on 2026-11-22


def recipe_id(protocol):
    """Identity of the training recipe: every field of the protocol except protocol_id and status."""
    return ids.protocol_id({k: v for k, v in protocol.items() if k not in ("protocol_id", "status")})


def select(calibration_rows, n=N_ARCH):
    rows = [{"arch_id": r["arch_id"], "role": "all", "acc": r["f2"]} for r in calibration_rows]
    return [{"arch_id": r["arch_id"], "f2": r["acc"]} for r in select_by_role_quantiles(rows, {"all": n})]


def blockers(protocol):
    out = []
    if protocol["status"] != "frozen":
        out.append(f"protocol status is '{protocol['status']}' (author gate: freeze it)")
    if recipe_id(protocol) != RECIPE_ID:
        out.append(f"the recipe changed ({recipe_id(protocol)} != {RECIPE_ID}): a changed recipe needs a new decision")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    cal = json.load(open(os.path.join(os.path.dirname(p["queue"]), "analysis", f"{SOURCE}.json")))
    chosen = select(cal["rows"])
    recs = Q.records(p, ("C000", "C001"))
    prot, jobs = Q.build_jobs(p, a.campaign, a.protocol, SPLIT, [(c["arch_id"], SEED) for c in chosen], recs, ORDER_SEED)
    wall, rate = Q.measured_f2_time(cal)
    e = Q.estimate(jobs, wall, rate, scale=prot["epochs"] / 50)
    print(f"{len(chosen)} architectures by F2 quantiles, F2 {chosen[0]['f2']:.2f}-{chosen[-1]['f2']:.2f}; {prot['epochs']} epochs; "
          f"upper estimate (F2 time x epochs/50) {e['gpu_hours']:.1f} GPU h, {e['usd']:.2f} USD at {rate:.3f} USD/h")
    b = blockers(prot)
    if b:
        print("BLOCKED:", "; ".join(b))
        if not a.check_only:
            raise SystemExit("F3 calibration is blocked; nothing was enqueued")
    f2 = {c["arch_id"]: c["f2"] for c in chosen}
    rows = [{"arch_id": j["arch_id"], "seed": SEED, "f2_acc": f2[j["arch_id"]]} for j in jobs]
    Q.finish(p, a.campaign, prot, jobs, rows, {"order_seed": ORDER_SEED, "rule": "30 evenly spaced quantiles of seed-1 F2 accuracy",
                                             "f2_campaign": SOURCE}, a.check_only)


if __name__ == "__main__":
    main()
