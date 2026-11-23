"""Prepare the F1 -> F2 calibration queue (CIFAR-10) WITHOUT running anything: architectures chosen from the N4 labels by
the pre-registered rule (NSS_catalog_design.md §6: per surrogate role, quantiles of F1 accuracy within the role; 30 train +
15 val + 15 test), one seed, protocol nss_f2_cifar10_v1 (45 000 training / 5 000 validation images, 50 epochs; the 5 000
validation images are those of the F1 split), split ea3844160e489f07. The official test split is never loaded.

    python scripts/factory/nss_n5_calibration_prepare.py [--train 30 --val 15 --test 15] [--campaign n5_calibration_f2_c10]
"""
import argparse
import json
import os
import random

from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.catalog.calibration import select_by_role_quantiles
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path

CAMPAIGN = "n5_calibration_f2_c10"
SPLIT = "ea3844160e489f07"
PROTOCOL = "nss_f2_cifar10_v1"
ORDER_SEED = 2030


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--val", type=int, default=15)
    ap.add_argument("--test", type=int, default=15)
    ap.add_argument("--labels", default=None, help="analysis json of N4 (default data/factory/analysis/n4_catalog_c10.json)")
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    labels = json.load(open(a.labels or os.path.join(os.path.dirname(p["queue"]), "analysis", "n4_catalog_c10.json")))
    rows = [{"arch_id": r["arch_id"], "role": r["role"], "acc": r["acc"], "batch": r["batch"]} for r in labels["rows"]]
    chosen = select_by_role_quantiles(rows, {"train": a.train, "val": a.val, "test": a.test})
    recs = {}
    for b in ("C000", "C001"):
        for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl")):
            recs[r["arch_id"]] = r
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    random.Random(ORDER_SEED).shuffle(chosen)
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    q.create_campaign(a.campaign, "D", "labeling")
    jobs = [(make_job(recs[c["arch_id"]], m, prot, 1, a.campaign, "D", recs[c["arch_id"]]["static"]["input_resolution"]), c) for c in chosen]
    new = sum(q.enqueue(j, prot["status"], synthetic=False) for j, _ in jobs)
    out = os.path.join(p["queue"], f"{a.campaign}_matrix.json")
    json.dump({"campaign": a.campaign, "rule": "per-role quantiles of F1 accuracy (NSS_catalog_design.md section 6)", "protocol_id": prot["protocol_id"],
               "split_id": SPLIT, "order_seed": ORDER_SEED, "n4_labels": labels["campaign"],
               "jobs": [{"job_id": j["job_id"], "arch_id": c["arch_id"], "role": c["role"], "batch": c["batch"], "f1_acc": c["acc"], "seed": 1} for j, c in jobs]},
              open(out, "w"), indent=1)
    print(f"{len(jobs)} jobs ({new} new); roles {{train: {a.train}, val: {a.val}, test: {a.test}}}; counts {q.counts(a.campaign)}")
    print("matrix", out)


if __name__ == "__main__":
    main()
