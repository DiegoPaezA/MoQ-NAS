"""Prepare the F1 labeling queue of C003 (1000 additional CIFAR-10 architectures) WITHOUT running anything. Same protocol
(nss_pilot_f1_cifar10_v1, F1 frozen at Gate N3), same split (5c86936747a10ef7: 10 000 / 5 000 images), one seed, as N4, so the
new labels are exchangeable with the 500 existing ones. Seeded random order: an interrupted campaign holds a uniform subsample.

    python scripts/factory/nss_n5_c003_prepare.py [--campaign n5_c003_f1_c10]
"""
import argparse
import json
import os
import random

from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path

CAMPAIGN = "n5_c003_f1_c10"
SPLIT = "5c86936747a10ef7"
PROTOCOL = "nss_pilot_f1_cifar10_v1"
ORDER_SEED = 2032


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    root = os.path.join(p["catalog"], "NSS-v1a")
    recs = store.read_batch(os.path.join(root, "C003.jsonl"))
    man = json.load(open(os.path.join(root, "c003_extension_v1.json")))
    assert len(recs) == man["n_new"] == 1000
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    order = list(recs)
    random.Random(ORDER_SEED).shuffle(order)
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    q.create_campaign(a.campaign, "D", "labeling")
    jobs = [make_job(r, m, prot, 1, a.campaign, "D", r["static"]["input_resolution"]) for r in order]
    new = sum(q.enqueue(j, prot["status"], synthetic=False) for j in jobs)
    rows = [{"job_id": j["job_id"], "arch_id": r["arch_id"], "role": r["surrogate_role"], "batch": "C003", "seed": 1} for j, r in zip(jobs, order)]
    out = os.path.join(p["queue"], f"{a.campaign}_matrix.json")
    json.dump({"campaign": a.campaign, "catalog": "C003", "c003_sha256": man["c003_sha256"], "protocol_id": prot["protocol_id"],
               "split_id": SPLIT, "order_seed": ORDER_SEED, "jobs": rows}, open(out, "w"), indent=1)
    print(f"{len(jobs)} jobs ({new} new), {len({r['arch_id'] for r in rows})} architectures; counts {q.counts(a.campaign)}")
    print("matrix", out)


if __name__ == "__main__":
    main()
