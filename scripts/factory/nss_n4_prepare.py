"""Prepare the N4 labeling queue WITHOUT running anything: the 500 architectures of the frozen CIFAR-10 catalog
(catalog_c10_v1: C000 + C001; roles train 400 / val 50 / test 50 are surrogate roles, not dataset splits), one seed,
protocol nss_pilot_f1_cifar10_v1 (F1, frozen at Gate N3 with 25 epochs, unchanged), CIFAR-10 split 5c86936747a10ef7
(10 000 training / 5 000 validation images; the official test split is never loaded). job_id = eval_id(...), so
enqueueing twice adds nothing. Jobs are enqueued in a seeded random order, so an interrupted campaign still holds a
uniform sample of the catalog.

    python scripts/factory/nss_n4_prepare.py [--base <factory root>] [--campaign n4_catalog_c10]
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

CAMPAIGN = "n4_catalog_c10"
SPLIT = "5c86936747a10ef7"
PROTOCOL = "nss_pilot_f1_cifar10_v1"
ORDER_SEED = 2029


def selection(p):
    cat = json.load(open(os.path.join(p["catalog"], "NSS-v1a", "catalog_c10_v1.json")))
    recs = {}
    for b in ("C000", "C001"):
        for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl")):
            recs[r["arch_id"]] = r
    rows = cat["cifar10"]
    missing = [e["arch_id"] for e in rows if e["arch_id"] not in recs]
    if missing:
        raise SystemExit(f"{len(missing)} catalog architectures are not in C000/C001, e.g. {missing[:3]}")
    return cat, [(recs[e["arch_id"]], e) for e in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    cat, sel = selection(p)
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    random.Random(ORDER_SEED).shuffle(sel)
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    q.create_campaign(a.campaign, "D", "labeling")
    jobs = [(make_job(r, m, prot, 1, a.campaign, "D", r["static"]["input_resolution"]), e) for r, e in sel]
    new = sum(q.enqueue(j, prot["status"], synthetic=False) for j, _ in jobs)
    rows = [{"job_id": j["job_id"], "arch_id": j["arch_id"], "batch": e["batch"], "role": e["role"], "seed": 1} for j, e in jobs]
    out = os.path.join(p["queue"], f"{a.campaign}_matrix.json")
    json.dump({"campaign": a.campaign, "catalog": cat["name"], "catalog_sha256": cat["content_sha256"], "protocol_id": prot["protocol_id"],
               "split_id": SPLIT, "order_seed": ORDER_SEED, "jobs": rows}, open(out, "w"), indent=1)
    print(f"{len(jobs)} jobs ({new} new), {len({r['arch_id'] for r in rows})} architectures; counts {q.counts(a.campaign)}")
    print("matrix", out)


if __name__ == "__main__":
    main()
