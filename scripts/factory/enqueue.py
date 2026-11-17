"""Enqueue (catalog batch x split x protocol x seeds) idempotently.

    python scripts/factory/enqueue.py --campaign dry0 --kind dry_run --role D --space NSS-v1a --batch C000 \
        --split <split_id> --protocol toy_cpu_v1 --seeds 1 [--limit 3]
"""
import argparse
import os

from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--kind", choices=("labeling", "dry_run"), required=True)
    ap.add_argument("--role", choices=("D", "C"), required=True)
    ap.add_argument("--space", default="NSS-v1a")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    recs = store.read_batch(os.path.join(p["catalog"], a.space, f"{a.batch}.jsonl"))[:a.limit]
    m = load_manifest(p["splits"], a.split)
    prot = P.load(protocol_path(p["protocols"], a.protocol))
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    q.create_campaign(a.campaign, a.role, a.kind)
    new = 0
    for r in recs:
        res = r["static"]["input_resolution"]
        for s in a.seeds:
            job = make_job(r, m, prot, s, a.campaign, a.role, res)
            new += q.enqueue(job, prot["status"], synthetic=m["dataset_id"] == L.SYNTHETIC_ID)
    print(f"{new} new jobs; queue counts {q.counts(a.campaign)}")


if __name__ == "__main__":
    main()
