"""Queue of the long trainings that verify the finalists of the exploratory search (frozen F3 recipe, validation only).

    python scripts/factory/nss_n6_verify_prepare.py [--block-d] [--check-only]

Reads data/benchmarks/analysis/nss_proxy_pilot/finalists.json (rules fixed before the search): block A (finalists) and B
(discarded) with training seed 1, block C (some finalists again) with seeds 2 and 3. The first tranche is claimed before
the second; inside each the order is random with a fixed seed. Adds the architectures to the catalog as batch C006 and
creates a local queue. With --block-d (approved 2026-11-27) the queue holds the medium (F2) trainings of the
architectures of A and B. No job is run and nothing here talks to a server.
"""
import argparse
import json
import os
import random

from _common import ROOT, paths

from benchmark_factory.catalog import store
from benchmark_factory.catalog.sampler import make_record
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.search_space.nss_v1a import NSSv1a
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path

CAMPAIGN = "n6_verify_f3_c10"
PROTOCOL = "nss_f3_cifar10_v1"
CAMPAIGN_D = "n6_verify_f2_c10"        # block D: the medium training of the architectures of A and B
PROTOCOL_D = "nss_f2_cifar10_v1"
SPLIT = "ea3844160e489f07"
BATCH = "C006"
ORDER_SEED = 3113
MAX_ATTEMPTS = 20            # power cuts consume attempts; a deterministic error still ends as failed_final
FINALISTS = os.path.join(ROOT, "data", "benchmarks", "analysis", "nss_proxy_pilot", "finalists.json")


def plan(finals, order_seed=ORDER_SEED):
    """[{arch_id, training_seed, block, tranche}] in claim order."""
    rows = [{"arch_id": r["arch_id"], "training_seed": 1, "block": b, "tranche": r["tranche"]}
            for b in ("A", "B") for r in finals[b]]
    rows += [{"arch_id": a, "training_seed": int(s), "block": "C", "tranche": 2}
             for a in finals["C"]["arch_ids"] for s in finals["C"]["training_seeds"]]
    if len({(r["arch_id"], r["training_seed"]) for r in rows}) != len(rows):
        raise ValueError("the same architecture and seed appears twice")
    rng = random.Random(order_seed)
    out = []
    for t in sorted({r["tranche"] for r in rows}):
        part = [r for r in rows if r["tranche"] == t]
        rng.shuffle(part)
        out += part
    return out


def plan_d(finals, order_seed=ORDER_SEED):
    """Block D: one medium training (seed 1) of every architecture of blocks A and B, ordered like the long ones."""
    long_only = {**finals, "C": {"arch_ids": [], "training_seeds": []}}
    return [{**r, "block": "D", "source_block": r["block"]} for r in plan(long_only, order_seed)]


def records(space, finals, known):
    """Catalog records of blocks A and B: the existing one when the architecture is already catalogued."""
    out = {}
    for r in finals["A"] + finals["B"]:
        rec = known.get(r["arch_id"]) or make_record(space, r["genotype"], (3, 32, 32), 10, "n6_search_finalists", 0, BATCH)
        if rec["arch_id"] != r["arch_id"] or rec["static"]["flops"] != r["flops"] or rec["static"]["params"] != r["params"]:
            raise ValueError(f"{r['arch_id']}: the rebuilt architecture differs from the finalist record")
        if not rec["valid"]:
            raise ValueError(f"{r['arch_id']}: invalid architecture")
        out[rec["arch_id"]] = rec
    return out


def enqueue(queue_path, campaign, prot, jobs, now=1.0):
    q = Queue(queue_path, max_attempts=MAX_ATTEMPTS)
    q.create_campaign(campaign, "D", "labeling")
    new = sum(q.enqueue(j, prot["status"], synthetic=False, now=now + i) for i, j in enumerate(jobs))   # keeps the order
    q.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    counts = q.counts(campaign)
    q.close()
    return new, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--block-d", action="store_true", help="queue of the medium trainings (block D) instead")
    a = ap.parse_args()
    campaign, protocol = (CAMPAIGN_D, PROTOCOL_D) if a.block_d else (CAMPAIGN, PROTOCOL)
    p = paths()
    finals = json.load(open(FINALISTS))
    prot = P.load(protocol_path(p["protocols"], protocol))
    if prot["status"] != "frozen":
        raise SystemExit("labeling needs a frozen protocol")
    known = store.read_catalog(p["catalog"], "NSS-v1a")
    recs = records(NSSv1a(), finals, known)
    man = load_manifest(p["splits"], SPLIT)
    rows = plan_d(finals) if a.block_d else plan(finals)
    jobs = [make_job(recs[r["arch_id"]], man, prot, r["training_seed"], campaign, "D", [32, 32]) for r in rows]
    new_recs = [rec for aid, rec in sorted(recs.items()) if aid not in known]
    by = {b: sum(r["block"] == b for r in rows) for b in ("D" if a.block_d else "ABC")}
    print(f"{len(jobs)} jobs {by}; tranche 1: {sum(r['tranche'] == 1 for r in rows)}; new catalog records: {len(new_recs)}")
    if a.check_only:
        return
    batch = os.path.join(p["catalog"], "NSS-v1a", f"{BATCH}.jsonl")
    if new_recs:
        if os.path.exists(batch):
            raise SystemExit("catalog batch exists, not overwritten: " + batch)
        store.write_batch(batch, new_recs)
    os.makedirs(p["queue"], exist_ok=True)
    new, counts = enqueue(os.path.join(p["queue"], f"{campaign}.sqlite"), campaign, prot, jobs)
    out = os.path.join(p["queue"], f"{campaign}_matrix.json")
    json.dump({"campaign": campaign, "protocol_id": prot["protocol_id"], "split_id": SPLIT, "order_seed": ORDER_SEED,
               "jobs": [{"job_id": j["job_id"], **r} for j, r in zip(jobs, rows)]}, open(out, "w"), indent=1)
    print(f"queued ({new} new); counts {counts}\nmatrix {out}")


if __name__ == "__main__":
    main()
