"""Shared end of the F2 / F3 queue preparation scripts: build the jobs, check them and, unless --check-only, enqueue them in
a local queue. Nothing here talks to a provider; no job is run."""
import json
import os
import random

from benchmark_factory import schemas
from benchmark_factory.catalog import store
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path


def records(p, batches):
    return {r["arch_id"]: r for b in batches for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl"))}


def build_jobs(p, campaign, protocol_name, split_id, pairs, recs, order_seed):
    """pairs: [(arch_id, training_seed)]. Returns (protocol, jobs in a seeded random order)."""
    prot = P.load(protocol_path(p["protocols"], protocol_name))
    m = load_manifest(p["splits"], split_id)
    pairs = list(pairs)
    random.Random(order_seed).shuffle(pairs)
    jobs = [make_job(recs[a], m, prot, s, campaign, "D", recs[a]["static"]["input_resolution"]) for a, s in pairs]
    for j in jobs:
        schemas.require(schemas.validate_job(j), "job")
    if len({j["job_id"] for j in jobs}) != len(jobs):
        raise SystemExit("duplicated jobs")
    return prot, jobs


def estimate(jobs, wall_s, usd_per_hour, scale=1.0):
    """Attributable cost (execution only, no setup) from a measured mean wall time per job."""
    h = len(jobs) * wall_s * scale / 3600
    return {"jobs": len(jobs), "mean_job_s": wall_s * scale, "gpu_hours": h, "usd": h * usd_per_hour, "usd_per_hour": usd_per_hour}


def measured_f2_time(calibration):
    """(mean wall time per F2 job, USD per hour) measured in the F2 calibration campaign."""
    t = calibration["time"]
    return t["wall_total_s"] / calibration["n"], t["usd"] / (t["wall_total_s"] / 3600)


def finish(p, campaign, protocol, jobs, rows, meta, check_only):
    if check_only:
        print(f"check-only: {len(jobs)} jobs valid for campaign {campaign}; no queue and no matrix written")
        return None
    if protocol["status"] != "frozen":
        raise SystemExit(f"protocol {protocol['name']}_v{protocol['version']} is {protocol['status']}: labeling needs a frozen protocol")
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{campaign}.sqlite"))
    q.create_campaign(campaign, "D", "labeling")
    new = sum(q.enqueue(j, protocol["status"], synthetic=False) for j in jobs)
    out = os.path.join(p["queue"], f"{campaign}_matrix.json")
    json.dump({"campaign": campaign, "protocol_id": protocol["protocol_id"], "split_id": jobs[0]["split_id"], **meta,
               "jobs": [{"job_id": j["job_id"], **r} for j, r in zip(jobs, rows)]}, open(out, "w"), indent=1)
    print(f"{len(jobs)} jobs ({new} new); counts {q.counts(campaign)}")
    print("matrix", out)
    return out
