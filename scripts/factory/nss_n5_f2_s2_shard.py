"""S2 (surrogate plan v2): split the 700 prepared F2 jobs (500 S2 + 200 sealed test) into SHARDS campaigns, one per machine,
WITHOUT running anything. Operational only: same jobs (same job_id), same protocol, split and seed; only the campaign name of
each job changes. Every shard holds the same mix of train / val / test (random inside each role: it keeps the seeded order of
the source matrices), so a machine effect cannot coincide with a role. Claim order interleaves the roles proportionally, so an
interrupted shard still holds a uniform subsample. The source queues are read, never modified: do NOT launch them as well.
Results are separated again by role with nss_n5_f2_s2_merge.py.

``--part s3`` does the same with the stage-3 queues (train / val / sealed front test); the default is stage 2.

    python scripts/factory/nss_n5_f2_s2_shard.py [--check-only] [--part s2|s3]
"""
import argparse
import json
import os
import sqlite3
import time
from collections import Counter

from _common import paths
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import protocol_path

SHARDS = 4
SOURCES = ("n5_f2_s2_c10", "n5_f2_test_c004_c10")
ROLES = ("train", "val", "test")


PARTS = {"s2": (SOURCES, ROLES), "s3": (("n5_f2_s3_c10", "n5_f2_front_c005_c10"), ("train", "val", "front_test"))}


def shard_name(k, part="s2"):
    return f"n5_f2_{part}x{SHARDS}_c10_p{k + 1}"


def read_source(queue_dir, campaign):
    """(matrix, {job_id: job}) of a source campaign; refuses one that has already started."""
    m = json.load(open(os.path.join(queue_dir, f"{campaign}_matrix.json")))
    db = sqlite3.connect(f"file:{os.path.join(queue_dir, campaign + '.sqlite')}?mode=ro", uri=True)
    rows = db.execute("SELECT job_id, status, job_json FROM jobs WHERE campaign=?", (campaign,)).fetchall()
    db.close()
    if any(s != "queued" for _, s, _ in rows):
        raise SystemExit(f"{campaign}: some jobs are not queued (already started)")
    jobs = {j: json.loads(t) for j, _, t in rows}
    if sorted(jobs) != sorted(r["job_id"] for r in m["jobs"]):
        raise SystemExit(f"{campaign}: queue and matrix hold different jobs")
    return m, jobs


def split(sources, shards=SHARDS, part="s2"):
    """sources: [(matrix, jobs)]. Returns (protocol_id, split_id, per shard the ordered [(job, matrix row)])."""
    metas = {(m["protocol_id"], m["split_id"]) for m, _ in sources}
    if len(metas) != 1:
        raise SystemExit(f"sources differ in protocol or split: {metas}")
    roles = PARTS[part][1]
    by_role = {r: [] for r in roles}
    for m, jobs in sources:
        for row in m["jobs"]:                       # matrix order = the seeded random order of the preparation
            by_role[row["role"]].append((jobs[row["job_id"]], row))
    if len({j["job_id"] for v in by_role.values() for j, _ in v}) != sum(map(len, by_role.values())):
        raise SystemExit("duplicated jobs between the sources")
    out = [[] for _ in range(shards)]
    offset = 0
    for role in roles:
        for i, item in enumerate(by_role[role]):    # round-robin; the offset spreads the remainders over the shards
            out[(i + offset) % shards].append(item)
        offset += len(by_role[role]) % shards
    for k, items in enumerate(out):
        seen, total, keyed = Counter(), Counter(row["role"] for _, row in items), []
        for job, row in items:
            seen[row["role"]] += 1
            keyed.append(((seen[row["role"]] - 0.5) / total[row["role"]], roles.index(row["role"]), job, row))
        out[k] = [({**job, "campaign": shard_name(k, part)}, row) for _, _, job, row in sorted(keyed, key=lambda x: x[:2])]
    return (*metas.pop(), out)


def write(queue_dir, protocol, protocol_id, split_id, shards, part="s2"):
    targets = [os.path.join(queue_dir, shard_name(k, part) + s) for k in range(len(shards)) for s in (".sqlite", "_matrix.json")]
    if any(os.path.exists(t) for t in targets):
        raise SystemExit("shard files already exist: nothing written")
    base = time.time()
    for k, items in enumerate(shards):
        name = shard_name(k, part)
        q = Queue(os.path.join(queue_dir, f"{name}.sqlite"))
        q.create_campaign(name, "D", "labeling")
        for i, (job, _) in enumerate(items):
            q.enqueue(job, protocol["status"], synthetic=False, now=base + i * 1e-3)
        q.db.close()
        json.dump({"campaign": name, "protocol_id": protocol_id, "split_id": split_id, "shard": k + 1, "shards": len(shards),
                   "sources": list(PARTS[part][0]), "jobs": [row for _, row in items]},
                  open(os.path.join(queue_dir, f"{name}_matrix.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--part", choices=sorted(PARTS), default="s2")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    sources = [read_source(p["queue"], c) for c in PARTS[a.part][0]]
    protocol_id, split_id, shards = split(sources, part=a.part)
    version = {j["train_protocol_version"] for _, jobs in sources for j in jobs.values()}
    prot = P.load(protocol_path(p["protocols"], version.pop()))
    if version or prot["protocol_id"] != protocol_id or prot["status"] != "frozen":
        raise SystemExit("the jobs need one frozen protocol, the same as in the matrices")
    for k, items in enumerate(shards):
        print(shard_name(k, a.part), len(items), "jobs", dict(Counter(row["role"] for _, row in items)))
    if a.check_only:
        print("check-only: nothing written")
        return
    write(p["queue"], prot, protocol_id, split_id, shards, a.part)
    print("written in", p["queue"])


if __name__ == "__main__":
    main()
