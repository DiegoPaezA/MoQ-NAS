"""Prepare the N3 pilot queue (26 jobs) WITHOUT running anything: 12 pilot architectures (P012) x seed 1, plus seeds
2 and 3 for the 7 marked ``pilot_seed_repeats``; CIFAR-10 10k/5k split 5c86936747a10ef7; protocol
nss_pilot_f1_cifar10_v1 (frozen, bf16). job_id = eval_id(arch_id, dataset, split_id, resolution, fidelity, protocol_id,
training_seed): enqueueing twice adds nothing.

    python scripts/factory/nss_n3_prepare.py [--base <factory root>]
"""
import argparse
import json
import os

from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path

CAMPAIGN = "n3_pilot_c10"
SPLIT = "5c86936747a10ef7"
PROTOCOL = "nss_pilot_f1_cifar10_v1"


def jobs(p, campaign=CAMPAIGN):
    recs = store.read_batch(os.path.join(p["catalog"], "NSS-v1a", "P012.jsonl"))
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    out = []
    for r in recs:
        for s in ([1, 2, 3] if r["pilot_seed_repeats"] else [1]):
            out.append((make_job(r, m, prot, s, campaign, "D", r["static"]["input_resolution"]), prot, r))
    return out, prot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN, help="same 26 jobs under another campaign name (e.g. the unattended-run test)")
    a = ap.parse_args()
    CAMPAIGN_ = a.campaign
    p = paths(a.base) if a.base else paths()
    js, prot = jobs(p, CAMPAIGN_)
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{CAMPAIGN_}.sqlite"))
    q.create_campaign(CAMPAIGN_, "D", "labeling")
    new = sum(q.enqueue(j, prot["status"], synthetic=False) for j, _, _ in js)
    rows = [{"job_id": j["job_id"], "arch_id": j["arch_id"], "role": r["pilot_role"], "seed": j["training_seed"],
             "mflops": r["static"]["flops"] / 1e6} for j, _, r in js]
    out = os.path.join(p["queue"], f"{CAMPAIGN_}_matrix.json")
    json.dump({"campaign": CAMPAIGN_, "protocol_id": prot["protocol_id"], "split_id": SPLIT, "jobs": rows},
              open(out, "w"), indent=1)
    print(f"{len(js)} jobs ({new} new), {len({r['arch_id'] for r in rows})} architectures; counts {q.counts(CAMPAIGN_)}")
    print("matrix", out)


if __name__ == "__main__":
    main()
