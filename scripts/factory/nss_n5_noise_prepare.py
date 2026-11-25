"""Prepare the label-noise measurement of F1 (CIFAR-10) WITHOUT running anything: 60 architectures drawn at random (seed 2033) from
the 1500 labeled ones (N4 + C003), each retrained with training seeds 2 and 3 under the same protocol and split as their seed-1 label.
Purpose: measure the between-seed sd of the F1 label on many architectures (N3 had 7) to judge the A4/A6 floors of the surrogate plan.
It changes no existing label.

    python scripts/factory/nss_n5_noise_prepare.py [--campaign n5_noise_f1_c10]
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

CAMPAIGN = "n5_noise_f1_c10"
SPLIT = "5c86936747a10ef7"
PROTOCOL = "nss_pilot_f1_cifar10_v1"
PICK_SEED, N_ARCH, SEEDS = 2033, 60, (2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    labeled = {r["arch_id"]: r for f in ("n4_catalog_c10.json", "n5_c003_f1_c10.json") for r in json.load(open(os.path.join(ana, f)))["rows"]}
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003") for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl"))}
    pick = random.Random(PICK_SEED).sample(sorted(labeled), N_ARCH)
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    os.makedirs(p["queue"], exist_ok=True)
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    q.create_campaign(a.campaign, "D", "labeling")
    jobs = [(make_job(recs[i], m, prot, s, a.campaign, "D", recs[i]["static"]["input_resolution"]), i, s) for i in pick for s in SEEDS]
    new = sum(q.enqueue(j, prot["status"], synthetic=False) for j, _, _ in jobs)
    rows = [{"job_id": j["job_id"], "arch_id": i, "role": labeled[i]["role"], "seed": s, "seed1_acc": labeled[i]["acc"]} for j, i, s in jobs]
    out = os.path.join(p["queue"], f"{a.campaign}_matrix.json")
    json.dump({"campaign": a.campaign, "protocol_id": prot["protocol_id"], "split_id": SPLIT, "pick_seed": PICK_SEED, "jobs": rows}, open(out, "w"), indent=1)
    print(f"{len(jobs)} jobs ({new} new), {len(pick)} architectures; counts {q.counts(a.campaign)}")
    print("matrix", out)


if __name__ == "__main__":
    main()
