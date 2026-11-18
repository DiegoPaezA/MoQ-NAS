"""Throughput probe on the 45k development pool (F2/F3 cost estimate). NOT a label: a few hundred steps per
architecture, timings only, written to data/factory/probes/<device>_<campaign>.json.

    python scripts/factory/nss_throughput_probe.py --device cuda --precision bf16 --steps 120 [--archs P012]
"""
import argparse
import json
import os
import time

from _common import paths, ROOT

import torch

from benchmark_factory.catalog import store
from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.search_space.nss_v1a import NSSv1a

SPLIT_45K = "ea3844160e489f07"


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="probe")
    a = ap.parse_args()
    p = paths()
    dev = torch.device(a.device)
    man = load_manifest(p["splits"], SPLIT_45K)
    src = L.torchvision_source("cifar10", os.path.join(p["data"], "cifar10_data"))
    Xt, yt, Xv, yv = L.arrays_for(src, man)
    space = NSSv1a()
    dt = torch.bfloat16 if a.precision == "bf16" else torch.float32
    out = []
    for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", "P012.jsonl")):
        model = space.build(r["spec"], (3, 32, 32), 10, seed=0).to(dev).train()
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
        crit = torch.nn.CrossEntropyLoss()
        ld = L.EpochLoader(Xt, yt, man["normalization"], a.batch, True, "standard_crop_flip", 0, "probe")
        it, times, data_t = iter(ld), [], 0.0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for k in range(a.steps):
            t0 = time.perf_counter()
            x, y = next(it)
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            t1 = time.perf_counter()
            with torch.autocast(dev.type, dtype=dt, enabled=a.precision == "bf16"):
                loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sync(dev)
            t2 = time.perf_counter()
            if k >= 10:
                times.append(t2 - t0); data_t += t1 - t0
        st = sorted(times)[len(times) // 2]
        steps_epoch = (len(yt) + a.batch - 1) // a.batch
        rec = {"role": r["pilot_role"], "arch_id": r["arch_id"], "mflops": r["static"]["flops"] / 1e6,
               "step_s_median": st, "data_share": data_t / sum(times), "img_per_s": a.batch / st,
               "train_epoch_45k_s_est": st * steps_epoch,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None}
        print(rec, flush=True)
        out.append(rec)
        del model
    os.makedirs(os.path.join(ROOT, "data", "factory", "probes"), exist_ok=True)
    path = os.path.join(ROOT, "data", "factory", "probes", f"{a.device}_{a.precision}_{a.tag}.json")
    json.dump({"device": a.device, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else a.device,
               "precision": a.precision, "batch": a.batch, "steps": a.steps, "split_id": SPLIT_45K,
               "note": "timings only; not a label", "archs": out}, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
