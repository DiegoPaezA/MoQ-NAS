"""Bit-for-bit parity of the GPU-resident loader against the reference CPU loader, on the device that will train.

    python scripts/factory/loader_parity.py --device cuda --dataset cifar10 --protocol nss_pilot_f1_cifar10_v1 [--epochs 1 2 3 25]

Compares, batch by batch with torch.equal, the training batches (with the protocol's augmentation, several epochs and
seeds) and the full validation set. Writes data/factory/GPU_LOADER_OK (all equal) or GPU_LOADER_MISMATCH (details) and exits
0/1. run_worker.py uses the GPU loader only if GPU_LOADER_OK exists, so a mismatch can only cost speed, never correctness.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

from _common import ROOT, FACTORY

sys.path.insert(0, ROOT)
from benchmark_factory.datasets import loaders as L  # noqa: E402
from benchmark_factory.trainer import protocol as P  # noqa: E402


def compare(Xt, yt, Xv, yv, norm, bs_train, bs_eval, aug, device, epochs=(1, 2, 3), seeds=(1, 2), tag="parity"):
    """Returns {"batches": n, "mismatches": [..]} comparing the reference and the resident loaders."""
    n, bad = 0, []
    for kind, (X, y, bs, shuffle, a) in {"train": (Xt, yt, bs_train, True, aug), "val": (Xv, yv, bs_eval, False, "none")}.items():
        for seed in seeds:
            ref = L.EpochLoader(X, y, norm, bs, shuffle, a, seed, f"{tag}:{kind}")
            res = L.EpochLoader(X, y, norm, bs, shuffle, a, seed, f"{tag}:{kind}", device=device)
            for ep in epochs if shuffle else (1,):
                ref.set_epoch(ep); res.set_epoch(ep)
                for i, ((xr, yr), (xg, yg)) in enumerate(zip(ref, res)):
                    n += 1
                    if not (torch.equal(xr, xg.cpu()) and torch.equal(yr, yg.cpu())):
                        bad.append({"kind": kind, "seed": seed, "epoch": ep, "batch": i,
                                    "max_abs_diff": float((xr - xg.cpu()).abs().max())})
                        if len(bad) >= 20:
                            return {"batches": n, "mismatches": bad}
    return {"batches": n, "mismatches": bad}


def data_epoch_seconds(X, y, norm, bs, aug, device, repeats=3):
    """Best-of-`repeats` seconds to iterate one training epoch of batches (data only; no model)."""
    ld = L.EpochLoader(X, y, norm, bs, True, aug, 1, "speed", device=device)
    best = []
    for ep in range(1, repeats + 1):
        ld.set_epoch(ep)
        t0 = time.time()
        for _ in ld:
            pass
        if device and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elif device and str(device) == "mps":
            torch.mps.synchronize()
        best.append(time.time() - t0)
    return min(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--protocol", default="nss_pilot_f1_cifar10_v1")
    ap.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3, 25])
    ap.add_argument("--base", default=FACTORY)
    ap.add_argument("--synthetic", action="store_true", help="synthetic arrays (local test of the script itself)")
    a = ap.parse_args()
    prot = P.load(os.path.join(ROOT, "benchmark_configs", "factory", "protocols", a.protocol + ".yaml"))
    if a.synthetic:
        src = L.synthetic_source(n=600, num_classes=4, hw=32, seed=0)
        import numpy as np
        X, y = src["pool"]
        tr, va = np.arange(0, 480), np.arange(480, 600)
        norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        Xt, yt, Xv, yv = X[tr], y[tr], X[va], y[va]
    else:
        mans = [json.load(open(f)) for f in glob.glob(os.path.join(a.base, "splits", "*.json"))]
        man = [m for m in mans if m["dataset_id"] == a.dataset][0]
        src = L.torchvision_source(a.dataset, os.path.join(ROOT, "datasets"))
        Xt, yt, Xv, yv = L.arrays_for(src, man)
        norm = man["normalization"]
    t0 = time.time()
    r = compare(Xt, yt, Xv, yv, norm, prot["batch_size"], prot["eval_batch_size"], prot["augmentation"], a.device, tuple(a.epochs))
    speed = {}
    if not r["mismatches"]:
        ref_s = data_epoch_seconds(Xt, yt, norm, prot["batch_size"], prot["augmentation"], None)
        res_s = data_epoch_seconds(Xt, yt, norm, prot["batch_size"], prot["augmentation"], a.device)
        speed = {"data_epoch_s_reference": round(ref_s, 3), "data_epoch_s_resident": round(res_s, 3), "speedup": round(ref_s / res_s, 2)}
    rep = {"device": a.device, **speed, "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None, "torch": torch.__version__,
           "protocol": a.protocol, "epochs": a.epochs, "seconds": round(time.time() - t0, 1), **r, "equal": not r["mismatches"]}
    flag = os.path.join(a.base, "GPU_LOADER_OK" if rep["equal"] else "GPU_LOADER_MISMATCH")
    for f in ("GPU_LOADER_OK", "GPU_LOADER_MISMATCH"):
        if os.path.exists(os.path.join(a.base, f)):
            os.remove(os.path.join(a.base, f))
    os.makedirs(a.base, exist_ok=True)
    json.dump(rep, open(flag, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "mismatches"}), "mismatches:", len(r["mismatches"]))
    if rep["equal"] and speed.get("speedup", 0) < 1.2:
        print("note: identical but not faster (speedup < 1.2): run_worker will keep the reference loader")
    sys.exit(0 if rep["equal"] else 1)


if __name__ == "__main__":
    main()
