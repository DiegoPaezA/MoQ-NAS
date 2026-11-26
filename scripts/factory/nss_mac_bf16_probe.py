"""Timing of the long-training recipe in bf16 on the Apple GPU (MPS), for planning. Three architectures that already have an F3
time on the rented GPU (fastest, middle, slowest) are trained EPOCHS epochs with the F3 recipe (only epochs, warmup, window and
status change: test_only, so nothing here is a benchmark label), with the GPU-resident loader after checking its parity on
this device. The middle one also runs twice (repeatability) and once interrupted and resumed. Validation split only.

    python scripts/factory/nss_mac_bf16_probe.py

Writes data/factory/mps_validation/f3_bf16_probe.json; refuses to overwrite it.
"""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
import yaml
from _common import paths, ROOT

from benchmark_factory.catalog import store
from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.search_space.nss_v1a import NSSv1a
from benchmark_factory.trainer import protocol as P
from benchmark_factory.trainer.loop import Interrupted, train_and_validate
from loader_parity import compare

OUT = os.path.join(ROOT, "data", "factory", "mps_validation", "f3_bf16_probe.json")
SPLIT = "ea3844160e489f07"
EPOCHS = 4
SHAPE = (3, 32, 32)


def main():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1" or not torch.backends.mps.is_available():
        sys.exit("needs the Apple GPU without CPU fallback")
    if os.path.exists(OUT):
        sys.exit("output exists, not overwritten: " + OUT)
    p = paths()
    recipe = yaml.safe_load(open(os.path.join(p["protocols"], "nss_f3_cifar10_v1.yaml")))
    prot = P.from_dict({**recipe, "name": "nss_mac_probe_bf16", "status": "test_only", "epochs": EPOCHS,
                        "eval_window": EPOCHS, "warmup_epochs": 1})
    man = load_manifest(p["splits"], SPLIT)
    src = L.torchvision_source("cifar10", os.path.join(p["data"], "cifar10_data"))
    Xt, yt, Xv, yv = L.arrays_for(src, man)
    parity = compare(Xt, yt, Xv, yv, man["normalization"], prot["batch_size"], prot["eval_batch_size"], prot["augmentation"],
                     "mps", epochs=(1, 2))
    if parity["mismatches"]:
        sys.exit(f"the GPU loader differs from the reference loader: {parity['mismatches'][:3]}")
    print("loader parity: equal in", parity["batches"], "batches", flush=True)

    root = os.path.join(p["catalog"], "NSS-v1a")
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003") for r in store.read_batch(os.path.join(root, f"{b}.jsonl"))}
    rented = sorted(json.load(open(os.path.join(os.path.dirname(p["queue"]), "analysis", "n5_calibration_f3_c10.json")))["rows"],
                    key=lambda r: r["wall_s"])
    chosen = {"fast": rented[0], "middle": rented[len(rented) // 2], "slow": rented[-1]}
    space = NSSv1a()

    def run(arch, tag, ckpt_root, stop=None, seed=1):
        model = space.build(recs[arch]["spec"], SHAPE, 10, seed=seed)
        tl, vl = L.make_loaders(src, man, prot, 1, device="mps")
        torch.mps.empty_cache()
        t0 = time.time()
        try:
            o = train_and_validate(model, tl, vl, prot, f"probe-{tag}-{arch}", device="mps", ckpt_root=ckpt_root,
                                   stop_after_epoch=stop)
        except Interrupted:
            return None
        o["total_s"] = time.time() - t0
        o["driver_mem_mb"] = torch.mps.driver_allocated_memory() / 2 ** 20
        return o

    out = {"protocol": prot, "split_id": SPLIT, "torch": torch.__version__, "loader_parity_batches": parity["batches"],
           "note": "timing on the Apple GPU; not benchmark labels", "archs": {}}
    tmp = tempfile.mkdtemp(prefix="nss_probe_")
    try:
        for role, row in chosen.items():
            a = row["arch_id"]
            o = run(a, "full", os.path.join(tmp, "full"))
            c = o["curves"]
            epoch = float(np.median(c["epoch_time_s"][1:]))                       # the first epoch includes the warm-up of MPS
            overhead = max(0.0, (o["wall_s"] - sum(c["epoch_time_s"])) / EPOCHS)  # checkpoints
            out["archs"][role] = {"arch_id": a, "mflops": row["flops"] / 1e6, "rented_f3_wall_s": row["wall_s"], "curves": c,
                                  "epoch_s": epoch, "overhead_s_per_epoch": overhead, "driver_mem_mb": o["driver_mem_mb"],
                                  "projected_200_epochs_s": 200 * (epoch + overhead),
                                  "mac_over_rented": 200 * (epoch + overhead) / row["wall_s"]}
            r = out["archs"][role]
            print(role, a, "epoch_s", [round(t, 1) for t in c["epoch_time_s"]], "200 epochs", round(r["projected_200_epochs_s"] / 60, 1),
                  "min | ratio", round(r["mac_over_rented"], 2), "| val", [round(v, 1) for v in c["val_accuracy"]], flush=True)
        a = chosen["middle"]["arch_id"]
        first = out["archs"]["middle"]["curves"]
        again = run(a, "again", os.path.join(tmp, "again"))["curves"]
        run(a, "cut", os.path.join(tmp, "cut"), stop=2)
        torch.manual_seed(12345)                                                  # the resume must not depend on it
        resumed = run(a, "cut", os.path.join(tmp, "cut"), seed=999)
        def gap(c):
            return {"max_val_acc_diff_pp": float(np.max(np.abs(np.subtract(c["val_accuracy"], first["val_accuracy"])))),
                    "max_train_loss_diff": float(np.max(np.abs(np.subtract(c["train_loss"], first["train_loss"])))),
                    "val_accuracy": c["val_accuracy"]}
        out["repeat"] = gap(again)
        out["resume"] = {**gap(resumed["curves"]), "resumed": resumed["resumed"], "epochs": len(resumed["curves"]["train_loss"])}
        print("repeat", out["repeat"], "\nresume", out["resume"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
