"""NSS-0B: NSS-v1a on the Apple GPU (MPS). Diagnostics, M1 smoke, M2 short training, M3 CPU/MPS parity.

    python scripts/factory/nss_mps_validation.py diag|m1|m2|m3|all

Writes data/factory/mps_validation/<test>.json. Rules:
- MPS only, never a silent CPU fallback: the run refuses PYTORCH_ENABLE_MPS_FALLBACK=1, so an operation without an
  MPS kernel raises instead of running on the CPU (every timing reported here is MPS time);
- the 12 architectures are P012 (label-free pilot selection, benchmark_factory.catalog.selection.pilot12);
- FP32; the networks are exactly NSS-v1a (no operation is changed for the Mac);
- M2 uses the test_only protocol nss_m2_mps_v1 and the real CIFAR-10 split 5c86936747a10ef7 (10k / 5k): its
  numbers are pipeline checks, never benchmark labels.
"""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time

from _common import paths, ROOT

import numpy as np
import torch

from benchmark_factory.catalog import store
from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.search_space.nss_v1a import NSSv1a
from benchmark_factory.trainer import protocol as P
from benchmark_factory.trainer.loop import Interrupted, train_and_validate

OUT = os.path.join(ROOT, "data", "factory", "mps_validation")
SPLIT_10K = "5c86936747a10ef7"
SHAPE = (3, 32, 32)


def guard():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise SystemExit("PYTORCH_ENABLE_MPS_FALLBACK=1 would hide CPU fallbacks; unset it")
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine")


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print("wrote", path)


def sync():
    torch.mps.synchronize()


def mem():
    return {"current_mb": torch.mps.current_allocated_memory() / 2 ** 20,
            "driver_mb": torch.mps.driver_allocated_memory() / 2 ** 20}


def pilot():
    p = paths()
    recs = store.read_batch(os.path.join(p["catalog"], "NSS-v1a", "P012.jsonl"))
    return recs


def data_10k():
    p = paths()
    man = load_manifest(p["splits"], SPLIT_10K)
    src = L.torchvision_source("cifar10", os.path.join(p["data"], "cifar10_data"))
    return man, src


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                 # noqa: BLE001
        return f"unavailable: {e}"


# ------------------------------------------------------------------ diagnostics

def diag():
    import torchvision
    info = {
        "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]), "machine": platform.machine(),
        "cpu_cores": os.cpu_count(), "perf_cores": sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "eff_cores": sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "unified_memory_gb": int(sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2 ** 30,
        "gpu": [l.strip() for l in sh(["system_profiler", "SPDisplaysDataType"]).splitlines()
                if any(k in l for k in ("Chipset Model", "Total Number of Cores", "Metal Support"))],
        "macos": platform.mac_ver()[0], "macos_build": sh(["sw_vers", "-buildVersion"]),
        "python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "recommended_max_memory_gb": (torch.mps.recommended_max_memory() / 2 ** 30
                                      if hasattr(torch.mps, "recommended_max_memory") else None),
    }
    # operator inventory of NSS-v1a: one forward+backward of every block type on MPS, without fallback
    from benchmark_factory.search_space import nss_v1a as N
    ops = {}
    dev = torch.device("mps")
    for op in N.NON_SKIP:
        for s in range(3):
            cin = N.BASE[s]
            H = 32 // 2 ** s
            m = N.block(op, cin, N.width(op, s)).to(dev)
            x = torch.randn(8, cin, H, H, device=dev, requires_grad=True)
            try:
                y = m(x)
                y.float().pow(2).mean().backward()
                sync()
                ok = bool(torch.isfinite(y).all().item() and torch.isfinite(x.grad).all().item())
                ops[f"{op}@stage{s}"] = "ok" if ok else "non-finite"
            except Exception as e:          # noqa: BLE001
                ops[f"{op}@stage{s}"] = f"{type(e).__name__}: {str(e)[:200]}"
    info["operator_check"] = ops
    info["operators_ok"] = all(v == "ok" for v in ops.values())
    # the module types inside the blocks (what MPS must support)
    kinds = set()
    for op in N.NON_SKIP:
        for mod in N.block(op, 32, N.width(op, 0)).modules():
            kinds.add(type(mod).__name__)
    info["module_types"] = sorted(kinds)
    save("diag", info)
    return info


# ------------------------------------------------------------------ M1 smoke

def m1(n_images=512, batch=128):
    space = NSSv1a()
    man, src = data_10k()
    Xt, yt, _, _ = L.arrays_for(src, man)
    dev = torch.device("mps")
    out = []
    for r in pilot():
        rec = {"arch_id": r["arch_id"], "role": r["pilot_role"], "mflops": r["static"]["flops"] / 1e6,
               "mparams": r["static"]["params"] / 1e6, "depths": r["static"]["depths"]}
        try:
            torch.mps.empty_cache()
            m0 = mem()
            model = space.build(r["spec"], SHAPE, 10, seed=0)
            rec["params_equal_f0"] = sum(p.numel() for p in model.parameters()) == r["static"]["params"]
            model = model.to(dev).train()
            opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
            crit = torch.nn.CrossEntropyLoss()
            loader = L.EpochLoader(Xt[:n_images], yt[:n_images], man["normalization"], batch, True,
                                   "standard_crop_flip", 0, "m1")
            loader.set_epoch(1)
            steps, peak = [], 0.0
            before = [p.detach().clone() for p in model.parameters()]
            finite = True
            gnorms = []
            for x, y in loader:
                x, y = x.to(dev), y.to(dev)
                sync()
                t0 = time.perf_counter()
                logits = model(x)
                loss = crit(logits, y)
                opt.zero_grad()
                loss.backward()
                g = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters() if p.grad is not None))
                opt.step()
                sync()
                steps.append(time.perf_counter() - t0)
                peak = max(peak, mem()["driver_mb"])
                finite &= bool(torch.isfinite(logits).all().item() and torch.isfinite(loss).item()
                               and torch.isfinite(g).item())
                gnorms.append(float(g.item()))
            changed = any(not torch.equal(a, b.detach()) for a, b in zip(before, model.parameters()))
            rec.update(status="ok" if finite and changed and min(gnorms) > 0 else "fail", finite=finite,
                       params_updated=changed, grad_norm_min=min(gnorms), grad_norm_max=max(gnorms),
                       steps=len(steps), step_s_first=steps[0], step_s_median_rest=float(np.median(steps[1:])),
                       train_img_per_s=batch / float(np.median(steps[1:])), driver_mem_peak_mb=peak,
                       driver_mem_before_mb=m0["driver_mb"], loss_last=float(loss.item()))
        except Exception as e:              # noqa: BLE001
            rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
        print(rec["role"], rec.get("status"), f"{rec.get('step_s_median_rest', float('nan')):.3f}s/step",
              f"{rec.get('driver_mem_peak_mb', 0):.0f}MB")
        out.append(rec)
        del model
    save("m1", {"n_images": n_images, "batch": batch, "precision": "fp32", "device": "mps", "archs": out,
                "all_ok": all(r.get("status") == "ok" for r in out)})
    return out


# ------------------------------------------------------------------ M2 short training

def m2():
    space = NSSv1a()
    man, src = data_10k()
    prot = P.load(os.path.join(paths()["protocols"], "nss_m2_mps_v1.yaml"))
    recs = {r["pilot_role"]: r for r in pilot()}
    chosen = ["q0.10", "q0.50", "q0.90"]
    ck_root = os.path.join(OUT, "m2_checkpoints")
    res = []
    for role in chosen:
        r = recs[role]
        model = space.build(r["spec"], SHAPE, 10, seed=1)
        tl, vl = L.make_loaders(src, man, prot, 1)
        eid = f"m2-{r['arch_id']}"
        torch.mps.empty_cache()
        t0 = time.time()
        o = train_and_validate(model, tl, vl, prot, eid, device="mps", ckpt_root=None)
        res.append({"role": role, "arch_id": r["arch_id"], "mflops": r["static"]["flops"] / 1e6,
                    "wall_s": time.time() - t0, "curves": o["curves"], "metrics": o["metrics"],
                    "driver_mem_mb_end": mem()["driver_mb"]})
        c = o["curves"]
        print(role, [round(a, 1) for a in c["val_accuracy"]], [round(t, 1) for t in c["epoch_time_s"]])
    # checkpoint / resume on MPS: interrupt q0.50 after epoch 2, resume, compare with the continuous run
    r = recs["q0.50"]
    eid = f"m2-resume-{r['arch_id']}"
    import shutil
    shutil.rmtree(ck_root, ignore_errors=True)
    tl, vl = L.make_loaders(src, man, prot, 1)
    try:
        train_and_validate(space.build(r["spec"], SHAPE, 10, seed=1), tl, vl, prot, eid, device="mps",
                           ckpt_root=ck_root, stop_after_epoch=2)
    except Interrupted:
        pass
    torch.manual_seed(12345)                         # perturb global RNG: the resume must not depend on it
    tl, vl = L.make_loaders(src, man, prot, 1)
    o = train_and_validate(space.build(r["spec"], SHAPE, 10, seed=999), tl, vl, prot, eid, device="mps",
                           ckpt_root=ck_root)
    cont = next(x for x in res if x["role"] == "q0.50")["curves"]
    resume = {"resumed": o["resumed"], "segments": len(o["segments_s"]),
              "epochs_completed": len(o["curves"]["train_loss"]),
              "first2_train_loss_equal": o["curves"]["train_loss"][:2] == cont["train_loss"][:2],
              "val_acc_continuous": cont["val_accuracy"], "val_acc_resumed": o["curves"]["val_accuracy"],
              "max_abs_val_acc_diff_pp": float(np.max(np.abs(np.array(cont["val_accuracy"]) -
                                                             np.array(o["curves"]["val_accuracy"]))))}
    print("resume", resume)
    ok = all(np.isfinite(x["curves"]["train_loss"]).all() and np.isfinite(x["curves"]["val_loss"]).all()
             for x in res)
    save("m2", {"protocol": prot, "split_id": SPLIT_10K, "archs": res, "resume": resume, "finite": bool(ok),
                "note": "pipeline check on MPS fp32; not a benchmark label"})


# ------------------------------------------------------------------ M3 parity

def m3():
    space = NSSv1a()
    man, src = data_10k()
    Xt, yt, _, _ = L.arrays_for(src, man)
    recs = {r["pilot_role"]: r for r in pilot()}
    out = []
    for role in ("q0.10", "q0.50", "all_mbconv3_w", "all_dwsep3_w"):
        r = recs[role]
        cpu = space.build(r["spec"], SHAPE, 10, seed=3)
        mps = copy.deepcopy(cpu).to("mps")
        sd_c, sd_m = cpu.state_dict(), {k: v.cpu() for k, v in mps.state_dict().items()}
        same_params = all(torch.equal(sd_c[k], sd_m[k]) for k in sd_c)
        struct = [type(m).__name__ for m in cpu.modules()] == [type(m).__name__ for m in mps.modules()]
        loader = L.EpochLoader(Xt[:128], yt[:128], man["normalization"], 128, False, "none", 0, "m3")
        x, y = next(iter(loader))
        cpu.eval(); mps.eval()
        with torch.no_grad():
            a, b = cpu(x), mps(x.to("mps")).cpu()
        fwd_rel = float((a - b).double().norm() / a.double().norm())
        cpu.train(); mps.train()
        oc = torch.optim.SGD(cpu.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        om = torch.optim.SGD(mps.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        crit = torch.nn.CrossEntropyLoss()
        lc = crit(cpu(x), y); lm = crit(mps(x.to("mps")), y.to("mps"))
        oc.zero_grad(); om.zero_grad(); lc.backward(); lm.backward()
        gc = torch.cat([p.grad.flatten() for p in cpu.parameters()]).double()      # fp64 reduction: an fp32
        gm = torch.cat([p.grad.flatten().cpu() for p in mps.parameters()]).double()  # cosine of 5M terms drifts
        cos = float(torch.nn.functional.cosine_similarity(gc, gm, dim=0))
        oc.step(); om.step()
        pc = torch.cat([p.detach().flatten() for p in cpu.parameters()]).double()
        pm = torch.cat([p.detach().flatten().cpu() for p in mps.parameters()]).double()
        rec = {"role": role, "arch_id": r["arch_id"], "params_identical_at_init": same_params,
               "structure_identical": struct, "params_equal_f0": sum(p.numel() for p in cpu.parameters()) == r["static"]["params"],
               "flops_f0": r["static"]["flops"], "forward_eval_rel_l2": fwd_rel,
               "loss_abs_diff": abs(float(lc) - float(lm)), "grad_cosine": cos,
               "param_rel_l2_after_step": float((pc - pm).norm() / pc.norm())}
        rec["within_tolerance"] = bool(same_params and struct and fwd_rel <= 1e-3 and rec["loss_abs_diff"] <= 1e-3
                                       and cos >= 0.999 and rec["param_rel_l2_after_step"] <= 1e-4)
        print(rec)
        out.append(rec)
    save("m3", {"tolerances": {"forward_eval_rel_l2": 1e-3, "loss_abs_diff": 1e-3, "grad_cosine_min": 0.999,
                               "param_rel_l2_after_step": 1e-4},
                "archs": out, "all_within_tolerance": all(r["within_tolerance"] for r in out)})


def m4():
    """F1 recipe (25 epochs) on the 12 pilot architectures, fp32 on MPS: ranking signal before any spending."""
    space = NSSv1a()
    man, src = data_10k()
    prot = P.load(os.path.join(paths()["protocols"], "nss_m4_mps_f1fp32_v1.yaml"))
    path = os.path.join(OUT, "m4.json")
    done = json.load(open(path)) if os.path.exists(path) else {"archs": []}
    have = {x["arch_id"] for x in done["archs"]}
    for r in pilot():
        if r["arch_id"] in have:
            continue
        torch.mps.empty_cache()
        tl, vl = L.make_loaders(src, man, prot, 1)
        t0 = time.time()
        o = train_and_validate(space.build(r["spec"], SHAPE, 10, seed=1), tl, vl, prot, f"m4-{r['arch_id']}",
                               device="mps")
        done["archs"].append({"role": r["pilot_role"], "arch_id": r["arch_id"], "mflops": r["static"]["flops"] / 1e6,
                              "mparams": r["static"]["params"] / 1e6, "wall_s": time.time() - t0,
                              "curves": o["curves"], "metrics": o["metrics"]})
        done.update(protocol=prot, split_id=SPLIT_10K, note="MPS fp32 rehearsal of F1; not a benchmark label")
        save("m4", done)
        print(r["pilot_role"], round(o["metrics"]["val_accuracy"], 2), round(time.time() - t0), "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["diag", "m1", "m2", "m3", "m4", "all"])
    a = ap.parse_args()
    guard()
    for t in (["diag", "m1", "m3", "m2"] if a.test == "all" else [a.test]):
        {"diag": diag, "m1": m1, "m2": m2, "m3": m3, "m4": m4}[t]()


if __name__ == "__main__":
    main()
