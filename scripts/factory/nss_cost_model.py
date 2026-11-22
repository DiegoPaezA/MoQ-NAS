"""NSS cost model (NSS_cost_model.md): GPU-hours and USD per phase from MEASURED Mac epoch times (M4, F1 recipe,
FP32 MPS) scaled by an explicit, unmeasured CUDA speed-up range, and from the live vast.ai price snapshot.
Every output is an estimate to be replaced by the N3 throughput measured on the rented GPU.

    python scripts/factory/nss_cost_model.py [--out data/factory/cost_model_v1.json]
"""
import argparse
import json
import os
import statistics as st

from _common import ROOT

SPEEDUP = {"pessimistic": 1.0, "central": 2.5, "optimistic": 5.0}   # CUDA bf16 (RTX 4090) vs M5 Pro MPS FP32; NOT measured
OVERHEAD_S = 60.0               # per job: build, data load, checkpoint writes, queue (unmeasured on CUDA)
EFFICIENCY = 0.85               # share of billed time spent on jobs (start-up, sync, idle tail)
F_TRAIN = {"F1": 10_000, "F2": 45_000, "F3": 45_000, "F4": 50_000}
F_EPOCHS = {"F1": 25, "F2": 50, "F3": 200, "F4": 200}
VAL = 5_000
PLAN = {   # (fidelity, jobs) per phase
    "N3 pilot (C10)": [("F1", 26)],
    "N4 C10 F1 catalog 500": [("F1", 500)],
    "N4b C10 active block 100": [("F1", 100)],
    "N5 C10 F2 calibration 60": [("F2", 60)],
    "C100 F1 300": [("F1", 300)],
    "C100 F2 30": [("F2", 30)],
    "N9 C10 F3 24x3": [("F3", 72)],
    "N9 C100 F3 16x3": [("F3", 48)],
    "F4 C10 5x3": [("F4", 15)],
    "F4 C100 5x3": [("F4", 15)],
}


def mac_epoch_model(m4):
    """Per-architecture train seconds per training image and val seconds per image (Mac, FP32)."""
    out = []
    for a in m4["archs"]:
        c = a["curves"]
        tr = st.median(c["train_time_s"][1:]) / F_TRAIN["F1"]
        va = st.median(c["val_time_s"][1:]) / VAL
        out.append({"role": a["role"], "train_s_per_img": tr, "val_s_per_img": va, "val_acc": a["metrics"]["val_accuracy"]})
    return out


def job_seconds(per_img, fid, speedup):
    e = F_EPOCHS[fid]
    return (e * (per_img["train_s_per_img"] * F_TRAIN[fid] + per_img["val_s_per_img"] * VAL)) / speedup + OVERHEAD_S


def measured_model(an, price, store):
    """Cost model v2: per-epoch CUDA seconds MEASURED in N3 (F1 recipe, 45k train + 5k val, bf16, RTX 4090, shared host).
    Scenarios are quantiles of the 26 measured jobs (optimistic p25, central mean, pessimistic p90). The epoch time is
    architecture-independent within noise (data-loader bound), so it is applied to every fidelity with its epochs."""
    rows = an["rows"]
    ep = sorted(r["epoch_s_median"] for r in rows)
    q = lambda p: ep[min(len(ep) - 1, int(p * len(ep)))]  # noqa: E731
    per_epoch = {"optimistic": q(0.25), "central": st.mean(ep), "pessimistic": q(0.90)}
    overhead = st.mean(r["overhead_s"] for r in rows)
    startup_h = 6 / 60   # per campaign: boot + torch install + preflight (measured ~4 min, +boot margin)
    res = {"assumptions": {"per_epoch_s_cuda_45k": per_epoch, "overhead_s_per_job": overhead, "startup_h_per_campaign": startup_h,
                           "billing_efficiency": EFFICIENCY, "price_usd_h": price, "source": "n3_pilot_c10 (26 jobs)"}, "phases": {}}
    for name, items in PLAN.items():
        row = {}
        for sc, e in per_epoch.items():
            secs = sum(n * (F_EPOCHS[fid] * e + overhead) for fid, n in items)
            h = secs / 3600 / EFFICIENCY + startup_h
            row[sc] = {"gpu_h": h, "usd": h * price + store * 40 * h / 720}
        res["phases"][name] = row
    res["total"] = {sc: {"gpu_h": sum(r[sc]["gpu_h"] for r in res["phases"].values()),
                         "usd": sum(r[sc]["usd"] for r in res["phases"].values())} for sc in per_epoch}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", default=None, help="path of the N3 analysis json: writes cost_model_v2.json instead of v1")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "factory", "cost_model_v1.json"))
    a = ap.parse_args()
    if a.measured:
        an = json.load(open(a.measured))
        res = measured_model(an, 0.4289, 0.20)
        out = os.path.join(ROOT, "data", "factory", "cost_model_v2.json")
        json.dump(res, open(out, "w"), indent=1)
        print("assumptions:", json.dumps(res["assumptions"]))
        for n, r in res["phases"].items():
            print(f"{n:28s} " + "  ".join(f"{sc[:4]} {r[sc]['gpu_h']:6.1f} h {r[sc]['usd']:6.2f} $" for sc in r))
        print(f"{'TOTAL':28s} " + "  ".join(f"{sc[:4]} {res['total'][sc]['gpu_h']:6.1f} h {res['total'][sc]['usd']:6.2f} $" for sc in res["total"]))
        return
    m4 = json.load(open(os.path.join(ROOT, "data", "factory", "mps_validation", "m4.json")))
    snap = json.load(open(os.path.join(ROOT, "data", "factory", "vast", "offers_snapshot_2026-11-18.json")))
    per = mac_epoch_model(m4)
    # catalog mix: the pilot 12 span the catalog's cost range, but 3 are extremes outside it (all_*); the catalog is
    # represented by the 9 quantile architectures (q0.02..q0.98), each weighted equally (they are FLOPs quantiles).
    cat = [p for p in per if p["role"].startswith("q")]
    pilot = per
    g = [o for o in snap["offers"] if o["gpu_name"] == "RTX 4090"]
    price = st.median(o["dph_total"] for o in g)
    store = st.median(o.get("storage_cost", 0) for o in g)
    res = {"assumptions": {"speedup_vs_mac": SPEEDUP, "overhead_s_per_job": OVERHEAD_S, "billing_efficiency": EFFICIENCY,
                           "price_usd_h_rtx4090_median": price, "storage_usd_gb_month_median": store,
                           "disk_gb": 40, "source_prices": "offers_snapshot_2026-11-18.json"},
           "mac_per_arch": per, "phases": {}}
    for name, items in PLAN.items():
        row = {}
        for sc, sp in SPEEDUP.items():
            secs = 0.0
            for fid, n in items:
                pool = pilot if name.startswith("N3") else cat
                secs += n * st.mean(job_seconds(p, fid, sp) for p in pool)
            h = secs / 3600 / EFFICIENCY
            row[sc] = {"gpu_h": h, "usd": h * price + store * 40 * h / 720}
        res["phases"][name] = row
    tot = {sc: {"gpu_h": sum(r[sc]["gpu_h"] for r in res["phases"].values()),
                "usd": sum(r[sc]["usd"] for r in res["phases"].values())} for sc in SPEEDUP}
    res["total"] = tot
    json.dump(res, open(a.out, "w"), indent=1)
    for k, r in res["phases"].items():
        print(f"{k:28s}", "  ".join(f"{sc[:4]} {r[sc]['gpu_h']:7.1f} h {r[sc]['usd']:7.2f} $" for sc in SPEEDUP))
    print(f"{'TOTAL':28s}", "  ".join(f"{sc[:4]} {tot[sc]['gpu_h']:7.1f} h {tot[sc]['usd']:7.2f} $" for sc in SPEEDUP))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
