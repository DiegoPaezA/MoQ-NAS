"""N3 pilot analysis (NSS_N3_results.md): real CUDA timings vs the cost-model assumptions, and the pilot's validation
accuracy vs the Mac M4 run. Reads only the backed-up results of the campaign (no labels beyond the validation split).

    python scripts/factory/nss_n3_analysis.py [--instance 62023119]
"""
import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

from _common import ROOT


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = rk(x), rk(y); ma, mb = st.mean(a), st.mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return num / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="62023119")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "factory", "analysis", "n3_pilot_c10.json"))
    a = ap.parse_args()
    D = os.path.join(ROOT, "data", "factory", "vast", f"instance_{a.instance}")
    mat = json.load(open(os.path.join(ROOT, "data", "factory", "queue", "n3_pilot_c10_matrix.json")))
    jobs = {j["job_id"]: j for j in mat["jobs"]}
    m4 = {x["role"]: x for x in json.load(open(os.path.join(ROOT, "data", "factory", "mps_validation", "m4.json")))["archs"]}
    rows = []
    for f in glob.glob(os.path.join(D, "results", "**", "*.json"), recursive=True):
        r = json.load(open(f)); j = jobs[r["job_id"]]; c = r["curves"]; role = j["role"]
        ep = c["epoch_time_s"]; tr = c["train_time_s"]
        mac = m4.get(role)
        rows.append({"job_id": r["job_id"], "arch_id": j["arch_id"], "role": role, "seed": j["seed"], "mflops": j["mflops"],
                     "params": r["static"]["params"], "val_acc": r["metrics"]["val_accuracy"], "wall_s": r["cost"]["wall_s"],
                     "epoch_s_median": st.median(ep[1:]), "train_s_median": st.median(tr[1:]),
                     "data_s_median": st.median(c["data_time_s"][1:]), "first_epoch_s": ep[0], "epoch_sum_s": sum(ep), "overhead_s": r["cost"]["wall_s"] - sum(ep),
                     "val_curve": c["val_accuracy"], "peak_mem_mb": r["cost"]["gpu_mem_peak_mb"], "usd": r["cost"]["attributable_usd"],
                     "mac_epoch_s": st.median(mac["curves"]["train_time_s"][1:]) + st.median(mac["curves"]["val_time_s"][1:]) if mac else None,
                     "mac_val_acc": mac["metrics"]["val_accuracy"] if mac else None, "resumed": r["cost"]["resumed"]})
    rows.sort(key=lambda r: (r["mflops"], r["seed"]))
    sp = [r["mac_epoch_s"] / r["epoch_s_median"] for r in rows if r["mac_epoch_s"]]
    byrole = defaultdict(list)
    for r in rows:
        byrole[r["role"]].append(r["val_acc"])
    seeds = {k: v for k, v in byrole.items() if len(v) > 1}
    mac_roles = [k for k in byrole if m4[k]["metrics"]["val_accuracy"] is not None] if m4 else []
    cuda_m = [st.mean(byrole[k]) for k in mac_roles]; mac_m = [m4[k]["metrics"]["val_accuracy"] for k in mac_roles]
    # Gate N3 (NSS_training_protocol.md section 6)
    arch_means = {k: st.mean(v) for k, v in byrole.items()}
    sd_arch = st.stdev(arch_means.values())                                  # between the 12 architectures (mean over seeds)
    sd_seed = st.mean(st.stdev(v) for v in seeds.values()) if seeds else None  # mean within-architecture std (7 x 3 seeds)
    first = {}
    for r in rows:
        first.setdefault(r["role"], r)
    rk = {e: spearman([first[k]["val_curve"][e - 1] for k in first], [first[k]["val_curve"][24] for k in first]) for e in (10, 15, 20)}
    tot = sum(r["wall_s"] for r in rows)
    out = {"n": len(rows), "train_wall_s_total": tot, "usd_attributable_total": sum(r["usd"] for r in rows),
           "wall_s": {"min": min(r["wall_s"] for r in rows), "median": st.median(r["wall_s"] for r in rows), "max": max(r["wall_s"] for r in rows)},
           "speedup_vs_mac_per_arch": {"min": min(sp), "median": st.median(sp), "max": max(sp)},
           "spearman_valacc_vs_mflops": spearman([r["val_acc"] for r in rows], [r["mflops"] for r in rows]),
           "spearman_valacc_vs_params": spearman([r["val_acc"] for r in rows], [r["params"] for r in rows]),
           "spearman_walltime_vs_mflops": spearman([r["wall_s"] for r in rows], [r["mflops"] for r in rows]),
           "spearman_cuda_vs_mac_valacc": spearman(cuda_m, mac_m), "n_roles_compared": len(mac_roles),
           "seed_pairs": {k: v for k, v in seeds.items()},
                      "gate_n3": {"sd_between_architectures": sd_arch, "mean_sd_between_seeds": sd_seed,
                       "ratio_seed_over_arch": (sd_seed / sd_arch) if sd_seed else None, "threshold_ratio": 0.5,
                       "acc_range": [min(arch_means.values()), max(arch_means.values())], "n_architectures": len(arch_means),
                       "spearman_epoch_vs_final_seed1": rk, "n_seeded_architectures": len(seeds)},
           "peak_mem_mb_max": max(r["peak_mem_mb"] for r in rows), "rows": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "seed_pairs")}, indent=1))
    for r in rows:
        print(f"{r['role']:>12} s{r['seed']} {r['mflops']:8.0f}MF {r['params']/1e6:5.2f}M acc {r['val_acc']:5.2f} (mac {r['mac_val_acc']}) wall {r['wall_s']:5.0f}s ep {r['epoch_s_median']:.2f}s (mac {r['mac_epoch_s'] and round(r['mac_epoch_s'],1)}) data {r['data_s_median']:.2f}s mem {r['peak_mem_mb']:.0f}")


if __name__ == "__main__":
    main()
