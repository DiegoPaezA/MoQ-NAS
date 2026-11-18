"""Consolidation of the C5 reference (S5-A10 + U1-NR) for the article, from the stored Stage B1c runs (seeds 61-100).

    python scripts/benchmarks/c5_consolidation.py

No new search is run. Outputs in data/benchmarks/analysis/c5_consolidation/:
  architectures_<instance>.csv  architectures on the non-dominated set of C5 at U1000, pooled over seeds: cell string,
                                validation error, FLOPs, membership of the exact front, number of seeds that found it,
                                and the test error (report column, offline only; never used for selection)
  fronts_<instance>.json        exact front and the U1000 non-dominated sets of the median-IGD+ seed of C5 / N3D /
                                LOMONAS, plus the attainment (share of seeds) of every exact-front point
  quality_efficiency.csv        medians and IQR per arm and instance (IGD+, HV ratio, exact-front coverage, best error,
                                requests to U1000, duplicate fraction, wall time) from the B1c per-seed tables
  exact_front_attainment_<instance>.csv  every exact-front architecture with the share of seeds of C5 / N3D / LOMONAS
                                whose U1000 non-dominated set contains it
  fronts_<instance>.png         figure of the same data
"""
import csv
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
from benchmarks.budget import first_distinct  # noqa: E402
from benchmarks.pareto_tools import nondominated_mask  # noqa: E402
from benchmarks.spaces import get_space  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB1c")
B1C = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB1c")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "c5_consolidation")
INST = {"P-EF200": ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err_flops"),
        "P-EF12": ("tss_c10_err12_flops__dist1000_cap2000", "tss_c10_err12_flops")}
ARMS = {"C5": "sb_reest10_u1nr", "N3D": "nsga3_finite_dedup", "LOMONAS": "lomonas"}
SEEDS = range(61, 101)
U = 1000


def _final_set(d, senses):
    t = S.load_trace(d)
    F = S.to_min(t["objectives"], t["objective_senses"])
    rows, Fb, _ = first_distinct(t["row"], F, n_distinct=U)
    nd = nondominated_mask(Fb)
    return np.asarray(rows)[nd], Fb[nd]


def main():
    os.makedirs(OUT, exist_ok=True)
    per_seed = {}
    with open(os.path.join(B1C, "lineB_per_seed.csv")) as f:
        rB = list(csv.DictReader(f))
    with open(os.path.join(B1C, "lineA_per_seed.csv")) as f:
        rA = list(csv.DictReader(f))
    for r in rB + rA:
        per_seed.setdefault((r["instance"], r["arm"]), []).append(r)
    qe = []
    for inst, (proto, ref_name) in INST.items():
        with open(S.proto_path(ref_name)) as f:
            p = yaml.safe_load(f)
        table = BenchmarkTable.load(os.path.join(ROOT, p["table"]))
        space = get_space(p["space"]) if "space" in p else None
        ref = S.context({"reference": ref_name})
        front_rows = list(map(int, ref["rows"]))
        err = 100.0 - table.column(p["objectives"][0]["column"])
        flops = table.column(p["objectives"][1]["column"])
        test_col = (p.get("report_columns") or {}).get("test_accuracy")
        test_err = 100.0 - table.column(test_col) if test_col else None
        sets = {}
        for arm, var in ARMS.items():
            sets[arm] = {s: _final_set(os.path.join(RUNS, proto, var, f"seed_{s:03d}"), None) for s in SEEDS}
        # architecture table of C5
        count = {}
        for s, (rows, _) in sets["C5"].items():
            for r in set(map(int, rows)):
                count[r] = count.get(r, 0) + 1
        recs = []
        for r, c in count.items():
            recs.append({"cell": table.arch_strs[r] if hasattr(table, "arch_strs") else str(r), "table_row": r,
                         "val_error_pct": round(float(err[r]), 4), "flops_m": round(float(flops[r]), 4),
                         "on_exact_front": int(r in front_rows), "seeds_found": c, "share_seeds": c / len(SEEDS),
                         "test_error_pct_report_only": round(float(test_err[r]), 4) if test_err is not None else ""})
        recs.sort(key=lambda x: (x["flops_m"], x["val_error_pct"]))
        _csv(os.path.join(OUT, f"architectures_{inst}.csv"), recs)
        # fronts: median-IGD+ seed per arm
        fr = {"instance": inst, "exact_front": [[float(err[r]), float(flops[r])] for r in front_rows],
              "exact_front_cells": [table.arch_strs[r] for r in front_rows] if hasattr(table, "arch_strs") else [],
              "median_seed_sets": {}, "attainment": {}}
        for arm in ARMS:
            ps = {int(r["seed"]): float(r["igd_plus_U1000"]) for r in per_seed[(inst, arm)]
                  if int(r["seed"]) in SEEDS}
            order = sorted(ps, key=lambda s: (ps[s], s))
            ms = order[len(order) // 2]
            rows, _ = sets[arm][ms]
            fr["median_seed_sets"][arm] = {"seed": ms, "igd_plus_U1000": ps[ms],
                                           "points": sorted([[float(err[r]), float(flops[r])] for r in rows],
                                                            key=lambda x: x[1])}
            fr["attainment"][arm] = [float(np.mean([r in set(map(int, sets[arm][s][0])) for s in SEEDS]))
                                     for r in front_rows]
        _csv(os.path.join(OUT, f"exact_front_attainment_{inst}.csv"),
             [{"cell": table.arch_strs[r], "val_error_pct": round(float(err[r]), 4), "flops_m": round(float(flops[r]), 4),
               **{f"share_seeds_{arm}": fr["attainment"][arm][k] for arm in ARMS},
               "test_error_pct_report_only": round(float(test_err[r]), 4) if test_err is not None else ""}
              for k, r in sorted(enumerate(front_rows), key=lambda kr: float(flops[kr[1]]))])
        with open(os.path.join(OUT, f"fronts_{inst}.json"), "w") as f:
            json.dump(fr, f, indent=1)
        _plot(fr, os.path.join(OUT, f"fronts_{inst}.png"))
        for arm in ARMS:
            v = per_seed[(inst, arm)]
            rec = {"instance": inst, "arm": arm, "n": len(v)}
            for k in ("igd_plus_U250", "igd_plus_U1000", "hv_ratio_U1000", "front_coverage_U1000",
                      "best_val_error_U1000", "requests_to_U1000", "duplicate_fraction_U1000", "wall_time_s"):
                x = np.array([float(r[k]) for r in v if r.get(k) not in (None, "")])
                rec[f"{k}_median"] = float(np.median(x))
                rec[f"{k}_q25"], rec[f"{k}_q75"] = float(np.percentile(x, 25)), float(np.percentile(x, 75))
            qe.append(rec)
    _csv(os.path.join(OUT, "quality_efficiency.csv"), qe)
    for r in qe:
        print(r["instance"], r["arm"], {k: round(v, 4) for k, v in r.items() if k.endswith("_median")})


def _csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _plot(fr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ef = np.array(sorted(fr["exact_front"], key=lambda x: x[1]))
    ax.step(ef[:, 1], ef[:, 0], where="post", color="0.2", lw=1.2, label="exact front")
    style = {"C5": ("o", "#1f6fb4"), "N3D": ("s", "#d0832a"), "LOMONAS": ("^", "#3a9a5b")}
    for arm, d in fr["median_seed_sets"].items():
        P = np.array(d["points"])
        m, c = style[arm]
        ax.scatter(P[:, 1], P[:, 0], marker=m, s=26, facecolors="none", edgecolors=c,
                   label=f"{arm} (median seed {d['seed']}, IGD+ {d['igd_plus_U1000']:.4f})")
    ax.set_xlabel("FLOPs (M)")
    ax.set_ylabel("validation error (%)")
    ax.set_title(f"{fr['instance']}: non-dominated sets at U = 1000")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
