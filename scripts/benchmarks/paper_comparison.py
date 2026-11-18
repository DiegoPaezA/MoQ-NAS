"""Accuracy-FLOPs comparison of MoQ-NAS configurations and competitors from the stored runs (no new search).

    python scripts/benchmarks/paper_comparison.py

Reads the eval traces of the development campaigns that share the frozen protocols P-EF200 / P-EF12
(tss_c10_err{,12}_flops__dist1000_cap2000: validation accuracy (%) and FLOPs (MFLOPs), 1000 distinct
architectures, 2000-request cap) and writes data/benchmarks/analysis/paper_comparison/:

  runs_index.csv          every run used: method, block, variant, instance, seed, trace directory
  per_run.csv             per run, at U = 1000: the three representative architectures of its non-dominated
                          set (A max accuracy, B trade-off, C min FLOPs: genotype, accuracy, FLOPs), IGD+ / HV
                          ratio / exact-front coverage at U in {100, 250, 500, 1000} and at R in {250, 500, 1000}
                          requests, best accuracy under FLOPs caps, min FLOPs within delta of the best accuracy
  summary.csv             per method and instance: n runs, median, IQR and bootstrap 95 % CI of every per-run metric
  deltas_vs_C5.csv        per competitor: C5 - competitor on the per-run medians (accuracy in pp, FLOPs in %),
                          bootstrap 95 % CI of the difference of medians, two-sided Mann-Whitney p and Holm p
                          (family = the 8 competitors, per instance and metric), A12 (P[C5 better])
  pooled.csv              per method: the three representative architectures of the non-dominated union of all
                          its runs, with genotype, the seeds and blocks where it was found and a source trace;
                          plus the expected best accuracy of 20 random runs (rarefaction, equal-n comparison)
  constraints.csv         per method, FLOPs cap and accuracy tolerance: medians and success shares
  attainment.csv          per exact-front architecture: share of runs of each method whose U1000 set contains it
  bridge.csv              block consistency of the arms run in several seed blocks (N3D, LOMONAS, E3, C5)
  (summary.csv and anytime.json also cover the configurations of the methodological evolution: E0, A-HK, DCGA,
   EA/G, U1, S2, S5-A03, S5-A10, S5 + U1, S5 + S2, Laplace-2 variants)
  fronts.json             data of the paper figure (exact front, median-IGD+ run of each method with its A/B/C)
  anytime.json            median IGD+ and HV by distinct-architecture and by request cuts

Rules fixed before reading any method result (only the exact front was inspected to fix the FLOPs caps):
  * accuracy  = validation accuracy column of the protocol (percent); test accuracy is a report column only
  * trade-off = point of the non-dominated set closest (Euclidean) to the ideal point in the fixed per-instance
                normalisation of the indicators (ideal / nadir of the exact front, benchmarks.indicators.normalize);
                the same rule and normalisation for every method
  * FLOPs caps (MFLOPs): 20, 50, 90, 160; accuracy tolerances (pp below the best validation accuracy of the
                space): 0.1, 0.25, 0.5, 1.0, 2.0
  * ties: A -> lower FLOPs, C -> higher accuracy, B -> lower FLOPs
Seed blocks: methods were not all run on the same seeds (C5 exists only from Stage B1c on). Comparisons that
cross blocks are unpaired; bridge.csv checks that the arms present in several blocks agree across blocks.
Seeds 1001-1030 are never read.
"""
import csv
import json
import math
import os
import sys

import numpy as np
import yaml
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct  # noqa: E402
from benchmarks.pareto_tools import nondominated_mask  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "paper_comparison")
INST = {"P-EF200": ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err_flops"),
        "P-EF12": ("tss_c10_err12_flops__dist1000_cap2000", "tss_c10_err12_flops")}
# method label -> variant directory name
METHODS = {"E3": "moqnas_topk_directed_noxover", "E6": "moqnas_topk_directed_xover", "C5": "sb_reest10_u1nr",
           "NSGA-II": "nsga2_dedup", "NSGA-III": "nsga3_finite_dedup", "MOEA/D": "moead_n20_t4_norm_dedup",
           "LOMONAS": "lomonas", "IMS-LOMONAS": "ims_lomonas", "RS": "random_search"}
ORDER = list(METHODS)
# configurations of the methodological evolution (summary and anytime only; not in the main comparison)
EVOLUTION = {"E0": "moqnas_frozen_noxover", "S2-frozen": "sb_s2_frozen", "A-HK": "sb_ahk", "DCGA": "sb_dcga",
             "EA/G": "sb_eag", "U1": "sb_u1", "S2": "sb_s2", "S5-A03": "sb_reest03", "S5-A10": "sb_reest10",
             "S5-L2": "sb_reest10_lap2", "S5+U1": "sb_reest10_u1", "S5+S2": "sb_reest10_s2",
             "S5-L2+U1": "sb_reest10_lap2_u1", "S5-L2+U1-NR": "sb_reest10_lap2_u1nr"}
ALL = {**METHODS, **EVOLUTION}
COMPETITORS = [m for m in ORDER if m != "C5"]
# seed blocks (campaign directory, seed range); a method is read wherever its variant directory exists
BLOCKS = [("A", "stageA", range(1, 21)), ("B1", "stageB", range(21, 41)), ("B1b", "stageB1b", range(21, 61)), ("B1c", "stageB1c", range(61, 101)),
          ("CL-T1", "stageCL_T1", range(101, 141)), ("CL-T1b", "stageCL_T1b", range(141, 161)),
          ("CL-V", "stageCL_V", range(201, 261))]
U_CUTS = (100, 250, 500, 1000)
R_CUTS = (250, 500, 1000)
CAPS = (20, 50, 90, 160)
DELTAS = (0.1, 0.25, 0.5, 1.0, 2.0)
N_BOOT = 10000
RAREFY_N = 20


def _runs():
    out = []
    for blk, camp, seeds in BLOCKS:
        for inst, (proto, _) in INST.items():
            for m, var in ALL.items():
                d = os.path.join(RUNS, camp, proto, var)
                if not os.path.isdir(d):
                    continue
                for s in seeds:
                    sd = os.path.join(d, f"seed_{s:03d}")
                    if os.path.isfile(os.path.join(sd, "eval_trace.npz")):
                        out.append({"method": m, "block": blk, "campaign": camp, "variant": var, "instance": inst,
                                    "seed": s, "dir": os.path.relpath(sd, ROOT)})
    assert not any(1001 <= r["seed"] <= 1030 for r in out)
    return out


def _picks(rows, acc, flops, Fn):
    """A (max acc), B (trade-off), C (min FLOPs) among the given non-dominated rows. Returns indices into rows."""
    a = acc[rows]
    f = flops[rows]
    iA = min(range(len(rows)), key=lambda k: (-a[k], f[k]))
    iC = min(range(len(rows)), key=lambda k: (f[k], -a[k]))
    d = np.sqrt((Fn ** 2).sum(1))
    iB = min(range(len(rows)), key=lambda k: (d[k], f[k]))
    return iA, iB, iC


def _boot_median_diff(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    bx = np.median(rng.choice(x, (N_BOOT, len(x))), axis=1)
    by = np.median(rng.choice(y, (N_BOOT, len(y))), axis=1)
    return np.percentile(bx - by, [2.5, 97.5])


def _boot_median(x, rng):
    x = np.asarray(x, float)
    return np.percentile(np.median(rng.choice(x, (N_BOOT, len(x))), axis=1), [2.5, 97.5])


def _holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def _a12(x, y, higher_better):
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    p = gt + 0.5 * eq
    return p if higher_better else 1 - p


def _expected_max(vals, n):
    """E[max of n runs drawn without replacement from vals] (exact order-statistic formula)."""
    v = np.sort(np.asarray(vals, float))
    N = len(v)
    if N < n:
        return float("nan")
    w = np.array([math.comb(k, n - 1) for k in range(N)], float) / math.comb(N, n)
    return float((w * v).sum())


def _csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261117)
    runs = _runs()
    _csv(os.path.join(OUT, "runs_index.csv"), runs)
    per_run, summary, deltas, pooled, constraints, attain, bridge = [], [], [], [], [], [], []
    fronts, anytime = {}, {}
    for inst, (proto, ref_name) in INST.items():
        with open(S.proto_path(ref_name)) as f:
            p = yaml.safe_load(f)
        table = BenchmarkTable.load(os.path.join(ROOT, p["table"]))
        ref = S.context({"reference": ref_name})
        acc = np.asarray(table.column(p["objectives"][0]["column"]), float)
        flops = np.asarray(table.column(p["objectives"][1]["column"]), float)
        test = np.asarray(table.column(p["report_columns"]["test_accuracy"]), float)
        cells = table.arch_strs
        front_rows = [int(r) for r in ref["rows"]]
        best_space = float(acc.max())
        Fmin_all = np.stack([-acc, flops], 1)

        def norm(rows):
            return I.normalize(Fmin_all[np.asarray(rows, int)], ref)

        recs, sets = [], {}
        for r in [x for x in runs if x["instance"] == inst]:
            t = S.load_trace(os.path.join(ROOT, r["dir"]))
            F = S.to_min(t["objectives"], t["objective_senses"])
            rec = {k: r[k] for k in ("method", "block", "instance", "seed", "variant", "dir")}
            rec["requests_total"] = int(len(t["row"]))
            for u in U_CUTS:
                rows, Fb, reached = first_distinct(t["row"], F, n_distinct=u)
                rec[f"igd_plus_U{u}"] = I.igd_plus_to_front(Fb, ref) if reached else ""
                rec[f"hv_ratio_U{u}"] = I.hv_ratio(Fb, ref) if reached else ""
                rec[f"front_coverage_U{u}"] = I.exact_front_found(rows, Fb, ref) / len(front_rows) if reached else ""
                if u == 1000:
                    rec["reached_U1000"] = int(reached)
                    nd_rows = sorted(set(int(x) for x in np.asarray(rows)[nondominated_mask(Fb)]))
            for R in R_CUTS:
                rows_r, Fr, reached = first_distinct(t["row"], F, n_requests=R)
                rec[f"igd_plus_R{R}"] = I.igd_plus_to_front(Fr, ref) if reached else ""
                rec[f"distinct_in_R{R}"] = int(len(rows_r)) if reached else ""
            # requests to reach U = 1000
            seen, req = set(), ""
            for k, x in enumerate(t["row"]):
                seen.add(int(x))
                if len(seen) >= 1000:
                    req = k + 1
                    break
            rec["requests_to_U1000"] = req
            sets[(r["method"], r["block"], r["seed"])] = nd_rows
            iA, iB, iC = _picks(nd_rows, acc, flops, norm(nd_rows))
            for lab, i in (("A", iA), ("B", iB), ("C", iC)):
                row = nd_rows[i]
                rec[f"{lab}_cell"] = cells[row]
                rec[f"{lab}_acc"] = float(acc[row])
                rec[f"{lab}_flops"] = float(flops[row])
                rec[f"{lab}_test_acc_report_only"] = float(test[row])
            rec["nd_size_U1000"] = len(nd_rows)
            a_nd, f_nd = acc[nd_rows], flops[nd_rows]
            for c in CAPS:
                ok = f_nd <= c
                rec[f"best_acc_flops_le_{c}"] = float(a_nd[ok].max()) if ok.any() else ""
            for dl in DELTAS:
                ok = a_nd >= best_space - dl - 1e-9
                rec[f"min_flops_acc_ge_best_minus_{dl}"] = float(f_nd[ok].min()) if ok.any() else ""
            recs.append(rec)
        per_run += recs

        def vals(m, key, block=None):
            return [float(x[key]) for x in recs if x["method"] == m and x[key] != "" and (block is None or x["block"] == block)]

        metrics = ([f"igd_plus_U{u}" for u in U_CUTS] + [f"hv_ratio_U{u}" for u in U_CUTS] +
                   [f"front_coverage_U{u}" for u in U_CUTS] + [f"igd_plus_R{R}" for R in R_CUTS] +
                   ["requests_to_U1000", "nd_size_U1000", "A_acc", "A_flops", "B_acc", "B_flops", "C_acc", "C_flops"] +
                   [f"best_acc_flops_le_{c}" for c in CAPS])
        for m in list(ALL):
            if not vals(m, "A_acc"):
                continue
            s = {"instance": inst, "method": m, "n_runs": len(vals(m, "A_acc")),
                 "blocks": ";".join(sorted({x["block"] for x in recs if x["method"] == m},
                                           key=[b[0] for b in BLOCKS].index))}
            for k in metrics:
                v = vals(m, k)
                if not v:
                    continue
                s[f"{k}_median"] = float(np.median(v))
                s[f"{k}_q25"], s[f"{k}_q75"] = map(float, np.percentile(v, [25, 75]))
                lo, hi = _boot_median(v, rng)
                s[f"{k}_ci_lo"], s[f"{k}_ci_hi"] = float(lo), float(hi)
            summary.append(s)
        # ---- deltas of C5 against every competitor (per-run medians, unpaired) ----
        dmetrics = {"A_acc": ("pp", True), "A_flops": ("pct", False), "B_acc": ("pp", True), "B_flops": ("pct", False),
                    "C_acc": ("pp", True), "igd_plus_U1000": ("ratio", False), "igd_plus_U250": ("ratio", False),
                    "hv_ratio_U1000": ("pp", True), "front_coverage_U1000": ("pp", True)}
        for k, (kind, hb) in dmetrics.items():
            fam = []
            c5 = vals("C5", k)
            for m in COMPETITORS:
                v = vals(m, k)
                if not v or not c5:
                    continue
                mc, mv = float(np.median(c5)), float(np.median(v))
                lo, hi = _boot_median_diff(c5, v, rng)
                rec = {"instance": inst, "metric": k, "competitor": m, "n_C5": len(c5), "n_comp": len(v),
                       "median_C5": mc, "median_comp": mv, "diff_median": mc - mv, "diff_ci_lo": float(lo),
                       "diff_ci_hi": float(hi), "a12_C5_better": _a12(c5, v, hb),
                       "p_mw": float(mannwhitneyu(c5, v, alternative="two-sided").pvalue)}
                if kind == "pct":
                    rec["delta_pct"] = 100.0 * (mc / mv - 1.0)
                if kind == "ratio":
                    rec["ratio_medians"] = mc / mv
                fam.append(rec)
            for rec, ph in zip(fam, _holm([r["p_mw"] for r in fam])):
                rec["p_holm"] = ph
            deltas += fam
        # ---- pooled non-dominated union per method ----
        for m in ORDER:
            keys = [k for k in sets if k[0] == m]
            if not keys:
                continue
            found = {}
            for k in keys:
                for row in sets[k]:
                    found.setdefault(row, []).append(k)
            rows = sorted(found)
            Fb = Fmin_all[rows]
            nd = [rows[i] for i in np.where(nondominated_mask(Fb))[0]]
            iA, iB, iC = _picks(nd, acc, flops, norm(nd))
            rec = {"instance": inst, "method": m, "n_runs": len(keys), "pooled_nd_size": len(nd),
                   "pooled_on_exact_front": sum(r in front_rows for r in nd),
                   "expected_best_acc_of_20_runs": _expected_max(vals(m, "A_acc"), RAREFY_N)}
            for lab, i in (("A", iA), ("B", iB), ("C", iC)):
                row = nd[i]
                ks = sorted(found[row], key=lambda k: k[2])
                rec[f"{lab}_cell"] = cells[row]
                rec[f"{lab}_acc"] = float(acc[row])
                rec[f"{lab}_flops"] = float(flops[row])
                rec[f"{lab}_test_acc_report_only"] = float(test[row])
                rec[f"{lab}_on_exact_front"] = int(row in front_rows)
                rec[f"{lab}_runs_found"] = len(ks)
                rec[f"{lab}_share_runs"] = len(ks) / len(keys)
                rec[f"{lab}_first_seed"] = ks[0][2]
                rec[f"{lab}_first_block"] = ks[0][1]
                src = next(x["dir"] for x in recs if (x["method"], x["block"], x["seed"]) == ks[0])
                rec[f"{lab}_source"] = src
            pooled.append(rec)
        # ---- constraints ----
        for m in ORDER:
            n = len(vals(m, "A_acc"))
            if not n:
                continue
            best_front = {c: float(max(acc[r] for r in front_rows if flops[r] <= c)) for c in CAPS}
            for c in CAPS:
                v = vals(m, f"best_acc_flops_le_{c}")
                constraints.append({"instance": inst, "method": m, "kind": "flops_cap", "level": c, "n_runs": n,
                                    "success_share": len(v) / n, "median_best_acc": float(np.median(v)) if v else "",
                                    "q25": float(np.percentile(v, 25)) if v else "",
                                    "q75": float(np.percentile(v, 75)) if v else "",
                                    "exact_best_acc": best_front[c],
                                    "median_gap_pp": best_front[c] - float(np.median(v)) if v else ""})
            for dl in DELTAS:
                v = vals(m, f"min_flops_acc_ge_best_minus_{dl}")
                exact = float(min(flops[r] for r in front_rows if acc[r] >= best_space - dl - 1e-9))
                # failures count as +inf: the median is finite only when more than half of the runs succeed
                allv = sorted(v + [math.inf] * (n - len(v)))
                med = allv[(len(allv) - 1) // 2] if len(allv) % 2 else 0.5 * (allv[len(allv) // 2 - 1] + allv[len(allv) // 2])
                constraints.append({"instance": inst, "method": m, "kind": "acc_tolerance", "level": dl, "n_runs": n,
                                    "success_share": len(v) / n,
                                    "median_min_flops_failures_inf": med if math.isfinite(med) else "",
                                    "exact_min_flops": exact})
        # ---- exact-front attainment ----
        for r in sorted(front_rows, key=lambda x: (flops[x], -acc[x])):
            rec = {"instance": inst, "cell": cells[r], "acc": float(acc[r]), "flops": float(flops[r]),
                   "test_acc_report_only": float(test[r])}
            for m in ORDER:
                keys = [k for k in sets if k[0] == m]
                if keys:
                    rec[f"share_{m}"] = sum(r in sets[k] for k in keys) / len(keys)
            attain.append(rec)
        # ---- bridge: arms run in several blocks ----
        for m in ("E3", "E6", "NSGA-II", "NSGA-III", "MOEA/D", "LOMONAS", "IMS-LOMONAS", "C5"):
            blocks = [b[0] for b in BLOCKS if vals(m, "igd_plus_U1000", b[0])]
            if len(blocks) < 2:
                continue
            groups = [vals(m, "igd_plus_U1000", b) for b in blocks]
            from scipy.stats import kruskal
            bridge.append({"instance": inst, "method": m, "blocks": ";".join(blocks),
                           "n_per_block": ";".join(str(len(g)) for g in groups),
                           "median_igd_plus_U1000_per_block": ";".join(f"{np.median(g):.5f}" for g in groups),
                           "kruskal_p": float(kruskal(*groups).pvalue)})
        # ---- figure data: median-IGD+ run of each method ----
        fr = {"exact_front": sorted([[float(acc[r]), float(flops[r])] for r in front_rows], key=lambda x: x[1]),
              "methods": {}}
        for m in ORDER:
            mr = [x for x in recs if x["method"] == m and x["igd_plus_U1000"] != ""]
            if not mr:
                continue
            mr.sort(key=lambda x: (x["igd_plus_U1000"], x["block"], x["seed"]))
            x = mr[(len(mr) - 1) // 2]
            nd = sets[(m, x["block"], x["seed"])]
            fr["methods"][m] = {"block": x["block"], "seed": x["seed"], "igd_plus_U1000": x["igd_plus_U1000"],
                                "points": sorted([[float(acc[r]), float(flops[r])] for r in nd], key=lambda p: p[1]),
                                "A": [x["A_acc"], x["A_flops"]], "B": [x["B_acc"], x["B_flops"]],
                                "C": [x["C_acc"], x["C_flops"]]}
        fronts[inst] = fr
        anytime[inst] = {m: {"U": list(U_CUTS), "igd_plus_U": [float(np.median(vals(m, f"igd_plus_U{u}"))) for u in U_CUTS],
                             "hv_ratio_U": [float(np.median(vals(m, f"hv_ratio_U{u}"))) for u in U_CUTS],
                             "R": list(R_CUTS), "igd_plus_R": [float(np.median(vals(m, f"igd_plus_R{R}")))
                                                               if vals(m, f"igd_plus_R{R}") else None for R in R_CUTS],
                             "n": len(vals(m, "igd_plus_U1000"))}
                         for m in ALL if vals(m, "igd_plus_U1000")}
    _csv(os.path.join(OUT, "per_run.csv"), per_run)
    _csv(os.path.join(OUT, "summary.csv"), summary)
    _csv(os.path.join(OUT, "deltas_vs_C5.csv"), deltas)
    _csv(os.path.join(OUT, "pooled.csv"), pooled)
    _csv(os.path.join(OUT, "constraints.csv"), constraints)
    _csv(os.path.join(OUT, "attainment.csv"), attain)
    _csv(os.path.join(OUT, "bridge.csv"), bridge)
    with open(os.path.join(OUT, "fronts.json"), "w") as f:
        json.dump(fronts, f, indent=1)
    with open(os.path.join(OUT, "anytime.json"), "w") as f:
        json.dump(anytime, f, indent=1)
    rules = {"trade_off": "min Euclidean distance to the ideal in indicators.normalize (exact-front ideal/nadir)",
             "flops_caps_mflops": list(CAPS), "acc_tolerances_pp": list(DELTAS), "bootstrap": N_BOOT,
             "rng_seed": 20261117, "rarefaction_n": RAREFY_N, "blocks": [[b, c, [s.start, s.stop - 1]] for b, c, s in BLOCKS],
             "methods": METHODS, "evolution": EVOLUTION, "n_runs": len(runs)}
    with open(os.path.join(OUT, "rules.json"), "w") as f:
        json.dump(rules, f, indent=1)
    for s in summary:
        print(s["instance"], s["method"], s["n_runs"], s["blocks"], round(s["igd_plus_U1000_median"], 4),
              round(s["A_acc_median"], 2), round(s["B_acc_median"], 2), round(s["B_flops_median"], 1))


if __name__ == "__main__":
    main()
