"""Stage B1c campaign (docs/stages/stageB1c_design.md; record: docs/stages/stageB1c.md).

    python scripts/benchmarks/stageB1c_campaign.py plan                 # job list and counts (no run)
    python scripts/benchmarks/stageB1c_campaign.py freeze               # freeze.json (matrix, variants, protocols)
    python scripts/benchmarks/stageB1c_campaign.py verify_b1b [--jobs N]  # existing arms unchanged by the B1c code
    python scripts/benchmarks/stageB1c_campaign.py run [--block lineB|neutral|lineA] [--jobs N]
    python scripts/benchmarks/stageB1c_campaign.py analyze              # CSVs, contrasts, CIs, classification

New runs go to data/benchmarks/runs/stageB1c/, analyses to data/benchmarks/analysis/stageB1c/. Execution, quality,
bootstrap and contrast code are the unchanged B1b / B1 / Stage A functions (stageB1b_campaign, stageB_campaign,
stageA_competitive); this script adds the B_sol cut R1000 as a contrast cut, the repetition measurements of U1-NR and
the pre-registered B1c rules (design §4).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
import stageB1b_campaign as C  # noqa: E402
import stageB_campaign as SB  # noqa: E402

MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stageB1c_exploratory.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB1c")
FAILED = os.path.join(RUNS, "_failed_attempts")
VERIFY = os.path.join(RUNS, "_verify_b1b")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB1c")
B1B_MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stageB1b_exploratory.yaml")
LAPLACE = {"C2": 1.0, "C3": 2.0, "C4": 1.0, "C5": 1.0, "C6": 2.0, "C7": 2.0}


def _bind():
    """Point the reused B1b helpers at the B1c directories. Called by the commands and inside spawned workers,
    never at import (importing this module must leave stageB1b_campaign untouched)."""
    C.RUNS, C.FAILED, C.OUT, C.MATRIX = RUNS, FAILED, OUT, MATRIX


def run_dir(mx, spec, proto, seed, neutral=False):
    """B1c reuses no run: every run lives under runs/stageB1c."""
    return os.path.join(RUNS, proto, spec["variant"] + ("__neutral" if neutral else ""), f"seed_{seed:03d}")


def load_matrix(path=None):
    return C.load_matrix(path or MATRIX)


def jobs(mx, block=None):
    return C.jobs(mx, block)


def _exec_new(job):
    _bind()
    return C._execute(job, RUNS)


def _exec_verify(job):
    _bind()
    return C._execute(job, VERIFY)


# ----------------------------------------------------------------------------------- freeze / run --

def cmd_plan(a):
    from collections import Counter
    js = jobs(load_matrix())
    print(json.dumps({"new_runs_by_block": dict(Counter(j[0] for j in js)), "new_runs": len(js)}, indent=1))


def cmd_freeze(a):
    mx = load_matrix()
    if mx.get("status") != "frozen":
        sys.exit("matrix not frozen")
    used = set(C.seeds(mx["lineB"]["seeds"])) | set(C.seeds(mx["lineA"]["seeds"]))
    if used & set(C.seeds(mx["reserved_seeds"])):
        sys.exit("reserved seeds in the matrix")
    if os.path.exists(os.path.join(RUNS, mx["instances"]["P-EF200"]["protocol"])):
        sys.exit("B1c runs already exist: the matrix cannot be (re)frozen")
    variants = sorted({s["variant"] for s in mx["lineB"]["arms"].values()} |
                      {s["variant"] for s in mx["lineA"]["arms"].values()})
    from benchmarks.provenance import code_state
    rec = {"matrix_sha256": C.sha(MATRIX), "variants": {v: C.sha(S.var_path(v)) for v in variants},
           "protocols": {p: C.sha(S.proto_path(p)) for p in sorted({i["protocol"] for i in mx["instances"].values()} |
                                                                   {mx["neutral_protocol"]})},
           "design_sha256": C.sha(os.path.join(ROOT, "docs", "stages", "stageB1c_design.md")),
           "stageB_py_sha256": C.sha(os.path.join(ROOT, "benchmarks", "stageB.py")),
           "jobs": len(jobs(mx)), "code_state": code_state()}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "freeze.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("matrix_sha256", "jobs")}, indent=1))


def _check_frozen():
    mx = load_matrix()
    fz = os.path.join(OUT, "freeze.json")
    if mx.get("status") != "frozen" or not os.path.exists(fz):
        sys.exit("run `freeze` first")
    with open(fz) as f:
        rec = json.load(f)
    if rec["matrix_sha256"] != C.sha(MATRIX) or any(C.sha(S.var_path(v)) != h for v, h in rec["variants"].items()) \
            or any(C.sha(S.proto_path(p)) != h for p, h in rec["protocols"].items()) \
            or rec["stageB_py_sha256"] != C.sha(os.path.join(ROOT, "benchmarks", "stageB.py")):
        sys.exit("matrix, variants, protocols or benchmarks/stageB.py changed since freeze.json")
    return mx


def cmd_verify_b1b(a):
    """Replay the 28 V-R1 runs of B1b with the B1c code: the arms that existed before B1c must be bit-identical."""
    _check_frozen()
    b1b = C.load_matrix(B1B_MATRIX)
    js = C.verify_jobs(b1b)
    bad = C._pool(_exec_verify, js, a.jobs)
    res = {"runs": len(js), "execution_problems": [str(b) for b in bad], "comparisons": []}
    ok = not bad
    for _, _, proto, var, s, neu in js:
        tag = var + ("__neutral" if neu else "")
        dv = os.path.join(VERIFY, proto, tag, f"seed_{s:03d}")
        do = os.path.join(C.RUNS_B1, proto, tag, f"seed_{s:03d}")
        diffs = C.same_artifacts(do, dv) if os.path.exists(dv) else ["not run"]
        ok &= not diffs
        res["comparisons"].append({"protocol": proto, "variant": tag, "seed": s, "identical": not diffs,
                                   "diffs": diffs})
    res["identical"] = bool(ok)
    with open(os.path.join(OUT, "verify_b1b.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("existing arms identical:", ok, f"({sum(c['identical'] for c in res['comparisons'])}/{len(js)})")
    if not ok:
        sys.exit(1)


def cmd_run(a):
    mx = _check_frozen()
    vp = os.path.join(OUT, "verify_b1b.json")
    if not os.path.exists(vp) or not json.load(open(vp))["identical"]:
        sys.exit("verify_b1b has not passed")
    js = jobs(mx, a.block)
    print(f"{len(js)} runs", flush=True)
    bad = C._pool(_exec_new, js, a.jobs)
    print("done; problems:", len(bad))


# ------------------------------------------------------------------------------------- analysis --

def repetition(mx, arms, n_var_slots=10):
    """Per run: share of variation-slot requests (generation >= 1, position < 10) that repeat an earlier request,
    share of PMF-slot requests that do, up to the 1000th distinct architecture."""
    from benchmarks.budget import requests_to_reach
    out = []
    for inst, ispec in mx["instances"].items():
        for arm, spec in arms.items():
            for s in C.seeds(mx["lineB"]["seeds"]):
                z = np.load(os.path.join(run_dir(mx, spec, ispec["protocol"], s), "eval_trace.npz"))
                rows, gen, pos = z["row"], z["generation"], z["position"]
                need = requests_to_reach(rows, 1000)
                seen = set()
                vd = vn = pd_ = pn = 0
                for k in range(need):
                    dup = int(rows[k]) in seen
                    if gen[k] >= 1 and pos[k] < n_var_slots:
                        vn, vd = vn + 1, vd + dup
                    else:
                        pn, pd_ = pn + 1, pd_ + dup
                    seen.add(int(rows[k]))
                out.append({"instance": inst, "arm": arm, "seed": s, "requests_to_U1000": int(need),
                            "var_slot_repeat_share": vd / vn if vn else float("nan"),
                            "pmf_slot_repeat_share": pd_ / max(1, pn)})
    return out


def _get(con, fam, inst, a_, b_, u, metric="igd_plus"):
    for r in con:
        if (r["family"], r["instance"], r["a"], r["b"], str(r["U"]), r["metric"]) == (fam, inst, a_, b_, str(u), metric):
            return r
    raise KeyError((fam, inst, a_, b_, u, metric))


def rule_Q(con, fam, a_, b_, cut):
    p, q = _get(con, fam, "P-EF200", a_, b_, cut), _get(con, fam, "P-EF12", a_, b_, cut)
    rp, rr = float(p["ratio_medians"]), float(q["ratio_medians"])
    guard = True
    rp250 = None
    if str(cut) != "R1000":
        rp250 = float(_get(con, fam, "P-EF200", a_, b_, 250)["ratio_medians"])
        guard = rp250 <= 1.00
    rep_worse = float(q["p_holm"]) < 0.05 and rr > 1
    if rp <= 0.95 and float(p["p_holm"]) < 0.05 and guard and rr <= 1.05 and not rep_worse:
        cls = "apoyado y replicado" if (rr <= 0.95 and float(q["p_holm"]) < 0.05) else "apoyado"
    elif float(p["ratio_ci95_lo"]) > 0.95:
        cls = "contradicho"
    else:
        cls = "no concluyente"
    return {"class": cls, "cut": str(cut), "P-EF200_r": rp, "P-EF200_ci95": [float(p["ratio_ci95_lo"]),
                                                                            float(p["ratio_ci95_hi"])],
            "P-EF200_p_holm": float(p["p_holm"]), "P-EF200_a12": float(p["a12_a_better"]), "P-EF200_r250": rp250,
            "P-EF12_r": rr, "P-EF12_ci95": [float(q["ratio_ci95_lo"]), float(q["ratio_ci95_hi"])],
            "P-EF12_p_holm": float(q["p_holm"])}


def rule_NW(con, fam, a_, b_, rows, bs):
    p, q = _get(con, fam, "P-EF200", a_, b_, 1000), _get(con, fam, "P-EF12", a_, b_, 1000)
    rp, rr = float(p["ratio_medians"]), float(q["ratio_medians"])
    x = [float(t["igd_plus_U1000"]) for t in rows if t["instance"] == "P-EF200" and t["arm"] == a_]
    y = [float(t["igd_plus_U1000"]) for t in rows if t["instance"] == "P-EF200" and t["arm"] == b_]
    _, lo99, hi99 = C.ratio_ci(x, y, bs["level_noninferiority"], bs["replicates"], bs["seed"])
    worse_p = float(p["p_holm"]) < 0.05 and rp > 1
    worse_q = float(q["p_holm"]) < 0.05 and rr > 1
    if worse_p:
        cls = "peor"
    elif rp <= 1.05 and rr <= 1.05 and not worse_q:
        cls = "no peor"
    else:
        cls = "no concluyente"
    better = rule_Q(con, fam, a_, b_, 1000)["class"]
    return {"class": cls, "formal_noninferiority_10pct": bool(hi99 < 1.10), "better_by_Q": better,
            "P-EF200_r1000": rp, "P-EF200_ci95": [float(p["ratio_ci95_lo"]), float(p["ratio_ci95_hi"])],
            "P-EF200_ci99": [lo99, hi99], "P-EF200_p_holm": float(p["p_holm"]), "P-EF12_r1000": rr,
            "P-EF12_ci95": [float(q["ratio_ci95_lo"]), float(q["ratio_ci95_hi"])], "P-EF12_p_holm": float(q["p_holm"])}


def boot_median(x, B, rng):
    x = np.asarray(x, float)
    return np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)


def evaluate(mx, rowsB, conB, conX, rep, lrn, neu, mech):
    from scipy.stats import mannwhitneyu
    from benchmarks.diagnostics import holm
    bs, crit = mx["bootstrap"], mx["criteria"]
    res = {"hypotheses": {}, "quality": {}, "neutral": {}, "repetition": {}, "context": {}, "exploratory": {}}
    v = {}
    for r in rowsB:
        v.setdefault((r["instance"], r["arm"]), []).append(r)
    # ---- manipulation check
    rp = {}
    for r in rep:
        rp.setdefault((r["instance"], r["arm"]), []).append(r)
    for (inst, arm), rs in sorted(rp.items()):
        res["repetition"][f"{inst}|{arm}"] = {
            "var_slot_repeat_share_median": float(np.nanmedian([r["var_slot_repeat_share"] for r in rs])),
            "pmf_slot_repeat_share_median": float(np.median([r["pmf_slot_repeat_share"] for r in rs])),
            "requests_to_U1000_median": float(np.median([r["requests_to_U1000"] for r in rs])),
            "requests_to_U1000_max": float(max(r["requests_to_U1000"] for r in rs))}
    man = {arm: all(res["repetition"][f"{inst}|{arm}"]["var_slot_repeat_share_median"] <= crit["manipulation_nr"]
                    for inst in mx["instances"]) for arm in ("C5", "C7")}
    req = {}
    for inst in mx["instances"]:
        for a_, b_ in (("C5", "C4"), ("C7", "C6")):
            x = [r["requests_to_U1000"] for r in rp[(inst, a_)]]
            y = [r["requests_to_U1000"] for r in rp[(inst, b_)]]
            req[f"{inst}|{a_}/{b_}"] = dict(zip(("ratio", "lo", "hi"), C.ratio_ci(x, y, 0.95, bs["replicates"],
                                                                                 bs["seed"])))
    res["repetition"]["requests_ratio"] = req
    # ---- quality rules
    q = res["quality"]
    q["H-NR"] = rule_Q(conB, "NR", "C5", "C4", "R1000")
    q["H-NR (C7/C6)"] = rule_Q(conB, "NR", "C7", "C6", "R1000")
    q["H-NR-Q"] = rule_NW(conB, "NR", "C5", "C4", rowsB, bs)
    q["H-NR-Q (C7/C6)"] = rule_NW(conB, "NR", "C7", "C6", rowsB, bs)
    q["H-LAP-Q"] = rule_NW(conB, "LAP", "C6", "C4", rowsB, bs)
    q["H-LAP-Q (C7/C5)"] = rule_NW(conB, "LAP", "C7", "C5", rowsB, bs)
    q["H-LAP-Q (C3/C2)"] = rule_NW(conB, "LAP", "C3", "C2", rowsB, bs)
    q["H-REP HB4 (C2/C1)"] = rule_Q(conB, "REP", "C2", "C1", 1000)
    q["H-REP HB2 (C4/C2)"] = rule_Q(conB, "REP", "C4", "C2", 1000)
    # ---- retention H-LAP-R
    rng = np.random.default_rng(bs["seed"])
    y1, y2, y3 = ([float(r["igd_plus_U1000"]) for r in v[("P-EF200", a)]] for a in ("C1", "C2", "C3"))
    b1, b2, b3 = (boot_median(y, bs["replicates"], rng) for y in (y1, y2, y3))
    ret = (np.median(y1) - np.median(y3)) / (np.median(y1) - np.median(y2))
    bret = (b1 - b3) / (b1 - b2)
    lo, hi = float(np.quantile(bret, 0.025)), float(np.quantile(bret, 0.975))
    rc = crit["retention"]
    res["quality"]["H-LAP-R"] = {"retention": float(ret), "ci95": [lo, hi],
                                 "class": ("apoyado" if ret >= rc["point"] and lo >= rc["lower"] else
                                           "contradicho" if hi < rc["point"] else "no concluyente")}
    # ---- neutral concentration
    by = {}
    for r in neu:
        by.setdefault(r["arm"], []).append(float(r["concentration"]))
    nulls = {lap: C.null_concentration(laplace=lap) for lap in (1.0, 2.0)}
    res["neutral"]["null"] = {f"laplace{lap:g}": {"mean": float(n.mean()), "q99": float(np.quantile(n, 0.99))}
                              for lap, n in nulls.items()}
    e1 = {}
    for arm, c in sorted(by.items()):
        rec = {"n": len(c), "concentration_median": float(np.median(c))}
        if arm in LAPLACE:
            nm = float(nulls[LAPLACE[arm]].mean())
            m, lo_, hi_ = C.diff_ci(c, np.zeros(1) + nm, 0.95, bs["replicates"], bs["seed"])
            rec.update(own_null_mean=nm, excess_median=m, excess_ci95=[lo_, hi_],
                       share_above_own_null_q99=float(np.mean(np.array(c) > np.quantile(nulls[LAPLACE[arm]], 0.99))))
        e1[arm] = rec
    res["neutral"]["E1"] = e1
    for fam in ("N", "E2"):
        pairs = mx["families"][fam]
        out, ps = {}, []
        for a_, b_ in pairs:
            x, y = by[a_.rstrip("n")], by[b_.rstrip("n")]
            d, lo_, hi_ = C.diff_ci(x, y, 0.95, bs["replicates"], bs["seed"])
            p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            ps.append(p)
            out[f"{a_}-{b_}"] = {"d_median": d, "ci95": [lo_, hi_], "p": p}
        for k, ph in zip(out, holm(ps)):
            out[k]["p_holm"] = float(ph)
        if fam == "E2":
            for k, e in out.items():
                e["class"] = ("apoyado (sin concentración adicional)" if e["ci95"][1] <= crit["E2_margin"] else
                              "contradicho (concentración adicional)" if (e["d_median"] > crit["E2_margin"]
                                                                          and e["p_holm"] < 0.05) else
                              "no concluyente")
        res["neutral"][fam] = out
    s = res["neutral"]["N"]["C6n-C4n"]
    res["neutral"]["H-LAP-S"] = {
        **s, "C6n_median": e1["C6"]["concentration_median"],
        "class": ("apoyado" if (s["ci95"][1] < 0 and s["p_holm"] < 0.05 and
                                e1["C6"]["concentration_median"] <= crit["lap_neutral_abs"]) else
                  "contradicho" if s["ci95"][0] >= 0 else "no concluyente")}
    # ---- context (descriptive, Holm within CTX)
    for a_, b_ in mx["families"]["CTX"]:
        for inst in mx["instances"]:
            r = _get(conX, "CTX", inst, a_, b_, 1000)
            res["context"][f"{inst}|{a_}/{b_}"] = {"ratio": float(r["ratio_medians"]),
                                                   "ci95": [float(r["ratio_ci95_lo"]), float(r["ratio_ci95_hi"])],
                                                   "p_holm": float(r["p_holm"]), "a12": float(r["a12_a_better"])}
    # ---- exploratory: interaction NR x LAP (log ratio), learning medians, mechanics medians
    inter = {}
    rng = np.random.default_rng(bs["seed"])
    for inst in mx["instances"]:
        for cut in ("igd_plus_U1000", "igd_plus_UR1000"):
            y = {a: [float(r[cut]) for r in v[(inst, a)]] for a in ("C4", "C5", "C6", "C7")}
            m = {a: np.median(t) for a, t in y.items()}
            bm = {a: boot_median(t, bs["replicates"], rng) for a, t in y.items()}
            pt = np.log(m["C7"] / m["C6"]) - np.log(m["C5"] / m["C4"])
            bt = np.log(bm["C7"] / bm["C6"]) - np.log(bm["C5"] / bm["C4"])
            inter[f"{inst}|{cut}"] = {"interaction_ratio": float(np.exp(pt)),
                                      "ci95": [float(np.exp(np.quantile(bt, 0.025))),
                                               float(np.exp(np.quantile(bt, 0.975)))]}
    res["exploratory"]["interaction_NRxLAP"] = inter
    lk = ("recall_now", "recall_gap", "p_regen_best", "concentration", "own_dir_lift", "misplaced_share",
          "elite_life")
    lr = {}
    for r in lrn:
        lr.setdefault(f"{r['instance']}|{r['arm']}", []).append(r)
    res["exploratory"]["learning"] = {k: {m: float(np.nanmedian([C.fnum(r[m]) if C.fnum(r[m]) is not None else np.nan
                                                                for r in rs])) for m in lk} for k, rs in lr.items()}
    mk = ("success_rate", "near_le1", "first_front_hit_U", "functional_novelty")
    me = {}
    for r in mech:
        me.setdefault(f"{r['instance']}|{r['arm']}", []).append(r)
    # first_front_hit_U is None when no exact-front point was found: median over the runs that found one
    res["exploratory"]["mechanics"] = {k: {m: float(np.nanmedian([np.nan if r[m] is None else float(r[m]) for r in rs]))
                                           for m in mk} for k, rs in me.items()}
    # ---- hypotheses and candidates
    H = res["hypotheses"]
    H["H-NR-M (manipulación)"] = "cumplida" if all(man.values()) else f"no cumplida {man}"
    H["H-NR (C5/C4, R1000)"] = q["H-NR"]["class"]
    H["H-NR-Q (C5/C4, U1000)"] = q["H-NR-Q"]["class"] + (" (mejor por Q: " + q["H-NR-Q"]["better_by_Q"] + ")")
    H["H-LAP-S (C6n-C4n)"] = res["neutral"]["H-LAP-S"]["class"]
    H["H-LAP-Q (C6/C4, U1000)"] = q["H-LAP-Q"]["class"]
    H["H-LAP-R (retención)"] = q["H-LAP-R"]["class"]
    H["H-REP HB4 (C2/C1)"] = q["H-REP HB4 (C2/C1)"]["class"]
    H["H-REP HB2 (C4/C2)"] = q["H-REP HB2 (C4/C2)"]["class"]
    # candidate conditions computed on dedicated contrasts against C4 (family CAND, Holm over arms x cuts)
    res["candidates"] = candidates(mx, rowsB, res, bs, crit)
    return res


def candidates(mx, rowsB, res, bs, crit):
    from scipy.stats import mannwhitneyu
    from benchmarks.diagnostics import holm
    v = {}
    for r in rowsB:
        v.setdefault((r["instance"], r["arm"]), []).append(r)
    out = {}
    for inst in mx["instances"]:
        cells, ps = [], []
        for arm in ("C5", "C6", "C7"):
            for cut in ("igd_plus_UR1000", "igd_plus_U250", "igd_plus_U1000"):
                x = [float(r[cut]) for r in v[(inst, arm)]]
                y = [float(r[cut]) for r in v[(inst, "C4")]]
                rr, lo, hi = C.ratio_ci(x, y, 0.95, bs["replicates"], bs["seed"])
                p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
                cells.append((arm, cut, rr, lo, hi, p))
                ps.append(p)
        for (arm, cut, rr, lo, hi, p), ph in zip(cells, holm(ps)):
            out.setdefault(arm, {})[f"{inst}|{cut}"] = {"ratio": rr, "ci95": [lo, hi], "p": p, "p_holm": float(ph)}
    final = {}
    for arm, d in out.items():
        a, b = d["P-EF200|igd_plus_U1000"], d["P-EF12|igd_plus_U1000"]
        nw = (not (a["p_holm"] < 0.05 and a["ratio"] > 1)) and a["ratio"] <= 1.05 and b["ratio"] <= 1.05 \
            and not (b["p_holm"] < 0.05 and b["ratio"] > 1)
        r200, r12 = d["P-EF200|igd_plus_UR1000"], d["P-EF12|igd_plus_UR1000"]
        qr = r200["ratio"] <= 0.95 and r200["p_holm"] < 0.05 and r12["ratio"] <= 1.05 and \
            not (r12["p_holm"] < 0.05 and r12["ratio"] > 1)
        e2 = res["neutral"]["E2"][f"{arm}n-C2n"]
        st = e2["ci95"][1] <= crit["E2_margin"]
        final[arm] = {"NW_U1000_vs_C4": bool(nw), "Q_R1000_vs_C4": bool(qr), "E2_vs_C2n": bool(st),
                      "candidate": bool(nw and qr and st), "contrasts": d}
    return final


def cmd_analyze(a):
    mx = _check_frozen()
    os.makedirs(OUT, exist_ok=True)
    bs = mx["bootstrap"]
    lb, la = mx["lineB"], mx["lineA"]
    SB.run_dir = lambda spec, proto, seed, neutral=False: run_dir(mx, spec, proto, seed, neutral)
    rowsB, refs = C.quality(mx, lb["arms"], lb["seeds"])
    rowsA, _ = C.quality(mx, la["arms"], la["seeds"])
    for r in rowsB + rowsA:          # B_sol prefix as a contrast cut (same trace, first 1000 requests)
        for m in mx["contrast_metrics"]:
            r[f"{m}_UR1000"] = r[f"{m}_R1000"]
    C.write_csv(os.path.join(OUT, "lineB_per_seed.csv"), rowsB)
    C.write_csv(os.path.join(OUT, "lineA_per_seed.csv"), rowsA)
    C.write_csv(os.path.join(OUT, "lineB_summary.csv"),
                S.summarize(rowsB, {"instances": mx["instances"], "arms": lb["arms"], "budget": mx["budget"]}))
    C.write_csv(os.path.join(OUT, "lineA_summary.csv"),
                S.summarize(rowsA, {"instances": mx["instances"], "arms": la["arms"], "budget": mx["budget"]}))
    fake = C._fake(mx, lb["arms"], lb["seeds"])
    famB = {k: mx["families"][k] for k in ("NR", "LAP", "REP")}
    conB = SB.contrasts(rowsB, dict(fake, contrast_families=famB))
    conB = C.add_ratio_ci(conB, rowsB, 0.95, bs["replicates"], bs["seed"])
    allarms = dict(lb["arms"], **la["arms"])
    conX = SB.contrasts(rowsB + rowsA, dict(C._fake(mx, allarms, lb["seeds"]),
                                            contrast_families={"CTX": mx["families"]["CTX"]}))
    conX = C.add_ratio_ci(conX, rowsB + rowsA, 0.95, bs["replicates"], bs["seed"])
    C.write_csv(os.path.join(OUT, "lineB_contrasts.csv"), conB)
    C.write_csv(os.path.join(OUT, "context_contrasts.csv"), conX)
    mech = SB.mechanics(fake, refs)
    C.write_csv(os.path.join(OUT, "lineB_mechanics_per_seed.csv"), mech)
    lrn = SB.learning(fake)
    C.write_csv(os.path.join(OUT, "lineB_learning_per_seed.csv"), lrn)
    neu = SB.learning(dict(fake, neutral_arms=lb["neutral_arms"]), neutral=True)
    C.write_csv(os.path.join(OUT, "neutral_per_seed.csv"), neu)
    rep = repetition(mx, lb["arms"])
    C.write_csv(os.path.join(OUT, "lineB_repetition_per_seed.csv"), rep)
    res = evaluate(mx, rowsB, conB, conX, rep, lrn, neu, mech)
    with open(os.path.join(OUT, "results_B1c.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({"hypotheses": res["hypotheses"],
                      "candidates": {k: {kk: vv for kk, vv in d.items() if kk != "contrasts"}
                                     for k, d in res["candidates"].items()}}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "freeze", "analyze"):
        sub.add_parser(name)
    for name in ("verify_b1b", "run"):
        p = sub.add_parser(name)
        p.add_argument("--jobs", type=int, default=10)
        if name == "run":
            p.add_argument("--block", choices=["lineB", "neutral", "lineA"])
    a = ap.parse_args()
    _bind()
    {"plan": cmd_plan, "freeze": cmd_freeze, "verify_b1b": cmd_verify_b1b, "run": cmd_run,
     "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
