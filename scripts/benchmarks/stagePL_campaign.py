"""Stage PL campaigns (docs/stages/stagePL_design.md; record docs/stages/stagePL.md).

    python scripts/benchmarks/stagePL_campaign.py --matrix PL1 freeze | run [--jobs N] | analyze

Execution, quality, bootstrap and contrast code are the unchanged Stage A / B / B1b functions. This script adds:
the per-mechanism (PMF slot vs U1-NR slot) analysis of the generated architectures, the observation-set
diagnostics of <run>/stagePL_log.jsonl, the pre-registered classification rules of the design (§3, §4) and the
structured gate record data/benchmarks/analysis/stagePL/gates.json.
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

MATRICES = {"PL1": "stagePL_1.yaml", "PL2A": "stagePL_2A.yaml", "PL2B": "stagePL_2B.yaml",
            "PL3": "stagePL_3.yaml", "V": "stagePL_V.yaml", "F1": "stagePL_F1.yaml"}
# F2 (stagePL_F2.yaml) was pre-registered in docs/stages/stagePL_schedule_design.md §7 but not run: Gate F1 found no
# candidate. decide_f2 is kept as the frozen decision rule.
ANALYSIS = os.path.join(ROOT, "data", "benchmarks", "analysis", "stagePL")
GATES = os.path.join(ANALYSIS, "gates.json")
CTX = {}
N_VAR_SLOTS = 10            # U1-NR slots: positions r * Nq + i with r < round(0.5 * 4) = 2, Nq = 5


def _paths(tag):
    return {"MATRIX": os.path.join(ROOT, "benchmark_configs", "matrices", MATRICES[tag]),
            "RUNS": os.path.join(ROOT, "data", "benchmarks", "runs", f"stagePL_{tag}"),
            "OUT": os.path.join(ANALYSIS, tag)}


def _bind(tag):
    p = _paths(tag)
    CTX.update(p, tag=tag)
    C.RUNS, C.FAILED, C.OUT, C.MATRIX = p["RUNS"], os.path.join(p["RUNS"], "_failed_attempts"), p["OUT"], p["MATRIX"]


def run_dir(mx, spec, proto, seed, neutral=False):
    return os.path.join(CTX["RUNS"], proto, spec["variant"] + ("__neutral" if neutral else ""), f"seed_{seed:03d}")


def _exec(job):
    _bind(job[-1])
    return C._execute(job[:-1], CTX["RUNS"])


CODE = ("stageB.py", "stagePL.py", "variants.py")


# ------------------------------------------------------------------------------------------- freeze / run --

def cmd_freeze(a):
    mx = C.load_matrix(CTX["MATRIX"])
    if mx.get("status") != "frozen":
        sys.exit("matrix not frozen")
    used = set(C.seeds(mx["lineB"]["seeds"]))
    if used & set(C.seeds(mx["reserved_seeds"])):
        sys.exit("reserved seeds in the matrix")
    if os.path.exists(CTX["RUNS"]):
        sys.exit("runs already exist: the matrix cannot be (re)frozen")
    variants = sorted({s["variant"] for s in mx["lineB"]["arms"].values()})
    from benchmarks.provenance import code_state
    rec = {"matrix_sha256": C.sha(CTX["MATRIX"]), "variants": {v: C.sha(S.var_path(v)) for v in variants},
           "protocols": {p: C.sha(S.proto_path(p)) for p in sorted({i["protocol"] for i in mx["instances"].values()} |
                                                                   {mx["neutral_protocol"]})},
           "design_sha256": C.sha(os.path.join(ROOT, "docs", "stages", "stagePL_design.md")),
           "code": {f: C.sha(os.path.join(ROOT, "benchmarks", f)) for f in CODE},
           "jobs": len(C.jobs(mx)), "code_state": code_state()}
    os.makedirs(CTX["OUT"], exist_ok=True)
    with open(os.path.join(CTX["OUT"], "freeze.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("matrix_sha256", "jobs")}, indent=1))


def _check_frozen(strict=True):
    mx = C.load_matrix(CTX["MATRIX"])
    fz = os.path.join(CTX["OUT"], "freeze.json")
    if mx.get("status") != "frozen" or not os.path.exists(fz):
        sys.exit("run `freeze` first")
    with open(fz) as f:
        rec = json.load(f)
    if rec["matrix_sha256"] != C.sha(CTX["MATRIX"]) or \
            any(C.sha(S.var_path(v)) != h for v, h in rec["variants"].items()):
        sys.exit("matrix or variants changed since freeze.json")
    changed = [f for f, h in rec["code"].items() if C.sha(os.path.join(ROOT, "benchmarks", f)) != h]
    if changed:
        # runs need the frozen code; the analysis of finished runs only reads their artifacts
        if strict:
            sys.exit(f"benchmark code changed since freeze.json: {changed}")
        print(f"note: benchmark code changed since freeze ({changed}); analysing the stored runs", file=sys.stderr)
    return mx


def cmd_run(a):
    mx = _check_frozen()
    js = [j + (CTX["tag"],) for j in C.jobs(mx)]
    print(f"{len(js)} runs", flush=True)
    bad = C._pool(_exec, js, a.jobs)
    print("done; problems:", len(bad))
    if bad:
        sys.exit(1)


# ---------------------------------------------------------------------------------- per-mechanism analysis --

def _dplus(z, front):
    """IGD+-type distance of one normalised point to the normalised exact front (offline only)."""
    return float(np.min(np.sqrt((np.maximum(z[None, :] - front, 0) ** 2).sum(1))))


def slot_metrics(mx, arms, refs):
    """Per run, separately for U1-NR slots (generation >= 1, position < 10) and PMF slots: requests, share of new
    distinct architectures, archive-entry rate (not dominated by anything evaluated before), median normalised
    d+ of the new architectures to the exact front, and the exact-front points first discovered by each slot.
    Up to the 1000th distinct architecture."""
    from benchmarks import indicators as I
    from benchmarks.budget import requests_to_reach
    out = []
    for inst, ispec in mx["instances"].items():
        ref = refs[inst]
        frontN = I.normalize(np.asarray(ref["front"], float), ref)
        frows = set(int(r) for r in ref["rows"])
        for arm, spec in arms.items():
            for s in C.seeds(mx["lineB"]["seeds"]):
                d = run_dir(mx, spec, ispec["protocol"], s)
                t = S.load_trace(d)
                F = S.to_min(t["objectives"], t["objective_senses"])
                rows, gen, pos = t["row"], t["generation"], t["position"]
                need = requests_to_reach(rows, 1000) or len(rows)
                acc = {k: {"req": 0, "new": 0, "enter": 0, "dplus": [], "front": 0} for k in ("var", "pmf")}
                seen, evF = set(), []
                for k in range(need):
                    slot = "var" if (gen[k] >= 1 and pos[k] < N_VAR_SLOTS) else "pmf"
                    a = acc[slot]
                    a["req"] += 1
                    r = int(rows[k])
                    if r in seen:
                        continue
                    seen.add(r)
                    a["new"] += 1
                    f = F[k]
                    if evF:
                        E = np.asarray(evF)
                        dom = np.any(np.all(E <= f, axis=1) & np.any(E < f, axis=1))
                    else:
                        dom = False
                    a["enter"] += int(not dom)
                    a["dplus"].append(_dplus(I.normalize(f[None, :], ref)[0], frontN))
                    a["front"] += int(r in frows)
                    evF.append(f)
                rec = {"instance": inst, "arm": arm, "seed": s, "requests_to_U1000": int(need)}
                for slot, a in acc.items():
                    rec[f"{slot}_requests"] = a["req"]
                    rec[f"{slot}_new_share"] = a["new"] / a["req"] if a["req"] else float("nan")
                    rec[f"{slot}_entry_rate"] = a["enter"] / a["new"] if a["new"] else float("nan")
                    rec[f"{slot}_dplus_median"] = float(np.median(a["dplus"])) if a["dplus"] else float("nan")
                    rec[f"{slot}_front_found"] = a["front"]
                out.append(rec)
    return out


def set_metrics(mx, arms, neutral=False, gmax=None):
    """Observation-set diagnostics from stagePL_log.jsonl (arms with stagePL only), median per run."""
    out = []
    targets = [(mx["neutral_protocol"], "neutral")] if neutral else [(i["protocol"], k) for k, i in mx["instances"].items()]
    for proto, inst in targets:
        for arm, spec in arms.items():
            for s in C.seeds(mx["lineB"]["seeds"]):
                p = os.path.join(run_dir(mx, spec, proto, s, neutral), "stagePL_log.jsonl")
                if not os.path.exists(p):
                    continue
                recs = {}
                with open(p) as f:
                    for line in f:
                        r = json.loads(line)
                        if gmax is None or r["g"] <= gmax:
                            recs[(r["g"], r["i"])] = r
                if not recs:
                    continue
                v = list(recs.values())
                rec = {"instance": inst, "arm": arm, "seed": s}
                for k in ("n", "n_geno", "n_func", "n_clusters", "mean_hamming", "entropy", "tau"):
                    xs = [r[k] for r in v if k in r]
                    if xs:
                        rec[k] = float(np.median(xs))
                if "n_clusters" in rec and rec.get("n"):
                    rec["cluster_ratio"] = rec["n_clusters"] / rec["n"]
                if "n_func" in rec and rec.get("n"):
                    rec["func_ratio"] = rec["n_func"] / rec["n"]
                last = [r for r in v if r["g"] == max(x["g"] for x in v)]
                rec["entropy_last"] = float(np.mean([r["entropy"] for r in last]))
                out.append(rec)
    return out


# ------------------------------------------------------------------------------------------ classification --

def _row(con, fam, inst, a_, b_, u, metric="igd_plus"):
    for r in con:
        if (r["family"], r["instance"], r["a"], r["b"], str(r["U"]), r["metric"]) == (fam, inst, a_, b_, str(u), metric):
            return r
    raise KeyError((fam, inst, a_, b_, u, metric))


def classify(con, fam, a_, b_, primary, secondary, rule="pl2"):
    """Design §3 (rule b1b: B1b §10.2, the secondary instance must not deteriorate) and §4.2 (rule pl2: the
    secondary instance only tags the result): SUPPORTED (+ tag), CONTRADICTED or INCONCLUSIVE."""
    p1000, p250, s1000 = (_row(con, fam, primary, a_, b_, 1000), _row(con, fam, primary, a_, b_, 250),
                          _row(con, fam, secondary, a_, b_, 1000))
    rp, rp250, rs = float(p1000["ratio_medians"]), float(p250["ratio_medians"]), float(s1000["ratio_medians"])
    sig = float(p1000["p_holm"]) < 0.05
    s_sig = float(s1000["p_holm"]) < 0.05
    out = {"primary": primary, f"{primary}_r1000": rp,
           f"{primary}_ci95": [float(p1000["ratio_ci95_lo"]), float(p1000["ratio_ci95_hi"])],
           f"{primary}_p_holm": float(p1000["p_holm"]), f"{primary}_a12": float(p1000["a12_a_better"]),
           f"{primary}_r250": rp250, f"{secondary}_r1000": rs,
           f"{secondary}_ci95": [float(s1000["ratio_ci95_lo"]), float(s1000["ratio_ci95_hi"])],
           f"{secondary}_p_holm": float(s1000["p_holm"])}
    sec_ok = rule != "b1b" or (rs <= 1.05 and not (s_sig and rs > 1))
    if rp <= 0.95 and sig and rp250 <= 1.00 and sec_ok:
        if rs <= 0.95 and s_sig:
            tag = "consistent"
        elif s_sig and rs > 1:
            tag = "with cost on " + secondary
        else:
            tag = "instance-dependent" if rs > 0.95 or not s_sig else "consistent"
        out["class"], out["tag"] = "SUPPORTED", tag
    elif float(p1000["ratio_ci95_lo"]) > 0.95:
        out["class"] = "CONTRADICTED"
    else:
        out["class"] = "INCONCLUSIVE"
    return out


def interaction(rows, a_, b_, inst1, inst2, B, seed):
    """Ratio of ratios [a/b]_inst1 / [a/b]_inst2 of median IGD+ U1000, bootstrap CI (independent resampling)."""
    v = {}
    for r in rows:
        v.setdefault((r["instance"], r["arm"]), []).append(float(r["igd_plus_U1000"]))
    rng = np.random.default_rng(seed)
    x = {k: np.array(vv) for k, vv in v.items()}
    pt = (np.median(x[(inst1, a_)]) / np.median(x[(inst1, b_)])) / (np.median(x[(inst2, a_)]) / np.median(x[(inst2, b_)]))
    bs = []
    for _ in range(B):
        m = {k: np.median(rng.choice(x[k], len(x[k]))) for k in [(inst1, a_), (inst1, b_), (inst2, a_), (inst2, b_)]}
        bs.append((m[(inst1, a_)] / m[(inst1, b_)]) / (m[(inst2, a_)] / m[(inst2, b_)]))
    return {"ratio": float(pt), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def write_gate(rec):
    os.makedirs(ANALYSIS, exist_ok=True)
    g = json.load(open(GATES)) if os.path.exists(GATES) else []
    g = [x for x in g if x["stage"] != rec["stage"]]
    g.append(rec)
    with open(GATES, "w") as f:
        json.dump(g, f, indent=1, default=float)


def read_gate(stage):
    if not os.path.exists(GATES):
        return None
    for x in json.load(open(GATES)):
        if x["stage"] == stage:
            return x
    return None


# ------------------------------------------------- final schedule stage (docs/stages/stagePL_schedule_design.md) --

def _r(con, fam, inst, a_, b_, u):
    r = _row(con, fam, inst, a_, b_, u)
    return {"ratio": float(r["ratio_medians"]), "ci95": [float(r["ratio_ci95_lo"]), float(r["ratio_ci95_hi"])],
            "p_holm": float(r["p_holm"]), "a12": float(r["a12_a_better"])}


def gate_f1(mx, con, res):
    """Design §6: G1-G5 for each candidate; candidate = all pass; tie-break by geometric mean of 8 ratios."""
    g = mx["gateF1"]
    fam = next(f for f, pl in mx["families"].items() if [g["candidates"][0], g["reference"]] in [list(x) for x in pl])
    ref, pri, saf = g["reference"], g["primary"], g["safety"]
    med_ = res["medians"]
    out = {"candidates": {}}
    for X in g["candidates"]:
        R = {f"{inst}_{u}": _r(con, fam, inst, X, ref, u) for inst in (pri, saf) for u in ("R1000", 100, 250, 500, 1000)}
        G1 = (R[f"{pri}_1000"]["ratio"] <= g["G1"]["ratio_max"] and R[f"{pri}_1000"]["ci95"][1] < g["G1"]["ci95_hi_max"]
              and R[f"{pri}_1000"]["a12"] >= g["G1"]["a12_min"])
        G2 = all(R[f"{inst}_{u}"]["ratio"] <= g["G2"]["ratio_max"] for inst in (pri, saf) for u in g["G2"]["cuts"])
        G3 = R[f"{saf}_1000"]["ratio"] <= g["G3"]["ratio_max"]
        req = {inst: med_[f"{inst}|{X}"]["requests_to_U1000"] / med_[f"{inst}|{ref}"]["requests_to_U1000"]
               for inst in (pri, saf)}
        G4 = R[f"{pri}_R1000"]["ratio"] <= g["G4"]["R1000_ratio_max"] and all(v <= g["G4"]["requests_ratio_max"]
                                                                            for v in req.values())
        cX = med_[f"neutral|{X}"]["neutral_concentration"]
        cmax = max(med_[f"neutral|{ref}"]["neutral_concentration"], med_[f"neutral|{g['endpoint_arm']}"]["neutral_concentration"])
        G5 = cX <= cmax
        gm = float(np.exp(np.mean([np.log(R[f"{inst}_{u}"]["ratio"]) for inst in (pri, saf)
                                   for u in ("R1000", 100, 250, 1000)])))
        out["candidates"][X] = {"ratios": R, "requests_ratio": req, "neutral_concentration": cX,
                                "neutral_concentration_max_E5_H50": cmax, "geo_mean": gm,
                                "G1": G1, "G2": G2, "G3": G3, "G4": G4, "G5": G5, "pass": all((G1, G2, G3, G4, G5))}
    ok = [X for X, v in out["candidates"].items() if v["pass"]]
    out["candidate"] = min(ok, key=lambda X: out["candidates"][X]["geo_mean"]) if ok else None
    out["decision"] = (f"CANDIDATE {out['candidate']} -> F2" if ok else
                       "NO CANDIDATE: line closed after F1, C5 kept (result C)")
    return out


def decide_f2(mx, con, rows, res):
    """Design §7: O1-O4 and the A / B / C classification for the frozen candidate X vs E5."""
    d = mx["decisionF2"]
    X, ref, pri, saf, fam = d["candidate"], d["reference"], d["primary"], d["safety"], d["family"]
    bs = mx["bootstrap"]
    med_ = res["medians"]

    def ni(inst, u):
        key = f"igd_plus_U{u}"
        x = [float(r[key]) for r in rows if r["instance"] == inst and r["arm"] == X]
        y = [float(r[key]) for r in rows if r["instance"] == inst and r["arm"] == ref]
        pt, lo, hi = C.ratio_ci(x, y, 0.95, bs["replicates"], bs["seed"])
        _, lo99, hi99 = C.ratio_ci(x, y, 0.99, bs["replicates"], bs["seed"])
        return {"ratio": pt, "ci95": [lo, hi], "ci99_descriptive": [lo99, hi99], "met": bool(hi < d["margin"])}
    R = {f"{inst}_{u}": _r(con, fam, inst, X, ref, u) for inst in (pri, saf) for u in ("R1000", 100, 250, 500, 1000)}
    O1 = {inst: ni(inst, 250) for inst in (pri, saf)}
    O2 = R[f"{pri}_1000"]["ratio"] <= 0.95 and R[f"{pri}_1000"]["p_holm"] < 0.05
    O3 = ni(saf, 1000)
    req = {inst: med_[f"{inst}|{X}"]["requests_to_U1000"] / med_[f"{inst}|{ref}"]["requests_to_U1000"] for inst in (pri, saf)}
    O4 = R[f"{pri}_R1000"]["ratio"] <= 1.00 and all(v <= 1.10 for v in req.values())
    O1m = all(v["met"] for v in O1.values())
    partial = any(R[f"{inst}_{u}"]["ratio"] <= 0.95 and R[f"{inst}_{u}"]["p_holm"] < 0.05
                  for inst in (pri, saf) for u in ("R1000", 250, 1000))
    cls = "A" if (O1m and O2 and O3["met"] and O4) else ("B" if (O2 or partial) else "C")
    return {"candidate": X, "ratios": R, "O1_early_noninferiority": O1, "O1": O1m, "O2_final_improvement": O2,
            "O3_safety_noninferiority": O3, "O4_efficiency": O4, "requests_ratio": req, "class": cls}


# ----------------------------------------------------------------------------------------------- analysis --

def med(rows, arm, inst, key):
    xs = [float(r[key]) for r in rows if r["arm"] == arm and r["instance"] == inst and r.get(key) not in (None, "")
          and not (isinstance(r[key], float) and np.isnan(r[key]))]
    return float(np.median(xs)) if xs else float("nan")


def cmd_analyze(a):
    mx = _check_frozen(strict=False)
    out = CTX["OUT"]
    os.makedirs(out, exist_ok=True)
    lb, bs = mx["lineB"], mx["bootstrap"]
    SB.run_dir = lambda spec, proto, seed, neutral=False: run_dir(mx, spec, proto, seed, neutral)
    rows, refs = C.quality(mx, lb["arms"], lb["seeds"])
    C.write_csv(os.path.join(out, "per_seed.csv"), rows)
    C.write_csv(os.path.join(out, "summary.csv"),
                S.summarize(rows, {"instances": mx["instances"], "arms": lb["arms"], "budget": mx["budget"]}))
    fake = C._fake(mx, lb["arms"], lb["seeds"])
    for r in rows:
        for m in mx["contrast_metrics"]:
            r[f"{m}_UR1000"] = r[f"{m}_R1000"]
    con = SB.contrasts(rows, dict(fake, contrast_families=mx["families"]))
    con = C.add_ratio_ci(con, rows, 0.95, bs["replicates"], bs["seed"])
    C.write_csv(os.path.join(out, "contrasts.csv"), con)
    lrn = SB.learning(fake)
    C.write_csv(os.path.join(out, "learning_per_seed.csv"), lrn)
    neu = SB.learning(dict(fake, neutral_arms=lb["neutral_arms"]), neutral=True)
    C.write_csv(os.path.join(out, "neutral_per_seed.csv"), neu)
    slots = slot_metrics(mx, lb["arms"], refs)
    C.write_csv(os.path.join(out, "slots_per_seed.csv"), slots)
    sets = set_metrics(mx, lb["arms"]) + set_metrics(mx, {k: lb["arms"][k] for k in lb["neutral_arms"]}, True,
                                                     int(mx["neutral_generation"]))
    if sets:
        C.write_csv(os.path.join(out, "sets_per_seed.csv"), sets)
    res = {"matrix": mx["name"], "classes": {}, "medians": {}}
    for h in mx["hypotheses"]:
        res["classes"][h["id"]] = dict(classify(con, h["family"], h["a"], h["b"], h["primary"], h["secondary"],
                                                h.get("rule", "pl2")),
                                       contrast=f"{h['a']}/{h['b']}")
    for h in mx["hypotheses"]:
        if "noninferiority" in h:                      # formal non-inferiority on the secondary instance (99% CI)
            inst = h["secondary"]
            x = [float(r["igd_plus_U1000"]) for r in rows if r["instance"] == inst and r["arm"] == h["a"]]
            y = [float(r["igd_plus_U1000"]) for r in rows if r["instance"] == inst and r["arm"] == h["b"]]
            pt, lo, hi = C.ratio_ci(x, y, bs.get("level_noninferiority", 0.99), bs["replicates"], bs["seed"])
            res["classes"][h["id"]]["noninferiority"] = {"instance": inst, "margin": h["noninferiority"],
                                                         "ratio": pt, "ci99": [lo, hi],
                                                         "met": bool(hi < h["noninferiority"])}
    for it in mx.get("interactions", []):
        res.setdefault("interactions", {})[f"{it['a']}/{it['b']}"] = interaction(
            rows, it["a"], it["b"], it["inst1"], it["inst2"], bs["replicates"], bs["seed"])
    keys_q = ["igd_plus_U250", "igd_plus_U1000", "igd_plus_R1000", "hv_ratio_U1000", "front_coverage_U1000",
              "requests_to_U1000"]
    keys_l = ["concentration", "entropy_last", "p_regen_best", "own_dir_lift", "misplaced_share", "jsd_pmf"]
    keys_s = [f"{s}_{k}" for s in ("pmf", "var") for k in ("requests", "new_share", "entry_rate", "dplus_median",
                                                          "front_found")]
    keys_set = ["n", "n_func", "n_clusters", "cluster_ratio", "func_ratio", "mean_hamming", "entropy", "tau"]
    for inst in mx["instances"]:
        for arm in lb["arms"]:
            m = {k: med(rows, arm, inst, k) for k in keys_q}
            m.update({f"learn_{k}": med(lrn, arm, inst, k) for k in keys_l})
            m.update({k: med(slots, arm, inst, k) for k in keys_s})
            m.update({f"set_{k}": med(sets, arm, inst, k) for k in keys_set} if sets else {})
            res["medians"][f"{inst}|{arm}"] = m
    for arm in lb["neutral_arms"]:
        m = {f"neutral_{k}": med(neu, arm, "P-EF200", k) for k in keys_l}
        m.update({f"neutral_set_{k}": med(sets, arm, "neutral", k) for k in keys_set} if sets else {})
        res["medians"][f"neutral|{arm}"] = m
    if "gateF1" in mx:
        res["gateF1"] = gate_f1(mx, con, res)
    if "decisionF2" in mx:
        res["decisionF2"] = decide_f2(mx, con, rows, res)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res["classes"], indent=1, default=float))
    for k in ("gateF1", "decisionF2"):
        if k in res:
            print(k, json.dumps(res[k], indent=1, default=float))
    if "interactions" in res:
        print(json.dumps(res["interactions"], indent=1))


POOL = {"H50/E5": ("H50", "E5", ["PL2A", "PL2B", "PL3", "V"]), "E5/FRZ": ("E5", "FRZ", ["PL1", "PL2A", "PL2B", "PL3", "V"]),
        "H50/FRZ": ("H50", "FRZ", ["PL2A", "PL2B", "PL3", "V"]), "H50ME/E5": ("H50ME", "E5", ["PL2A", "V"])}
ALIAS = {"C5": "E5"}                     # PL-1 calls the C5 arm C5


def _pooled(data, a_, b_, inst, blocks, B, seed):
    """n-weighted mean of the per-block log ratios of median IGD+ U1000; bootstrap resampling within blocks."""
    rng = np.random.default_rng(seed)
    base = {(bl, k): np.asarray(data[(bl, inst, k)]) for bl in blocks for k in (a_, b_)}

    def est(smp):
        num = den = 0.0
        for bl in blocks:
            x, y = smp[(bl, a_)], smp[(bl, b_)]
            w = len(x) + len(y)
            num += w * np.log(np.median(x) / np.median(y))
            den += w
        return float(np.exp(num / den))
    bs = [est({k: rng.choice(v, len(v)) for k, v in base.items()}) for _ in range(B)]
    return est(base), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def cmd_pooled(a):
    """Descriptive cross-block summary (design: aggregate of the development blocks, plus the validation block
    reported separately): per-block ratios with CI and Holm p from each frozen analysis, and stratified pooled
    estimates over the development blocks and over all blocks. Not a confirmatory test."""
    data, per_block = {}, {}
    for tag in MATRICES:
        d = os.path.join(ANALYSIS, tag)
        if not os.path.exists(os.path.join(d, "per_seed.csv")):
            continue
        import csv
        with open(os.path.join(d, "per_seed.csv")) as f:
            for r in csv.DictReader(f):
                data.setdefault((tag, r["instance"], ALIAS.get(r["arm"], r["arm"])), []).append(float(r["igd_plus_U1000"]))
        with open(os.path.join(d, "contrasts.csv")) as f:
            for r in csv.DictReader(f):
                if r["metric"] == "igd_plus" and r["U"] == "1000" and r.get("status") == "tested":
                    k = f"{ALIAS.get(r['a'], r['a'])}/{ALIAS.get(r['b'], r['b'])}"
                    per_block.setdefault(k, {}).setdefault(tag, {})[r["instance"]] = {
                        "ratio": float(r["ratio_medians"]), "ci95": [float(r["ratio_ci95_lo"]), float(r["ratio_ci95_hi"])],
                        "p_holm": float(r["p_holm"]), "n_a": len(data[(tag, r["instance"], ALIAS.get(r["a"], r["a"]))])}
    out = {"_doc": cmd_pooled.__doc__, "per_block": {k: per_block.get(k, {}) for k in POOL}, "pooled": {}}
    for name, (a_, b_, blocks) in POOL.items():
        dev = [b for b in blocks if b != "V"]
        for label, bl in (("development", dev), ("all", blocks)):
            bl = [b for b in bl if (b, "P-EF200", a_) in data and (b, "P-EF200", b_) in data]
            for inst in ("P-EF200", "P-EF12"):
                r, ci = _pooled(data, a_, b_, inst, bl, 5000, 0)
                out["pooled"].setdefault(name, {}).setdefault(label, {})[inst] = {"ratio": r, "ci95": ci, "blocks": bl}
    os.makedirs(ANALYSIS, exist_ok=True)
    with open(os.path.join(ANALYSIS, "pooled.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["pooled"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True, choices=list(MATRICES))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("analyze")
    sub.add_parser("pooled")
    p = sub.add_parser("run")
    p.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    _bind(a.matrix)
    {"freeze": cmd_freeze, "run": cmd_run, "analyze": cmd_analyze, "pooled": cmd_pooled}[a.cmd](a)


if __name__ == "__main__":
    main()
