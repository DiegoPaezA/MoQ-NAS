"""Stage CL campaigns CL-T1 / CL-V (docs/stages/stageCL_design.md §6; record docs/stages/stageCL.md).

    python scripts/benchmarks/stageCL_campaign.py --matrix T1 plan | freeze | run [--block ..] [--jobs N] | analyze

Execution, quality, bootstrap and contrast code are the unchanged Stage A / B1 / B1b / B1c functions
(stageA_competitive, stageB_campaign, stageB1b_campaign, stageB1c_campaign: rules Q and NW). This script adds the
contextual stability and learning measurements read from <run>/stageCL_log.jsonl and the candidate rule of §6.3.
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
import stageB1c_campaign as K  # noqa: E402
import stageB_campaign as SB  # noqa: E402

MATRICES = {"T1": "stageCL_T1_exploratory.yaml", "T1b": "stageCL_T1b_iteration2.yaml",
            "V": "stageCL_V_validation.yaml"}
CTX = {}


def _paths(tag):
    return {"MATRIX": os.path.join(ROOT, "benchmark_configs", "matrices", MATRICES[tag]),
            "RUNS": os.path.join(ROOT, "data", "benchmarks", "runs", f"stageCL_{tag}"),
            "OUT": os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", tag)}


def _bind(tag):
    """Point the reused B1b helpers at the CL directories (commands and workers only, never at import)."""
    p = _paths(tag)
    CTX.update(p, tag=tag)
    C.RUNS, C.FAILED, C.OUT, C.MATRIX = p["RUNS"], os.path.join(p["RUNS"], "_failed_attempts"), p["OUT"], p["MATRIX"]


def run_dir(mx, spec, proto, seed, neutral=False):
    return os.path.join(CTX["RUNS"], proto, spec["variant"] + ("__neutral" if neutral else ""), f"seed_{seed:03d}")


def _exec(job):
    _bind(job[-1])
    return C._execute(job[:-1], CTX["RUNS"])


def _code_hashes():
    return {f: C.sha(os.path.join(ROOT, "benchmarks", f)) for f in ("stageB.py", "stageCL.py", "contextual.py")}


def cmd_plan(a):
    mx = C.load_matrix(CTX["MATRIX"])
    js = C.jobs(mx)
    from collections import Counter
    print(len(js), Counter(j[0] for j in js))


def cmd_freeze(a):
    mx = C.load_matrix(CTX["MATRIX"])
    if mx.get("status") != "frozen":
        sys.exit("matrix not frozen")
    used = set(C.seeds(mx["lineB"]["seeds"])) | set(C.seeds(mx["lineA"]["seeds"]))
    if used & set(C.seeds(mx["reserved_seeds"])):
        sys.exit("reserved seeds in the matrix")
    if os.path.exists(os.path.join(CTX["RUNS"], mx["instances"]["P-EF200"]["protocol"])):
        sys.exit("runs already exist: the matrix cannot be (re)frozen")
    variants = sorted({s["variant"] for s in mx["lineB"]["arms"].values()} |
                      {s["variant"] for s in mx["lineA"]["arms"].values()})
    from benchmarks.provenance import code_state
    rec = {"matrix_sha256": C.sha(CTX["MATRIX"]), "variants": {v: C.sha(S.var_path(v)) for v in variants},
           "protocols": {p: C.sha(S.proto_path(p)) for p in sorted({i["protocol"] for i in mx["instances"].values()}
                                                                   | {mx["neutral_protocol"]})},
           "design_sha256": C.sha(os.path.join(ROOT, "docs", "stages", "stageCL_design.md")),
           "code_sha256": _code_hashes(), "jobs": len(C.jobs(mx)), "code_state": code_state()}
    os.makedirs(CTX["OUT"], exist_ok=True)
    with open(os.path.join(CTX["OUT"], "freeze.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("matrix_sha256", "jobs")}, indent=1))


def _check_frozen(analysis=False):
    """Before running: matrix, variants, protocols and code must match freeze.json. For a re-analysis only a
    change of the code is tolerated (later iterations extend benchmarks/stageCL.py behind new options) and recorded."""
    mx = C.load_matrix(CTX["MATRIX"])
    fz = os.path.join(CTX["OUT"], "freeze.json")
    if mx.get("status") != "frozen" or not os.path.exists(fz):
        sys.exit("run `freeze` first")
    with open(fz) as f:
        rec = json.load(f)
    if rec["matrix_sha256"] != C.sha(CTX["MATRIX"]) or any(C.sha(S.var_path(v)) != h for v, h in rec["variants"].items()) \
            or any(C.sha(S.proto_path(p)) != h for p, h in rec["protocols"].items()):
        sys.exit("matrix, variants or protocols changed since freeze.json")
    if rec["code_sha256"] != _code_hashes():
        if not analysis:
            sys.exit("the Stage B / CL code changed since freeze.json")
        CTX["code_changed_since_freeze"] = True
    return mx


def cmd_run(a):
    mx = _check_frozen()
    js = [j + (CTX["tag"],) for j in C.jobs(mx, a.block)]
    print(f"{len(js)} runs", flush=True)
    bad = C._pool(_exec, js, a.jobs)
    print("done; problems:", len(bad))


# ------------------------------------------------------------------------------------------- analysis --

def read_log(d):
    p = os.path.join(d, "stageCL_log.jsonl")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            out[(r["g"], r["i"])] = r              # last line of a key wins (resume)
    return out


def contextual_metrics(mx):
    """Per seed: share of (generation, individual) fits with >= 1 active edge, mean active edges, observations per
    nominal parameter, effective size of the model (informative and neutral, generation <= neutral_generation)."""
    rows = []
    lb = mx["lineB"]
    for arm, spec in lb["arms"].items():
        for inst, ispec in list(mx["instances"].items()) + [("neutral", None)]:
            if inst == "neutral" and arm not in lb["neutral_arms"]:
                continue
            for s in C.seeds(lb["seeds"]):
                d = run_dir(mx, spec, mx["neutral_protocol"] if inst == "neutral" else ispec["protocol"], s,
                            inst == "neutral")
                log = read_log(d)
                if inst == "neutral":
                    log = {k: v for k, v in log.items() if k[0] <= int(mx["neutral_generation"])}
                if not log:
                    if arm == "C5":                       # no CL glue: effective size from the logged S5 PMF
                        rows.append(_c5_neff(d, mx, inst, arm, s))
                    continue
                act = [len(r.get("active", [])) for r in log.values()]
                gN = int(mx["neutral_generation"]) if inst == "neutral" else max(g for g, _ in log)
                neff_at = [r["neff"] for (g, _), r in log.items() if "neff" in r and r["neff"] is not None
                           and g == (gN // 10) * 10]
                rows.append({"arm": arm, "instance": inst, "seed": s,
                             "share_fits_with_edge": float(np.mean([a > 0 for a in act])),
                             "mean_active_edges": float(np.mean(act)),
                             "obs_per_param": float(np.mean([r["n_obs"] / r["n_params"] for r in log.values()])),
                             "neff_last": float(np.median(neff_at)) if neff_at else None})
    return rows


def _c5_neff(d, mx, inst, arm, s):
    import pickle
    with open(os.path.join(d, "data_QNAS.pkl"), "rb") as f:
        data = pickle.load(f)
    gens = sorted(data)
    g = min(int(mx["neutral_generation"]), gens[-1]) if inst == "neutral" else gens[-1]
    g = max(x for x in gens if x <= (g // 10) * 10)
    P = np.asarray(data[g]["net_probs"], float)
    neff = float(np.median([np.prod(1.0 / np.sum(P[i] ** 2, axis=1)) for i in range(P.shape[0])]))
    return {"arm": arm, "instance": inst, "seed": s, "share_fits_with_edge": 0.0, "mean_active_edges": 0.0,
            "obs_per_param": None, "neff_last": neff}


def _med(rows, arm, inst, key):
    v = [r[key] for r in rows if r["arm"] == arm and r["instance"] == inst and r[key] is not None]
    return float(np.median(v)) if v else None


def evaluate(mx, rowsB, con, cm):
    bs = mx["bootstrap"]
    fam = mx["families"]
    res = {"contrasts": {}, "candidates": {}, "learning": {}}
    for f in [k for k in fam if k != "CTX"]:
        for a_, b_ in fam[f]:
            res["contrasts"][f"{f}|{a_}/{b_}"] = {"Q_U1000": K.rule_Q(con, f, a_, b_, 1000),
                                                  "Q_R1000": K.rule_Q(con, f, a_, b_, "R1000"),
                                                  "NW": K.rule_NW(con, f, a_, b_, rowsB, bs)}
    same = mx.get("candidate_same", {"F20": "P20", "CL20": "P20", "CH20": "P20", "MIX20": "P20", "CL50": "P50"})
    perm = mx.get("candidate_perm", {"CL20": "CL20P", "CL50": "CL50P"})
    for x, base in same.items():
        q = res["contrasts"][f"REPR|{x}/{base}"]
        c1 = any(q[k]["class"].startswith("apoyado") for k in ("Q_U1000", "Q_R1000"))
        c2 = res["contrasts"][f"REF|{x}/C5"]["NW"]["class"] == "no peor"
        if x in perm:
            cut = 1000 if q["Q_U1000"]["class"].startswith("apoyado") else "R1000"
            r = K._get(con, "ATTR", "P-EF200", x, perm[x], cut)
            c3 = float(r["ratio_medians"]) <= 0.97 and float(r["p_holm"]) < 0.05
        else:
            c3 = c1
        nx, nb = _med(cm, x, "neutral", "neff_last"), _med(cm, base, "neutral", "neff_last")
        c4 = nx is not None and nb is not None and nx >= mx["criteria"]["stability_neff_ratio"] * nb
        res["candidates"][x] = {"c1_Q_vs_same_data_product": c1, "c2_NW_vs_C5": c2, "c3_attribution": c3,
                                "c4_stability": c4, "neff_neutral": [nx, nb], "candidate": bool(c1 and c2 and c3 and c4)}
    for x in mx.get("learning_arms", ["P20", "P50"]):
        q = res["contrasts"][f"DATA|{x}/M0"]
        c1 = any(q[k]["class"].startswith("apoyado") for k in ("Q_U1000", "Q_R1000"))
        c2 = res["contrasts"][f"REF|{x}/C5"]["NW"]["class"] == "no peor"
        res["candidates"][x] = {"c1_Q_vs_M0": c1, "c2_NW_vs_C5": c2, "learning_candidate": bool(c1 and c2)}
    for arm in mx["lineB"]["arms"]:
        res["learning"][arm] = {inst: {k: _med(cm, arm, inst, k) for k in
                                       ("share_fits_with_edge", "mean_active_edges", "obs_per_param", "neff_last")}
                                for inst in list(mx["instances"]) + ["neutral"]}
    return res


def cmd_analyze(a):
    mx = _check_frozen(analysis=True)
    out = CTX["OUT"]
    bs = mx["bootstrap"]
    lb, la = mx["lineB"], mx["lineA"]
    SB.run_dir = lambda spec, proto, seed, neutral=False: run_dir(mx, spec, proto, seed, neutral)
    rowsB, refs = C.quality(mx, lb["arms"], lb["seeds"])
    rowsA, _ = C.quality(mx, la["arms"], la["seeds"])
    for r in rowsB + rowsA:
        for m in mx["contrast_metrics"]:
            r[f"{m}_UR1000"] = r[f"{m}_R1000"]
    C.write_csv(os.path.join(out, "lineB_per_seed.csv"), rowsB)
    C.write_csv(os.path.join(out, "lineA_per_seed.csv"), rowsA)
    allarms = dict(lb["arms"], **la["arms"])
    C.write_csv(os.path.join(out, "summary.csv"),
                S.summarize(rowsB + rowsA, {"instances": mx["instances"], "arms": allarms, "budget": mx["budget"]}))
    fam = {k: v for k, v in mx["families"].items() if k != "CTX"}
    con = SB.contrasts(rowsB, dict(C._fake(mx, lb["arms"], lb["seeds"]), contrast_families=fam))
    con = C.add_ratio_ci(con, rowsB, 0.95, bs["replicates"], bs["seed"])
    conX = SB.contrasts(rowsB + rowsA, dict(C._fake(mx, allarms, lb["seeds"]),
                                            contrast_families={"CTX": mx["families"]["CTX"]}))
    conX = C.add_ratio_ci(conX, rowsB + rowsA, 0.95, bs["replicates"], bs["seed"])
    C.write_csv(os.path.join(out, "contrasts.csv"), con)
    C.write_csv(os.path.join(out, "context_contrasts.csv"), conX)
    cm = contextual_metrics(mx)
    C.write_csv(os.path.join(out, "contextual_per_seed.csv"), cm)
    res = evaluate(mx, rowsB, con, cm)
    ctx = {}
    for a_, b_ in mx["families"]["CTX"]:
        p = K._get(conX, "CTX", "P-EF200", a_, b_, 1000)
        q = K._get(conX, "CTX", "P-EF12", a_, b_, 1000)
        x = [float(t["igd_plus_U1000"]) for t in rowsB + rowsA if t["instance"] == "P-EF200" and t["arm"] == a_]
        y = [float(t["igd_plus_U1000"]) for t in rowsB + rowsA if t["instance"] == "P-EF200" and t["arm"] == b_]
        _, lo99, hi99 = C.ratio_ci(x, y, 0.99, bs["replicates"], bs["seed"])
        ctx[f"{a_}/{b_}"] = {"P-EF200": [float(p["ratio_medians"]), float(p["ratio_ci95_lo"]),
                                         float(p["ratio_ci95_hi"]), float(p["p_holm"])], "P-EF200_ci99": [lo99, hi99],
                             "P-EF12": [float(q["ratio_medians"]), float(q["ratio_ci95_lo"]),
                                        float(q["ratio_ci95_hi"]), float(q["p_holm"])]}
    res["context"] = ctx
    res["code_changed_since_freeze"] = bool(CTX.get("code_changed_since_freeze"))
    with open(os.path.join(out, f"results_CL{CTX['tag']}.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({"candidates": res["candidates"]}, indent=1, default=float))
    for k, v in res["contrasts"].items():
        print(k, "| U1000", v["Q_U1000"]["class"], round(v["Q_U1000"]["P-EF200_r"], 3), [round(z, 3) for z in
              v["Q_U1000"]["P-EF200_ci95"]], round(v["Q_U1000"]["P-EF12_r"], 3), "| R1000", v["Q_R1000"]["class"],
              round(v["Q_R1000"]["P-EF200_r"], 3), "| NW", v["NW"]["class"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="T1", choices=sorted(MATRICES))
    ap.add_argument("cmd", choices=["plan", "freeze", "run", "analyze"])
    ap.add_argument("--block", default=None)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    _bind(a.matrix)
    {"plan": cmd_plan, "freeze": cmd_freeze, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
