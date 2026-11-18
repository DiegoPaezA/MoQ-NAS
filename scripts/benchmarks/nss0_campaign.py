"""NSS-0A campaign (benchmark_configs/matrices/nss0_A.yaml): integration runs on NSS-v1a and Gate NSS-0A.

    python scripts/benchmarks/nss0_campaign.py run   [--jobs 6]
    python scripts/benchmarks/nss0_campaign.py gate

``run`` executes the frozen matrix (arms x seeds, neutral control, identity stress, crash/resume pairs and the TSS
rerun). ``gate`` checks G1-G6 from the artefacts only and writes data/benchmarks/analysis/nss0/A/results.json.
Nothing here is a NAS result: the error is synthetic (benchmarks.nss.SyntheticBackend).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "nss0_A.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "nss0_A")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "nss0", "A")
PY = sys.executable


def mx():
    return yaml.safe_load(open(MATRIX))


def seeds(text):
    a, b = text.split("-")
    return list(range(int(a), int(b) + 1))


def ppath(name):
    return os.path.join(ROOT, "benchmark_configs", "protocols", name + ".yaml")


def vpath(name):
    return os.path.join(ROOT, "benchmark_configs", "variants", name + ".yaml")


def stress_variant(m):
    s = m["stress"]
    from benchmarks.nss import NSSSpace
    v = yaml.safe_load(open(vpath(s["base"])))
    p = float(s["initial_pmf_skip"])
    alpha = NSSSpace().alphabet
    v.update(name=s["arm"], initial_pmf={op: (p if op == "skip" else (1 - p) / (len(alpha) - 1)) for op in alpha})
    os.makedirs(os.path.join(RUNS, "_configs"), exist_ok=True)
    path = os.path.join(RUNS, "_configs", s["arm"] + ".yaml")
    yaml.safe_dump(v, open(path, "w"))
    return path


def _job(kind, pp, vp, seed, out, neutral=False):
    from benchmarks.nss_run import run_nss
    t0 = time.time()
    m = run_nss(pp, vp, seed, out, neutral=neutral)
    return {"kind": kind, "variant": m["variant"]["name"], "seed": seed, "neutral": neutral, "status": m["status"],
            "wall_s": time.time() - t0}


def _crash_resume(pp, vp, seed, out, crash_gen):
    from benchmarks.nss import NSSEvaluator as E
    from benchmarks.nss_run import run_nss
    orig, state = E.__call__, {"crashed": False}

    def crash(self_, params, nets, generation=None):
        if generation == crash_gen and not state["crashed"]:
            state["crashed"] = True
            raise KeyboardInterrupt("simulated crash")
        return orig(self_, params, nets, generation=generation)
    with mock.patch.object(E, "__call__", crash):
        try:
            run_nss(pp, vp, seed, out)
            raise RuntimeError("the simulated crash did not happen")
        except KeyboardInterrupt:
            pass
    m = run_nss(pp, vp, seed, out, resume=True)
    return {"kind": "resume", "variant": m["variant"]["name"], "seed": seed, "status": m["status"],
            "resumed_from": m["resumed_from_generation"]}


def cmd_run(a):
    m = mx()
    pp = ppath(m["protocol"])
    S = seeds(m["seeds"])
    jobs = []
    for arm, spec in m["arms"].items():
        for s in S:
            jobs.append(("main", pp, vpath(spec["variant"]), s, RUNS, False))
    for arm in m["neutral_arms"]:
        for s in S:
            jobs.append(("neutral", pp, vpath(m["arms"][arm]["variant"]), s, RUNS, True))
    sv = stress_variant(m)
    for s in S:
        jobs.append(("stress", pp, sv, s, RUNS, False))
    log = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futs = [pool.submit(_job, *j) for j in jobs]
        rc = m["resume_check"]
        futs += [pool.submit(_crash_resume, pp, vpath(m["arms"][arm]["variant"]), rc["seed"],
                             os.path.join(RUNS, "_resume"), rc["crash_generation"]) for arm in rc["arms"]]
        for f in futs:
            r = f.result()
            log.append(r)
            print(r)
    # TSS regression rerun (historical runner, untouched)
    t = m["tss_regression"]
    from run_benchmark_search import run_one
    tout = os.path.join(RUNS, "_tss_rerun")
    tm = run_one(os.path.join(ROOT, "benchmark_configs", "protocols", t["protocol"] + ".yaml"), vpath(t["variant"]),
                 int(t["seed"]), tout)
    log.append({"kind": "tss_rerun", "status": tm["status"]})
    os.makedirs(OUT, exist_ok=True)
    json.dump({"runs": log, "wall_s": time.time() - t0}, open(os.path.join(OUT, "run_log.json"), "w"), indent=1)


# ------------------------------------------------------------------ gate

def run_dir(proto, variant, seed, root=RUNS, neutral=False):
    return os.path.join(root, proto, variant + ("__neutral" if neutral else ""), f"seed_{seed:04d}")


def load(d):
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    t = dict(np.load(os.path.join(d, "eval_trace.npz")))
    reg = json.load(open(os.path.join(d, "arch_registry.json")))
    return meta, t, reg


def concentration(P):
    P = np.clip(np.asarray(P, dtype=float), 1e-12, 1.0)
    H = -(P * np.log(P)).sum(-1) / np.log(P.shape[-1])
    return float(1 - H.mean())


def null_concentration(K=5, F=13, genes=60, n=100000, seed=0, laplace=1.0):
    """Concentration of the S5 estimate (c + 1) / (K + F) with K i.i.d. uniform elites (stageB1b definition)."""
    rng = np.random.default_rng(seed)
    c = rng.multinomial(K, [1.0 / F] * F, size=(n, genes))
    q = (c + laplace) / (K + F * laplace)
    return float(np.median(1 - (-(q * np.log(q)).sum(-1) / np.log(F)).mean(-1)))


def check_run(d, space, n_build, senses):
    import torch
    from benchmarks.nss import canonical_archive_from_trace
    meta, t, reg = load(d)
    out = {"status": meta["status"], "problems": list(meta["problems"])}
    G = t["genotype"]
    # G2 validity: every requested genotype decodes and validates; a sample of distinct ones is rebuilt
    bad = sum(bool(space.validate(g)) for g in G)
    archs = reg["architectures"]
    pick = np.unique(np.linspace(0, len(archs) - 1, n_build).astype(int))
    built_bad = 0
    for i in pick:
        r = archs[int(i)]
        net = space.build(r["genotype"], seed=0)
        n_p = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            y = net(torch.zeros(2, 3, 32, 32))
        built_bad += int(n_p != r["params"] or not torch.isfinite(y).all() or tuple(y.shape) != (2, 10))
    out.update(invalid_genotypes=int(bad), rebuilt=len(pick), rebuilt_bad=built_bad)
    # G3 identity from the trace alone
    aids = [space.arch_id(g) for g in G]
    first, rows = {}, []
    for a_ in aids:
        rows.append(first.setdefault(a_, len(first)))
    c = meta["counters"]
    out["identity_ok"] = bool(
        np.array_equal(np.asarray(rows), t["row"]) and list(first) == list(t["arch_ids"])
        and [r["arch_id"] for r in archs] == list(first) and c["unique_architectures"] == len(first)
        and c["backend_calls"] == len(first) and all(r["canonical_genotype"] == list(space.canonical_genotype(r["genotype"]))
                                                     for r in archs)
        and c["unique_genotypes"] == len({tuple(g) for g in G}))
    # one value per architecture (cache consistency)
    vals = {}
    cons = True
    for r_, o in zip(t["row"], t["objectives"]):
        v = tuple(o)
        cons &= vals.setdefault(int(r_), v) == v
    out["cache_consistent"] = bool(cons)
    # G6 rebuild from the trace: counters and archive
    out["counters_rebuilt_ok"] = bool(c["evaluation_requests"] == len(G) and
                                      c["repeated_requests"] == len(G) - len(first) and
                                      c["synonym_requests"] == sum(1 for g, r_ in zip(G, rows)
                                                                   if tuple(g) != tuple(archs[r_]["genotype"])))
    fa = meta["final_archive"]
    if fa is not None:
        nd = canonical_archive_from_trace(t, senses)
        out["archive_rebuilt_ok"] = bool(set(fa["arch_ids"]) == {t["arch_ids"][r] for r in nd}
                                         and len(set(fa["arch_ids"])) == len(fa["arch_ids"]))
        out["archive_size"] = len(fa["arch_ids"])
    else:
        out["archive_rebuilt_ok"] = None
        out["archive_size"] = int(len(canonical_archive_from_trace(t, senses)))
    out.update(requests=int(c["evaluation_requests"]), distinct=int(c["unique_architectures"]),
               synonyms=int(c["synonym_requests"]), repeats=int(c["repeated_requests"]),
               requests_to_U=int(next(i + 1 for i, r_ in enumerate(rows) if r_ == meta["protocol"]["distinct_budget"] - 1)),
               wall_s=float(meta["wall_time_s"]),
               forced_duplicates=(meta.get("dedup_stats") or {}).get("forced_duplicates"))
    pmf = os.path.join(d, "final_pmf.npy")
    if os.path.exists(pmf):
        out["concentration"] = concentration(np.load(pmf))
    return out


def cmd_gate(a):
    from benchmarks.nss import NSSSpace
    m = mx()
    proto = m["protocol"]
    space = NSSSpace()
    S = seeds(m["seeds"])
    senses = ["max", "min"]
    res = {"matrix": m["name"], "runs": {}, "gate": {}}
    nb = int(m["build_check"]["per_run"])
    for arm, spec in m["arms"].items():
        for s in S:
            res["runs"][f"{arm}|{s}"] = check_run(run_dir(proto, spec["variant"], s), space, nb, senses)
    for arm in m["neutral_arms"]:
        for s in S:
            res["runs"][f"{arm}n|{s}"] = check_run(run_dir(proto, m["arms"][arm]["variant"], s, neutral=True), space,
                                                   nb, senses)
    for s in S:
        res["runs"][f"{m['stress']['arm']}|{s}"] = check_run(run_dir(proto, m["stress"]["arm"], s), space, nb, senses)
    R = res["runs"]
    # resume pairs
    rc = m["resume_check"]
    resume = {}
    for arm in rc["arms"]:
        v = m["arms"][arm]["variant"]
        ma, ta, _ = load(run_dir(proto, v, rc["seed"]))
        mb, tb, _ = load(run_dir(proto, v, rc["seed"], root=os.path.join(RUNS, "_resume")))
        same = all(np.array_equal(ta[k], tb[k]) for k in ("genotype", "row", "objectives", "generation", "eval_no"))
        resume[arm] = {"resumed_from": mb["resumed_from_generation"], "trace_equal": bool(same),
                       "archive_equal": ma["final_archive"] == mb["final_archive"],
                       "counters_equal": ma["counters"] == mb["counters"]}
    res["resume"] = resume
    # TSS regression
    t = m["tss_regression"]
    new = np.load(os.path.join(RUNS, "_tss_rerun", t["protocol"], t["variant"], f"seed_{int(t['seed']):03d}",
                               "eval_trace.npz"))
    old = np.load(os.path.join(ROOT, t["stored"], "eval_trace.npz"))
    tss_equal = all(np.array_equal(new[k], old[k]) for k in old.files)
    unit = subprocess.run([PY, "-W", "ignore", "-m", "unittest", "discover", "-s", "tests/benchmarks", "-t", "."],
                          cwd=ROOT, capture_output=True, text=True)
    unit_tail = (unit.stderr.strip().splitlines() or [""])[-1]
    ran = [l for l in unit.stderr.splitlines() if l.startswith("Ran ")]
    man = subprocess.run([PY, "scripts/benchmarks/baseline_manifest.py", "check"], cwd=ROOT, capture_output=True,
                         text=True)
    res["tss"] = {"rerun_bit_identical": bool(tss_equal), "unit": (ran[-1] if ran else "") + " " + unit_tail,
                  "unit_ok": unit.returncode == 0, "manifest_ok": man.returncode == 0,
                  "manifest_tail": (man.stdout.strip().splitlines() or [""])[-1]}
    # PMF behaviour with L = 12, F = 13
    conc = {k: [r["concentration"] for key, r in R.items() if key.split("|")[0] == k and "concentration" in r]
            for k in ("C5", "C5n", m["stress"]["arm"])}
    res["pmf"] = {"median_concentration": {k: float(np.median(v)) for k, v in conc.items() if v},
                  "per_seed": conc, "null_static_K5_F13": null_concentration(),
                  "tss_reference_E5_neutral": 0.089}
    by = {}
    for key, r in R.items():
        by.setdefault(key.split("|")[0], []).append(r)
    res["summary"] = {arm: {"n": len(rs), "ok": sum(r["status"] == "ok" for r in rs),
                            "requests_to_U_median": float(np.median([r["requests_to_U"] for r in rs])),
                            "synonyms_total": int(sum(r["synonyms"] for r in rs)),
                            "repeats_total": int(sum(r["repeats"] for r in rs)),
                            "archive_size_median": float(np.median([r["archive_size"] for r in rs])),
                            "wall_s_median": float(np.median([r["wall_s"] for r in rs]))}
                      for arm, rs in by.items()}
    g = res["gate"]
    g["G1"] = all(r["status"] == "ok" and not r["problems"] for r in R.values())
    g["G2"] = all(r["invalid_genotypes"] == 0 and r["rebuilt_bad"] == 0 for r in R.values())
    g["G3"] = all(r["identity_ok"] and r["cache_consistent"] for r in R.values()) and \
        res["summary"][m["stress"]["arm"]]["synonyms_total"] > 0
    g["G4"] = all(v["trace_equal"] and v["archive_equal"] and v["counters_equal"] and v["resumed_from"] is not None
                  for v in resume.values())
    g["G5"] = res["tss"]["rerun_bit_identical"] and res["tss"]["unit_ok"] and res["tss"]["manifest_ok"]
    g["G6"] = all(r["counters_rebuilt_ok"] and r["archive_rebuilt_ok"] in (True, None) for r in R.values())
    g["pass"] = all(g[k] for k in ("G1", "G2", "G3", "G4", "G5", "G6"))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps({"gate": g, "summary": res["summary"], "pmf": res["pmf"]["median_concentration"],
                      "null": res["pmf"]["null_static_K5_F13"], "resume": resume, "tss": res["tss"]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--jobs", type=int, default=6)
    sub.add_parser("gate")
    a = ap.parse_args()
    {"run": cmd_run, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
