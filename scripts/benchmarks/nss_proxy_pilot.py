"""Proxy pilot on NSS-v1a (benchmark_configs/matrices/nss_proxy_pilot.yaml), search part. CPU only, no training of any
architecture, no spending.

    python scripts/benchmarks/nss_proxy_pilot.py prepare            # checks the predictor, fits the A9 predictors, HV reference
    python scripts/benchmarks/nss_proxy_pilot.py run [--jobs 10]    # arms x seeds under the three predictors
    python scripts/benchmarks/nss_proxy_pilot.py report             # integrity checks, predicted HV, A9, finalists

Every error here is a PREDICTION. ``report`` writes data/benchmarks/analysis/nss_proxy_pilot/{results,finalists}.json.
Nothing is overwritten: remove an output by hand to redo a step.
"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "scripts", "factory"), os.path.join(ROOT, "scripts", "benchmarks"), ROOT):
    sys.path.insert(0, _p)

import numpy as np
import yaml

MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "nss_proxy_pilot.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "nss_proxy_pilot")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "nss_proxy_pilot")
ANA = os.path.join(ROOT, "data", "factory", "analysis")


def mx():
    return yaml.safe_load(open(MATRIX))


def seeds(text):
    a, b = text.split("-")
    return list(range(int(a), int(b) + 1))


def ppath(name):
    return os.path.join(ROOT, "benchmark_configs", "protocols", name + ".yaml")


def vpath(name):
    return os.path.join(ROOT, "benchmark_configs", "variants", name + ".yaml")


def protocol():
    return yaml.safe_load(open(ppath(mx()["protocol"])))


def surrogates():
    """{name: (model path, declared sha256 or None)}: the main predictor and the two of A9."""
    ev = protocol()["evaluator"]
    out = {"main": (os.path.join(ROOT, ev["model"]), ev["sha256"])}
    out.update({f"boot{s}": (os.path.join(ANA, f"nss_proxy_boot{s}.pkl"), None) for s in mx()["a9"]["bootstrap_seeds"]})
    return out


def write_new(path, obj):
    if os.path.exists(path):
        raise SystemExit("output exists, not overwritten: " + path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)


# ------------------------------------------------------------------ prepare

def cmd_prepare(a):
    from _common import paths
    from benchmark_factory.catalog import store
    from benchmark_factory.surrogate.features import featurize
    from benchmarks.native_surrogate import ProxyModel
    from nss_n5_surrogate_f2 import load_data
    from nss_n5_surrogate_f2_round import candidates
    m = mx()
    main_path, sha = surrogates()["main"]
    cat = os.path.join(paths()["catalog"], "NSS-v1a")
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003", "C004") for r in store.read_batch(os.path.join(cat, f"{b}.jsonl"))}
    # 1. the adapter reproduces the predictions the exam stored (predictions only; the labels are not used)
    rows = json.load(open(os.path.join(ANA, "n5_surrogate_f2_exam_c10.json")))["rows"]["test"]
    X = np.stack([featurize(recs[r["arch_id"]]["spec"], recs[r["arch_id"]]["static"]["flops"], recs[r["arch_id"]]["static"]["params"])
                  for r in rows])
    gap = np.abs(ProxyModel(main_path, sha).accuracy(X)[0] - np.array([r["predicted"] for r in rows]))
    if gap.max() > 1e-4:
        raise SystemExit(f"the adapter differs from the exam predictions by up to {gap.max():.6f} points")
    print(f"adapter = exam predictions on {len(rows)} architectures (max difference {gap.max():.2e} points)", flush=True)
    # 2. the two A9 predictors: the selected family fitted on bootstrap resamples of train
    d = load_data(paths(), ANA, True)
    X, y, tr = d["X"]["v1+f1"], d["y"], np.flatnonzero(d["tr"])
    prior = json.load(open(os.path.join(ANA, "n5_surrogate_f2_s3_c10.json")))
    base = pickle.load(open(main_path, "rb"))
    for s in m["a9"]["bootstrap_seeds"]:
        dest = surrogates()[f"boot{s}"][0]
        if os.path.exists(dest):
            print("kept", dest)
            continue
        idx = tr[np.random.default_rng(s).integers(0, len(tr), len(tr))]
        model = candidates(prior["hgb_params"]["v1+f1"], d["ref"]["min_gap"])[base["selected"]["name"]]().fit(X[idx], y[idx])
        pickle.dump({**base, "model": model, "bootstrap_seed": s}, open(dest, "wb"))
        print("fitted", dest, flush=True)
    # 3. the hypervolume reference, before any search
    err = 1.0 - y[d["tr"] | d["va"]] / 100.0
    flops = [r["static"]["flops"] / 1e6 for b in ("C000", "C001", "C003") for r in store.read_batch(os.path.join(cat, f"{b}.jsonl"))]
    ref = {"ideal": [float(err.min() - m["hv_reference"]["error_margin_below"]), float(min(flops))],
           "nadir": [float(err.max()), float(max(flops))], "ref_point": m["hv_reference"]["ref_point"],
           "objectives": ["error", "flops_m"]}
    path = os.path.join(OUT, "hv_reference.json")
    if os.path.exists(path) and json.load(open(path)) != ref:
        raise SystemExit("the stored hypervolume reference differs")
    if not os.path.exists(path):
        write_new(path, ref)
    print("hv reference", ref)


# ------------------------------------------------------------------ run

def _init():
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


def _job(surrogate, arm, variant, seed, root):
    from benchmarks.native_surrogate import backend
    from benchmarks.nss import NSSSpace
    from benchmarks.nss_run import run_nss
    path, sha = surrogates()[surrogate]
    t0 = time.time()
    meta = run_nss(ppath(mx()["protocol"]), vpath(variant), seed, root, backend=backend(path, NSSSpace(), sha))
    return {"surrogate": surrogate, "arm": arm, "seed": seed, "status": meta["status"], "wall_s": time.time() - t0,
            "distinct": meta["counters"]["unique_architectures"]}


def cmd_run(a):
    m = mx()
    log_path = os.path.join(OUT, "run_log.json")
    if os.path.exists(log_path):
        raise SystemExit("output exists, not overwritten: " + log_path)
    for name, (path, _) in surrogates().items():
        if not os.path.exists(path):
            raise SystemExit(f"{name}: run prepare first ({path})")
    jobs = [(s, arm, spec["variant"], seed, os.path.join(RUNS, s))
            for s in surrogates() for arm, spec in m["arms"].items() for seed in seeds(m["seeds"])]
    r = m["repeat_check"]
    jobs.append(("main", r["arm"], m["arms"][r["arm"]]["variant"], r["seed"], os.path.join(RUNS, "_repeat")))
    os.environ["OMP_NUM_THREADS"] = "1"                 # inherited by the workers before they import the libraries
    log, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init) as pool:
        for i, res in enumerate(pool.map(_job, *zip(*jobs)), 1):
            log.append(res)
            print(f"{i}/{len(jobs)} {res['surrogate']} {res['arm']} {res['seed']} {res['status']} {res['wall_s']:.0f}s", flush=True)
    write_new(log_path, {"runs": log, "wall_s": time.time() - t0, "jobs": a.jobs})


# ------------------------------------------------------------------ report

def run_dir(surrogate, variant, seed):
    return os.path.join(RUNS, surrogate, mx()["protocol"], variant, f"seed_{seed:04d}")


def points_of(directory):
    """{arch_id: (predicted error, MFLOPs)} of every architecture a run evaluated."""
    t = np.load(os.path.join(directory, "eval_trace.npz"))
    ids_, out = t["arch_ids"], {}
    for row, (acc, flops) in zip(t["row"], t["objectives"]):
        out[str(ids_[row])] = (1.0 - float(acc), float(flops))
    return out


def cmd_report(a):
    from benchmark_factory.surrogate.criteria import a9_ranking_robustness
    from benchmarks import native_surrogate as N
    from benchmarks.nss import NSSSpace
    from nss0_campaign import check_run
    m = mx()
    for name in ("results.json", "finalists.json"):
        if os.path.exists(os.path.join(OUT, name)):
            raise SystemExit("output exists, not overwritten: " + name)
    ref = json.load(open(os.path.join(OUT, "hv_reference.json")))
    space, S, arms = NSSSpace(), seeds(m["seeds"]), m["arms"]
    checks, hv, visited = {}, {}, {arm: {} for arm in arms}
    for s in surrogates():
        hv[s] = {arm: [] for arm in arms}
        for arm, spec in arms.items():
            for seed in S:
                d = run_dir(s, spec["variant"], seed)
                c = check_run(d, space, int(m["build_check"]["per_run"]), ["max", "min"])
                checks[f"{s}|{arm}|{seed}"] = c
                pts = points_of(d)
                F = np.array(list(pts.values()))
                hv[s][arm].append(N.hv(F[:, 0], F[:, 1], ref))
                if s == "main":
                    for k, v in pts.items():
                        if visited[arm].setdefault(k, v) != v:
                            raise SystemExit(f"two predictions for {k}")
    r = m["repeat_check"]
    v = arms[r["arm"]]["variant"]
    one = np.load(os.path.join(run_dir("main", v, r["seed"]), "eval_trace.npz"))
    two = np.load(os.path.join(RUNS, "_repeat", m["protocol"], v, f"seed_{r['seed']:04d}", "eval_trace.npz"))
    repeat = all(np.array_equal(one[k], two[k]) for k in one.files)
    ok = all(c["status"] == "ok" and not c["problems"] and c["invalid_genotypes"] == 0 and c["rebuilt_bad"] == 0
             and c["identity_ok"] and c["cache_consistent"] and c["counters_rebuilt_ok"]
             and c["archive_rebuilt_ok"] in (True, None) for c in checks.values())
    boots = [f"boot{s}" for s in m["a9"]["bootstrap_seeds"]]
    a9 = a9_ranking_robustness(hv[boots[0]], hv[boots[1]], {"A9_tau": m["a9"]["tau"]})
    results = {"values_are": "surrogate_prediction", "runs": len(checks), "integrity_ok": bool(ok), "repeat_identical": bool(repeat),
               "hv_reference": ref, "hv": hv,
               "hv_summary": {s: {arm: {"median": float(np.median(x)), "min": float(min(x)), "max": float(max(x))}
                                  for arm, x in per.items()} for s, per in hv.items()},
               "A9": a9, "checks": checks}
    # finalists (rules fixed in the matrix)
    f = m["finalists"]
    allpts, chosen, block_a = {}, {}, []
    for arm in arms:
        allpts.update(visited[arm])
        pf = N.finalists(visited[arm], f["per_arm"])
        for aid, g in pf:
            chosen.setdefault(aid, []).append({"arm": arm, "group": g, "tranche": 1 if g in f["tranche1_groups"] else 2})
        block_a.append((arm, len(N.front(visited[arm])), len(pf)))
    dc = f["discarded"]
    block_b = N.discarded(allpts, list(chosen), dc["n"], dc["bins"], dc["epsilon"], dc["seed"])
    block_c = N.noise_subset(list(chosen), f["noise"]["n"], f["noise"]["seed"])
    from _common import paths
    from nss_n5_surrogate_f2 import load_data
    fitted = set(load_data(paths(), ANA, True)["ids"])
    recs = {r["arch_id"]: r for s in arms.values() for seed in S
            for r in json.load(open(os.path.join(run_dir("main", s["variant"], seed), "arch_registry.json")))["architectures"]}
    row = lambda aid: {"arch_id": aid, "predicted_error": allpts[aid][0], "flops_m": allpts[aid][1], "used_to_fit": aid in fitted,
                       "spec": recs[aid]["spec"], "genotype": recs[aid]["genotype"], "params": recs[aid]["params"], "flops": recs[aid]["flops"]}
    finals = {"values_are": "surrogate_prediction",
              "A": [{**row(k), "arms": v, "tranche": min(x["tranche"] for x in v)} for k, v in sorted(chosen.items())],
              "B": [{**row(k), "bin": b, "tranche": 1 if i < dc["tranche1_per_bin"] else 2} for k, b, i in block_b],
              "C": {"arch_ids": block_c, "training_seeds": f["noise"]["training_seeds"]},
              "per_arm": {arm: {"front_size": n, "finalists": k} for arm, n, k in block_a}, "visited_distinct": len(allpts)}
    write_new(os.path.join(OUT, "results.json"), results)
    write_new(os.path.join(OUT, "finalists.json"), finals)
    print(json.dumps({k: results[k] for k in ("runs", "integrity_ok", "repeat_identical", "hv_summary", "A9")}, indent=1))
    print("finalists", len(finals["A"]), "unique;", "discarded", len(finals["B"]), "| used to fit:",
          sum(r["used_to_fit"] for r in finals["A"]), "| per arm", finals["per_arm"], "| visited", len(allpts))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--jobs", type=int, default=10)
    sub.add_parser("report")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    {"prepare": cmd_prepare, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
