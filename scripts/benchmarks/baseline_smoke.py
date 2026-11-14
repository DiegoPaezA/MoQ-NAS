"""Smoke verification of the base implementation on a real table (roadmap stage 0).

    python scripts/benchmarks/baseline_smoke.py --out <dir> [--protocols tss_c10_acc_edgegpu tss_c10_acc_params]

For every protocol and variant listed below, with one seed:
  1. runs the search with torch networks disabled (building one raises) and
     checks that no training module is imported;
  2. checks status, exact budget (trace and engine counter), recorded code
     state, effective parameters and the table hash;
  3. runs it again and requires an identical trace and final archive;
  4. for checkpointed engines, interrupts it at generation 6, resumes, and
     requires the same trace, archive and (MOQNAS) final PMF;
  5. for frozen-PMF variants, requires the PMF never to change.
It checks the infrastructure only: it does not compare variants.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


def _no_networks(*a, **k):
    raise RuntimeError("a network was built during a benchmark search")


torch.nn.Module.__init__ = _no_networks

from unittest import mock  # noqa: E402

from benchmarks.evaluator import BenchmarkEvaluator  # noqa: E402
from run_benchmark_search import resolve, run_one  # noqa: E402

VARIANTS = ["moqnas_topk_directed_xover", "moqnas_topk_orig_xover", "moqnas_frozen_xover",
            "moqnas_topk_directed_xover__archive_survivors_id", "nsga2", "nsga3", "random_search"]
TRAINING_MODULES = ("core.evaluation", "core.cnn.master", "core.cnn.model", "core.eval_cache")


def run_dir(out, protocol, variant, seed):
    return os.path.join(out, protocol, variant, f"seed_{seed:03d}")


def load_trace(d):
    with np.load(os.path.join(d, "eval_trace.npz")) as z:
        return {k: z[k] for k in ("row", "generation", "position", "objectives")}


def same_trace(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def pmf(d):
    p = os.path.join(d, "data_QNAS.pkl")
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        data = pickle.load(f)
    return {g: np.asarray(data[g]["net_probs"]) for g in sorted(data)}


def check(protocol, variant, out, seed=1):
    p, v = resolve("protocols", protocol), resolve("variants", variant)
    res = {"protocol": protocol, "variant": variant, "problems": []}
    bad = res["problems"].append

    a = run_one(p, v, seed, os.path.join(out, "a"))
    da = run_dir(os.path.join(out, "a"), protocol, variant, seed)
    budget = a["effective_parameters"]["evaluation_budget"]
    c = a["counters"]
    res.update(status=a["status"], budget=budget, requests=c["evaluation_requests"],
               engine_total_eval=c["engine_total_eval"], unique=c["unique_architectures"],
               table_sha256=a["table"]["sha256"], code=a["code"], wall_time_s=round(a["wall_time_s"], 2))
    if a["status"] != "ok" or c["evaluation_requests"] != budget or c["engine_total_eval"] != budget:
        bad("budget or status")
    if not a["code"].get("source_digest"):
        bad("code state not recorded")

    b = run_one(p, v, seed, os.path.join(out, "b"))
    db = run_dir(os.path.join(out, "b"), protocol, variant, seed)
    res["deterministic"] = same_trace(load_trace(da), load_trace(db)) and a["final_archive"] == b["final_archive"]
    if not res["deterministic"]:
        bad("two runs with the same seed differ")

    P = pmf(da)
    if variant.startswith("moqnas_frozen"):
        res["pmf_frozen"] = P is not None and all(np.array_equal(P[g], P[min(P)]) for g in P)
        if not res["pmf_frozen"]:
            bad("frozen variant changed its PMF")

    if a["variant"]["algorithm"] != "random_search":
        original = BenchmarkEvaluator.__call__
        state = {"crashed": False}

        def crash_at_6(self, params, nets, generation=None):
            if generation == 6 and not state["crashed"]:
                state["crashed"] = True
                raise KeyboardInterrupt("simulated interruption")
            return original(self, params, nets, generation=generation)

        rout = os.path.join(out, "resume")
        with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
            try:
                run_one(p, v, seed, rout)
                bad("simulated interruption did not happen")
            except KeyboardInterrupt:
                pass
        r = run_one(p, v, seed, rout, resume=True)
        dr = run_dir(rout, protocol, variant, seed)
        ok = same_trace(load_trace(da), load_trace(dr)) and a["final_archive"] == r["final_archive"]
        if P is not None:
            Pr = pmf(dr)
            ok = ok and np.array_equal(P[max(P)], Pr[max(Pr)])
        res["resume_identical"] = ok
        res["resumed_from_generation"] = r["resumed_from_generation"]
        if not ok:
            bad("resumed run differs from the uninterrupted run")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocols", nargs="+", default=["tss_c10_acc_edgegpu", "tss_c10_acc_params"])
    ap.add_argument("--report", default=None, help="JSON report path (default <out>/baseline_smoke.json)")
    args = ap.parse_args()
    if args.protocols == ["all"]:      # every real-table protocol
        import glob
        args.protocols = sorted(os.path.basename(p)[:-5] for p in glob.glob(
            os.path.join(PROJECT_ROOT, "benchmark_configs", "protocols", "*.yaml"))
            if not os.path.basename(p).startswith("synthetic"))
    results =[check(pr, v, args.out) for pr in args.protocols for v in VARIANTS]
    imported = [m for m in TRAINING_MODULES if m in sys.modules]
    report = {"results": results, "training_modules_imported": imported,
              "passed": not imported and all(not r["problems"] for r in results)}
    path = args.report or os.path.join(args.out, "baseline_smoke.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    for r in results:
        flags = " ".join(f"{k}={r[k]}" for k in ("deterministic", "resume_identical", "pmf_frozen") if k in r)
        print(f"{r['protocol']:22s} {r['variant']:50s} {r['status']} {r['requests']}/{r['budget']} "
              f"uniq={r['unique']} {flags} {'PROBLEMS: ' + '; '.join(r['problems']) if r['problems'] else ''}")
    print("training modules imported:", imported or "none")
    print("BASELINE SMOKE:", "PASSED" if report["passed"] else "FAILED", "->", path)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
