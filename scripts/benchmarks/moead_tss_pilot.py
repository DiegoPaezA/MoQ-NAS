"""Small TSS pilot of the corrected MOEA/D (audit, not a comparison campaign).

Protocol: tss_c10_err_flops__dist1000_cap2000 (Stage A draft, B_dist U = 1000,
request cap 2000), the same runner, evaluator, trace and indicators as every
other engine. Variants: moead_* (algorithms/ga/moead.py) and moead_zl2007_* (reference module); seeds 1-5.
Random search (seeds 1-5) is run only as a sanity floor, not as a contrast.

Checks per run: status ok, engine requests == trace requests <= cap, distinct
budget reached, forced duplicates; indicators at U = 100/250/500/1000 with
benchmarks.budget.first_distinct and benchmarks.indicators (the same functions
as x1_dual_budget.py).

    python scripts/benchmarks/moead_tss_pilot.py run
    python scripts/benchmarks/moead_tss_pilot.py summary
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

PROTOCOL = "tss_c10_err_flops__dist1000_cap2000"
REFERENCE = "tss_c10_err_flops"
VARIANTS = ("moead_n20_t4_norm_dedup", "moead_n20_t4_none_dedup", "moead_n100_t20_norm_dedup",
            "moead_zl2007_n20_t4_norm_dedup", "moead_zl2007_n20_t4_none_dedup",
            "moead_zl2007_n100_t20_norm_dedup", "random_search")
SEEDS = range(1, 6)
US = (100, 250, 500, 1000)
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "moead_pilot")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "moead_pilot")


def cmd_run(a):
    from run_benchmark_search import run_one
    for v in VARIANTS:
        for s in SEEDS:
            d = os.path.join(RUNS, PROTOCOL, v, f"seed_{s:03d}")
            if os.path.exists(os.path.join(d, "run_meta.json")):
                with open(os.path.join(d, "run_meta.json")) as f:
                    if json.load(f).get("status") == "ok":
                        continue
            meta = run_one(os.path.join(ROOT, "benchmark_configs", "protocols", PROTOCOL + ".yaml"),
                           os.path.join(ROOT, "benchmark_configs", "variants", v + ".yaml"), s, RUNS)
            print(v, s, meta["status"], meta["counters"]["evaluation_requests"],
                  meta["counters"]["unique_architectures"], flush=True)
    cmd_summary(a)


def cmd_summary(a):
    table = BenchmarkTable.load(os.path.join(ROOT, "data", "benchmarks", "tables", "nats_tss.npz"))
    ref = I.load_reference(os.path.join(ROOT, "data", "benchmarks", "references", REFERENCE + ".json"), table)
    rows = []
    for v in VARIANTS:
        for s in SEEDS:
            d = os.path.join(RUNS, PROTOCOL, v, f"seed_{s:03d}")
            with open(os.path.join(d, "run_meta.json")) as f:
                meta = json.load(f)
            with np.load(os.path.join(d, "eval_trace.npz")) as z:
                t = {k: z[k] for k in z.files}
            F = np.asarray(t["objectives"], float).copy()
            for j, sense in enumerate(t["objective_senses"]):
                if str(sense) == "max":
                    F[:, j] = -F[:, j]
            c = meta["counters"]
            rec = {"variant": v, "seed": s, "status": meta["status"],
                   "requests": c["evaluation_requests"], "engine_total_eval": c["engine_total_eval"],
                   "distinct": c["unique_architectures"], "stopped_by": c.get("stopped_by"),
                   "forced_duplicates": (meta.get("dedup_stats") or {}).get("forced_duplicates", ""),
                   "evaluator_fingerprint": meta["evaluator_fingerprint"],
                   "protocol_hash": meta["protocol_hash"]}
            for u in US:
                r, Fb, reached = first_distinct(t["row"], F, n_distinct=u)
                rec[f"igd_plus_{u}"] = I.igd_plus_to_front(Fb, ref) if reached else float("nan")
                rec[f"hv_ratio_{u}"] = I.hv_ratio(Fb, ref) if reached else float("nan")
                rec[f"front_found_{u}"] = I.exact_front_found(r, Fb, ref) if reached else -1
                rec[f"requests_to_{u}"] = requests_to_reach(t["row"], u) or -1
            rows.append(rec)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "runs.json"), "w") as f:
        json.dump(rows, f, indent=1)
    same_eval = len({r["evaluator_fingerprint"] for r in rows}) == 1
    same_proto = len({r["protocol_hash"] for r in rows}) == 1
    lines = ["# MOEA/D TSS pilot (audit; not a comparison)", "",
             f"Protocol {PROTOCOL}; reference {REFERENCE} (exact front {len(ref['rows'])} architectures); seeds 1-5.",
             f"Same evaluator fingerprint in every run: {same_eval}; same protocol hash: {same_proto}.", "",
             "| variant | status ok | requests (median) | distinct | forced dup. (sum) | "
             + " | ".join(f"IGD+ U{u}" for u in US) + " | " + " | ".join(f"HV U{u}" for u in US)
             + " | front found U1000 (median) |",
             "|---|---|---|---|---|" + "---|" * (2 * len(US)) + "---|"]
    summ = []
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v]
        m = {"variant": v, "ok": sum(r["status"] == "ok" for r in sel), "n": len(sel),
             "requests": float(np.median([r["requests"] for r in sel])),
             "distinct": float(np.median([r["distinct"] for r in sel])),
             "forced": sum(int(r["forced_duplicates"] or 0) for r in sel)}
        for u in US:
            m[f"igd_plus_{u}"] = float(np.nanmedian([r[f"igd_plus_{u}"] for r in sel]))
            m[f"hv_ratio_{u}"] = float(np.nanmedian([r[f"hv_ratio_{u}"] for r in sel]))
        m["front_found_1000"] = float(np.median([r["front_found_1000"] for r in sel]))
        summ.append(m)
        lines.append(f"| {v} | {m['ok']}/{m['n']} | {m['requests']:.0f} | {m['distinct']:.0f} | {m['forced']} | "
                     + " | ".join(f"{m[f'igd_plus_{u}']:.4f}" for u in US) + " | "
                     + " | ".join(f"{m[f'hv_ratio_{u}']:.4f}" for u in US) + f" | {m['front_found_1000']:.0f} |")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"medians": summ, "same_evaluator": same_eval, "same_protocol": same_proto}, f, indent=1)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
