"""Search on a tabular benchmark (no training) with the existing engines.

    python run_benchmark_search.py --protocol tss_c10_acc_params \
        --variant moqnas_topk_directed_xover --seeds 1-3 [--resume]

``--protocol`` / ``--variant`` take a file path or a name under
``benchmark_configs/protocols`` / ``benchmark_configs/variants``.
Each (protocol, variant, seed) run writes into
``<out>/<protocol>/<variant>/seed_<seed>/``:

- ``eval_trace.npz``  one row per evaluation request (repetitions included)
- ``run_meta.json``   configured and effective parameters, inert-parameter
                      warnings, counters, hashes, timings, final archive
- the engine's own artefacts (``pareto_history.pkl``, ``data_QNAS.pkl``,
  ``qpop_update/metrics_output.csv``, ``checkpoint.pkl``, ...)

Nothing is trained: the evaluator only reads the exported table.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_ROOT = os.path.join(PROJECT_ROOT, "benchmark_configs")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "benchmarks", "runs")


def resolve(kind: str, ref: str) -> str:
    if os.path.isfile(ref):
        return ref
    path = os.path.join(CONFIG_ROOT, kind, ref if ref.endswith(".yaml") else ref + ".yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{kind[:-1]} {ref!r} not found ({path})")
    return path


def parse_seeds(text: str) -> list:
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def final_archive(engine):
    pop = getattr(engine, "pareto_global_population", None)
    if pop is None:
        return None
    return {
        "ids": list(engine.pareto_global_ids),
        "genotypes": np.asarray(pop).astype(int).tolist(),
        "objectives": np.asarray(engine.pareto_global_fitnesses).tolist(),
    }


def run_one(protocol_path: str, variant_path: str, seed: int, out_root: str,
            resume: bool = False, log_level: str = "NONE", allow_partial_table: bool = False,
            neutral_objectives: bool = False, direction_log: bool = False) -> dict:
    """Execute one (protocol, variant, seed) run and return its metadata."""
    from algorithms.checkpoint import checkpoint_path, load_checkpoint
    from benchmarks.evaluator import BenchmarkEvaluator, BudgetExhausted
    from benchmarks.spaces import get_space
    from benchmarks.table import BenchmarkTable
    from benchmarks import variants as V
    from benchmarks.provenance import code_state, environment
    from utils.seeding import set_global_seeds

    protocol, variant = V.load_yaml(protocol_path), V.load_yaml(variant_path)
    V.validate_protocol(protocol)
    V.validate_variant(variant)
    budget = int(protocol["budget"])
    spec = V.budget_spec(protocol)
    distinct = spec["currency"] == "distinct"
    if distinct and resume:
        raise ValueError("B_dist runs (budget_currency: distinct) are not resumable; run them again")
    if distinct and neutral_objectives:
        raise ValueError("neutral objectives are not defined for B_dist runs")

    table_path = protocol["table"]
    if not os.path.isabs(table_path):
        table_path = os.path.join(PROJECT_ROOT, table_path)
    table = BenchmarkTable.load(table_path)
    space = get_space(protocol["space"])
    if table.metadata.get("space") != space.name:
        raise ValueError(f"table space {table.metadata.get('space')!r} != protocol space {space.name!r}")
    if not table.complete and not allow_partial_table:
        raise ValueError("the table does not cover the whole space (development table); "
                         "pass --allow_partial_table to use it anyway")

    tag = variant["name"] + ("__neutral" if neutral_objectives else "")
    run_dir = os.path.join(out_root, protocol["name"], tag, f"seed_{seed:03d}")
    os.makedirs(run_dir, exist_ok=True)
    trace_path = os.path.join(run_dir, "eval_trace.npz")
    evaluator = BenchmarkEvaluator(
        table, space, protocol["objectives"],
        allow_test_in_search=bool(protocol["allow_test_in_search"]),
        neutral_seed=(10_000 + seed) if neutral_objectives else None,
        trace_path=trace_path,
        distinct_budget=spec["distinct"], request_cap=budget if distinct else None)

    set_global_seeds(seed)
    engine = V.build_engine(variant, space, evaluator, run_dir, budget, log_level=log_level, seed=seed)
    effective = V.effective_parameters(engine)
    mismatches = V.verify_effective(variant, effective, budget)
    if mismatches:
        raise RuntimeError("effective parameters differ from the configuration:\n  " + "\n  ".join(mismatches))
    inert = V.inert_parameters(variant, num_objectives=len(evaluator.objective_names))

    meta = {
        "mode": "benchmark",
        "protocol": protocol, "protocol_hash": V.config_hash(protocol),
        "variant": variant, "variant_hash": V.config_hash(variant),
        "seed": seed, "neutral_objectives": neutral_objectives,
        "effective_parameters": effective, "inert_parameters": inert,
        "table": {"path": os.path.relpath(table_path, PROJECT_ROOT), "sha256": table.sha256,
                  "complete": table.complete, "rows": len(table),
                  "sources": table.metadata.get("sources")},
        "objectives": [{"name": n, "column": c, "sense": s, **table.column_info(c)}
                       for n, c, s in zip(evaluator.objective_names, evaluator.objective_columns,
                                          evaluator.objective_senses)],
        "evaluator_fingerprint": evaluator.fingerprint,
        "budget_policy": "every evaluation request counts, repeated architectures included",
        "python": sys.version.split()[0], "platform": platform.platform(),
        "code": code_state(), "environment": environment(),
        "status": "running",
    }
    if distinct:
        meta["budget_policy"] = ("B_dist: repeated architectures are served by the cache and free; "
                                 f"stop at {spec['distinct']} distinct architectures or "
                                 f"{budget} requests (engine horizon)")
        meta["budget_spec"] = spec

    resumed_from = None
    if variant["algorithm"] not in ("random_search", "moead_zl2007"):
        engine.checkpoint_extra = {
            "fingerprint": evaluator.fingerprint, "seed": seed,
            "variant_hash": meta["variant_hash"], "protocol_hash": meta["protocol_hash"],
        }
        if resume:
            resumed_from = load_checkpoint(engine)
            evaluator.restore_trace(trace_path, resumed_from)
        elif os.path.exists(checkpoint_path(engine)):
            os.remove(checkpoint_path(engine))
    elif resume:
        raise ValueError(f"{variant['algorithm']} runs are not checkpointed; run them again instead of resuming")
    meta["resumed_from_generation"] = resumed_from
    dlog = None
    if direction_log and variant["algorithm"] == "moqnas":
        from benchmarks.direction_log import DirectionLog
        dlog = DirectionLog(engine, partial=resumed_from is not None)

    meta_path = os.path.join(run_dir, "run_meta.json")
    with open(meta_path, "w") as f:
        json.dump(_jsonable(meta), f, indent=2)

    t0 = time.time()
    try:
        engine.evolve()
    except BudgetExhausted:
        if not distinct:
            raise
    wall = time.time() - t0
    evaluator.save_trace(trace_path)
    if dlog is not None:
        dlog.save(run_dir)
        meta["direction_log"] = dlog.summary()

    counters = evaluator.counters()
    counters["engine_total_eval"] = int(engine.total_eval)
    problems = []
    if not distinct:
        if counters["evaluation_requests"] != budget:
            problems.append(f"trace has {counters['evaluation_requests']} requests, budget is {budget}")
        if counters["engine_total_eval"] != budget:
            problems.append(f"engine counted {counters['engine_total_eval']} evaluations, budget is {budget}")
    else:
        if counters["evaluation_requests"] > budget:
            problems.append(f"trace has {counters['evaluation_requests']} requests, cap is {budget}")
        if counters["engine_total_eval"] != counters["evaluation_requests"]:
            problems.append(f"engine counted {counters['engine_total_eval']} evaluations, "
                            f"trace has {counters['evaluation_requests']}")
    if getattr(engine, "dedup_stats", None) is not None:
        meta["dedup_stats"] = dict(engine.dedup_stats)
    status = "ok"
    if problems:
        status = "inconsistent"
    elif distinct and not counters["distinct_budget_reached"]:
        status = "distinct_budget_not_reached"
    meta.update(counters=counters, wall_time_s=wall, final_archive=final_archive(engine),
                status=status, problems=problems)
    with open(meta_path, "w") as f:
        json.dump(_jsonable(meta), f, indent=2)
    if problems:
        raise RuntimeError("; ".join(problems))
    return meta


def main():
    ap = argparse.ArgumentParser(description="MoQ-NAS and baselines on a tabular benchmark (no training).")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seeds", default="1", help="e.g. 1-30 or 1,2,5")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log_level", choices=["NONE", "INFO", "DEBUG"], default="NONE")
    ap.add_argument("--allow_partial_table", action="store_true",
                    help="accept a development table that does not cover the whole space")
    ap.add_argument("--neutral_objectives", action="store_true",
                    help="replace objective values by i.i.d. U(0,1) (neutral control for diagnostics)")
    ap.add_argument("--direction_log", action="store_true",
                    help="MOQNAS: record per-direction elites and crossover donors (direction_log.json)")
    ap.add_argument("--jobs", type=int, default=1, help="independent seeds run in parallel processes")
    args = ap.parse_args()

    protocol_path = resolve("protocols", args.protocol)
    variant_path = resolve("variants", args.variant)
    seeds = parse_seeds(args.seeds)
    kwargs = dict(out_root=args.out, resume=args.resume, log_level=args.log_level,
                  allow_partial_table=args.allow_partial_table,
                  neutral_objectives=args.neutral_objectives, direction_log=args.direction_log)
    if args.jobs > 1 and len(seeds) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {s: pool.submit(run_one, protocol_path, variant_path, s, **kwargs) for s in seeds}
            for s, fut in futs.items():
                m = fut.result()
                print(f"seed {s}: {m['status']} ({m['wall_time_s']:.1f}s, "
                      f"{m['counters']['unique_architectures']} unique)")
    else:
        for s in seeds:
            m = run_one(protocol_path, variant_path, s, **kwargs)
            print(f"seed {s}: {m['status']} ({m['wall_time_s']:.1f}s, "
                  f"{m['counters']['unique_architectures']} unique)")


if __name__ == "__main__":
    main()
