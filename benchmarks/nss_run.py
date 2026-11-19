"""One search run on NSS-v1a (NSS-0): protocol + variant + seed -> trace, registry, archive, metadata.

Mirrors ``run_benchmark_search.run_one`` (same variants, same engine construction, same effective-parameter
checks) with the NSS evaluator and canonical identity. Differences, all specific to the native space:

- the budget is always B_dist in canonical architectures (``budget_currency: distinct``), ``budget`` is the
  request cap and the engine horizon;
- B_dist runs are resumable: the trace keeps the requested genotypes, so registry and cache are rebuilt from the
  prefix of the completed generations (tested: resumed == continuous);
- ``identity: canonical`` installs the arch_id keys in the archive and in the duplicate elimination;
- optional ``subspace`` (Gate NSS-0-OR) restricts the alphabet through the ``NSSSpace`` view; absent = full space.

The tabular runner is not modified and keeps its own contract.
"""
import json
import os
import platform
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROTOCOL_KEYS = ("name", "space", "input_shape", "num_classes", "evaluator", "objectives", "budget",
                 "budget_currency", "distinct_budget", "identity", "allow_test_in_search")


def validate_protocol(p: dict) -> None:
    missing = [k for k in PROTOCOL_KEYS if k not in p]
    if missing:
        raise ValueError(f"NSS protocol {p.get('name')!r}: missing keys {missing}")
    unknown = sorted(set(p) - set(PROTOCOL_KEYS) - {"description", "source", "note", "subspace"})
    if unknown:
        raise ValueError(f"NSS protocol {p.get('name')!r}: unknown keys {unknown}")
    if p["space"] != "nss_v1a":
        raise ValueError("NSS protocols are defined for space nss_v1a")
    if "subspace" in p:
        from benchmark_factory.search_space.nss_subspaces import SUBSPACES
        if p["subspace"] not in SUBSPACES:
            raise ValueError(f"unknown subspace {p['subspace']!r}; known: {sorted(SUBSPACES)}")
    if p["budget_currency"] != "distinct":
        raise ValueError("NSS runs count distinct canonical architectures (budget_currency: distinct)")
    if not 0 < int(p["distinct_budget"]) <= int(p["budget"]):
        raise ValueError("0 < distinct_budget <= budget (request cap) is required")
    if p["identity"] != "canonical":
        raise ValueError("identity must be 'canonical' on NSS-v1a (skip synonyms are one architecture)")
    if p["allow_test_in_search"]:
        raise ValueError("no NSS backend exposes test values; allow_test_in_search must be false")
    if p["evaluator"].get("kind") not in ("synthetic", "factory", "surrogate"):
        raise ValueError("evaluator.kind must be synthetic, factory or surrogate")
    for o in p["objectives"]:
        if set(o) != {"name", "column"}:
            raise ValueError(f"objective must have exactly name and column: {o}")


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


def final_archive(engine, space):
    pop = getattr(engine, "pareto_global_population", None)
    if pop is None:
        return None
    genos = np.asarray(pop).astype(int).tolist()
    return {"ids": list(engine.pareto_global_ids), "genotypes": genos,
            "arch_ids": [space.arch_id(g) for g in genos],
            "objectives": np.asarray(engine.pareto_global_fitnesses).tolist()}


def run_nss(protocol_path, variant_path, seed, out_root, resume=False, neutral=False, backend=None,
            log_level="NONE", tag_suffix=""):
    """Execute one (protocol, variant, seed) NSS run and return its metadata.

    ``backend`` overrides the protocol's evaluator (factory / surrogate backends are built by the caller from
    their data); ``neutral`` replaces it by the neutral control."""
    from algorithms.checkpoint import checkpoint_path, load_checkpoint
    from benchmarks import variants as V
    from benchmarks.evaluator import BudgetExhausted
    from benchmarks.nss import NSSEvaluator, NSSSpace, NeutralBackend, install_canonical_identity, make_backend
    from benchmarks.provenance import code_state, environment
    from utils.seeding import set_global_seeds

    protocol, variant = V.load_yaml(protocol_path), V.load_yaml(variant_path)
    validate_protocol(protocol)
    V.validate_variant(variant)
    budget, U = int(protocol["budget"]), int(protocol["distinct_budget"])
    space = NSSSpace(tuple(protocol["input_shape"]), int(protocol["num_classes"]), subspace=protocol.get("subspace"))
    if neutral:
        backend = NeutralBackend(10_000 + int(seed))
    elif backend is None:
        backend = make_backend(protocol["evaluator"], seed)

    tag = variant["name"] + ("__neutral" if neutral else "") + tag_suffix
    run_dir = os.path.join(out_root, protocol["name"], tag, f"seed_{int(seed):04d}")
    os.makedirs(run_dir, exist_ok=True)
    trace_path = os.path.join(run_dir, "eval_trace.npz")
    evaluator = NSSEvaluator(space, backend, protocol["objectives"], distinct_budget=U, request_cap=budget,
                             trace_path=trace_path)

    set_global_seeds(int(seed))
    engine = V.build_engine(variant, space, evaluator, run_dir, budget, log_level=log_level, seed=int(seed))
    identity = install_canonical_identity(engine, space)
    effective = V.effective_parameters(engine)
    mismatches = V.verify_effective(variant, effective, budget)
    if mismatches:
        raise RuntimeError("effective parameters differ from the configuration:\n  " + "\n  ".join(mismatches))

    meta = {"mode": "nss", "protocol": protocol, "protocol_hash": V.config_hash(protocol),
            "variant": variant, "variant_hash": V.config_hash(variant), "seed": int(seed), "neutral": bool(neutral),
            "space": space.describe(), "backend": backend.describe(), "identity": identity,
            "effective_parameters": effective,
            "inert_parameters": V.inert_parameters(variant, num_objectives=len(evaluator.objective_names)),
            "objectives": [{"name": n, "column": c, "sense": s} for n, c, s in
                           zip(evaluator.objective_names, evaluator.objective_columns, evaluator.objective_senses)],
            "evaluator_fingerprint": evaluator.fingerprint,
            "budget_policy": (f"B_dist in canonical architectures (arch_id): stop at {U} distinct architectures or "
                              f"{budget} requests; repeated and synonymous requests are served by the cache"),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "code": code_state(), "environment": environment(), "status": "running"}
    if backend.kind != "measured":
        meta["values_are"] = {"synthetic": "synthetic_not_a_label", "neutral": "neutral_control",
                              "predicted": "surrogate_prediction"}[backend.kind]

    resumed_from = None
    if variant["algorithm"] not in ("random_search", "moead_zl2007"):
        engine.checkpoint_extra = {"fingerprint": evaluator.fingerprint, "seed": int(seed),
                                   "variant_hash": meta["variant_hash"], "protocol_hash": meta["protocol_hash"]}
        if resume:
            resumed_from = load_checkpoint(engine)
            evaluator.restore_trace(trace_path, resumed_from)
        elif os.path.exists(checkpoint_path(engine)):
            os.remove(checkpoint_path(engine))
    elif resume:
        raise ValueError(f"{variant['algorithm']} runs are not checkpointed; run them again instead of resuming")
    meta["resumed_from_generation"] = resumed_from
    meta_path = os.path.join(run_dir, "run_meta.json")
    with open(meta_path, "w") as f:
        json.dump(_jsonable(meta), f, indent=2)

    t0 = time.time()
    try:
        engine.evolve()
    except BudgetExhausted:
        pass
    wall = time.time() - t0
    evaluator.save_trace(trace_path)
    evaluator.registry.save(os.path.join(run_dir, "arch_registry.json"))
    qn = getattr(engine, "qpop_net", None)
    if qn is not None:
        np.save(os.path.join(run_dir, "final_pmf.npy"), np.asarray(qn.probabilities, dtype=float))

    counters = evaluator.counters()
    counters["engine_total_eval"] = int(engine.total_eval)
    problems = []
    if counters["evaluation_requests"] > budget:
        problems.append(f"trace has {counters['evaluation_requests']} requests, cap is {budget}")
    if counters["engine_total_eval"] != counters["evaluation_requests"]:
        problems.append(f"engine counted {counters['engine_total_eval']} evaluations, "
                        f"trace has {counters['evaluation_requests']}")
    if counters["unique_architectures"] != len(evaluator.registry):
        problems.append("registry and trace disagree on the number of distinct architectures")
    if getattr(engine, "dedup_stats", None) is not None:
        meta["dedup_stats"] = dict(engine.dedup_stats)
    status = "inconsistent" if problems else ("ok" if counters["distinct_budget_reached"]
                                              else "distinct_budget_not_reached")
    meta.update(counters=counters, wall_time_s=wall, final_archive=final_archive(engine, space), status=status,
                problems=problems)
    with open(meta_path, "w") as f:
        json.dump(_jsonable(meta), f, indent=2)
    if problems:
        raise RuntimeError("; ".join(problems))
    return meta
