"""Native-mode regression harness (no training).

Runs MOQNAS and NSGA-II with a native-style configuration (sequential space
with NoOp and pooling, NoOp rules active, continuous ``backbone_percentage``
gene, reducing-layer penalty) and a deterministic synthetic evaluator, then
summarises everything the engines persist: archive per generation, PMF and
continuous intervals per generation, evaluation counters.

It only uses engine APIs that already existed before the benchmark
integration, so the same file runs on the original code (to produce the
fixture) and on the current code (to compare against it):

    python tests/benchmarks/native_harness.py <out.json>     # from a repo root
"""
import hashlib
import json
import os
import pickle
import random
import sys
import tempfile
from collections import OrderedDict

import numpy as np

FN_LIST = ["avg_pool_2_2", "conv_1_1_32", "conv_3_1_32", "conv_3_1_64", "conv_5_1_32",
           "max_pool_2_2", "no_op"]
OP_ACC = {"conv_1_1_32": 1.0, "conv_3_1_32": 2.0, "conv_3_1_64": 3.0, "conv_5_1_32": 2.5,
          "avg_pool_2_2": 0.5, "max_pool_2_2": 0.7, "no_op": 0.0}
OP_FLOPS = {"conv_1_1_32": 1.0, "conv_3_1_32": 4.0, "conv_3_1_64": 8.0, "conv_5_1_32": 9.0,
            "avg_pool_2_2": 0.2, "max_pool_2_2": 0.2, "no_op": 0.0}

CASES = {
    "moqnas_globalk_native": dict(algo="moqnas", elite_mode="global_k", en_pop_crossover=False),
    "moqnas_topk_xover_native": dict(algo="moqnas", elite_mode="moead_topk", en_pop_crossover=True),
    "nsga2_native": dict(algo="nsga2"),
}


def synthetic_eval(decoded_params, decoded_nets, generation=None):
    """Deterministic, training-free stand-in for the native evaluator."""
    out = {}
    for i, (p, net) in enumerate(zip(decoded_params, decoded_nets)):
        active = [op for op in net if op != "no_op"]
        bb = float(p.get("backbone_percentage", 0.5))
        acc = 50.0 + sum(OP_ACC[o] for o in active) * (0.6 + 0.4 * bb) - 0.3 * len(active)
        flops = 1.0 + sum(OP_FLOPS[o] for o in active) + 5.0 * bb
        out[p.get("candidate_id", i)] = {"accuracy": acc, "flops": flops}
    return out


def _canon(x):
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, np.ndarray):
        return _canon(x.tolist())
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    if isinstance(x, np.integer):
        return int(x)
    return x


def digest(x) -> str:
    return hashlib.sha256(json.dumps(_canon(x), sort_keys=True).encode()).hexdigest()


def run_case(name: str, seed: int = 7, generations: int = 6) -> dict:
    case = CASES[name]
    random.seed(seed)
    np.random.seed(seed)
    tmp = tempfile.mkdtemp(prefix=f"native_{name}_")
    common = dict(eval_func=synthetic_eval, experiment_path=tmp, objectives=["accuracy", "flops"],
                  log_file=os.path.join(tmp, "log.txt"), log_level="NONE",
                  data_file=os.path.join(tmp, "data_QNAS.pkl"))
    params_ranges = OrderedDict([("backbone_percentage", [0.1, 0.999])])
    if case["algo"] == "moqnas":
        from algorithms.qnas.moqnas import MOQNAS
        eng = MOQNAS(**common)
        eng.initialize_moqnas(
            num_quantum_ind=5, repetition=4, max_generations=generations, update_quantum_gen=1,
            quantum_update_config={
                "quantum_rate_schedule": "cosine", "max_update_schedule": "cosine",
                "static_quantum_rate": 0.1, "static_max_update": 0.05,
                "quantum_rate_schedule_params": {"start": 0.25, "end": 0.1},
                "max_update_schedule_params": {"start": 1.0, "end": 0.8}},
            params_ranges=params_ranges, fn_list=FN_LIST,
            initial_probs=[1 / 3 / 6] * 6 + [1 / 3], max_num_nodes=8,
            reducing_fns_list=["avg_pool_2_2", "max_pool_2_2"], crossover_rate=0.5,
            en_pop_crossover=case["en_pop_crossover"], pop_crossover_method=["hux", "one_point", "two_point"],
            mo_crossover_strategy="directional", pop_crossover_rate=0.4, crossover_frequency=1,
            elite_mode=case["elite_mode"], k_elites=5, pool_factor=3, ema_beta=0.7, rank_weighting=True,
            ref_dir_method="das-dennis", terminal_op_name="no_op", pool_op_name="pool", min_active_len=3,
            truncate_after_noop=True, avoid_consecutive_pool=True, enforce_noop_in_update=True,
            noop_max_prob=0.9, noop_ramp_cap=True, early_stopping=False, patience=60,
            penalize_number=1, save_data_freq=1)
    else:
        from algorithms.ga.nsga2 import NSGA2
        eng = NSGA2(**common)
        eng.initialize_ga(population_size=20, num_generations=generations, max_num_nodes=8,
                          fn_list=FN_LIST, params_ranges=params_ranges, crossover_rate=0.9,
                          mutation_rate=0.05, early_stopping=False, elitism=False, patience=60,
                          mutation_strategy="random")
    eng.evolve()

    with open(os.path.join(tmp, "pareto_history.pkl"), "rb") as f:
        history = pickle.load(f)
    summary = {
        "total_eval": int(eng.total_eval),
        "final_archive_ids": list(eng.pareto_global_ids),
        "pareto_history": digest(history),
        "final_archive": digest([eng.pareto_global_ids, eng.pareto_global_population,
                                 eng.pareto_global_fitnesses]),
        "unique_networks": digest(sorted((list(k), v["visits"]) for k, v in eng.unique_networks_db.items())),
        "archive_dirs": sorted(os.listdir(os.path.join(tmp, "archive"))),
    }
    if case["algo"] == "moqnas":
        with open(os.path.join(tmp, "data_QNAS.pkl"), "rb") as f:
            data = pickle.load(f)
        summary["pmf_per_generation"] = digest({g: d["net_probs"] for g, d in data.items()})
        summary["intervals_per_generation"] = digest({g: [d["lower"], d["upper"]] for g, d in data.items()})
    return summary


def run_all() -> dict:
    return {name: run_case(name) for name in CASES}


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    result = run_all()
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps({k: v["final_archive_ids"] for k, v in result.items()}))
