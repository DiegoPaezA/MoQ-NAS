"""Explicit experiment configuration for benchmark searches.

A run is defined by a *protocol* (what is evaluated: table, space, objectives,
budget) and a *variant* (which algorithm and with which parameters). Both are
YAML files in which **every** parameter must be present: nothing is taken from
a CLI default or from a default buried in the engine code.

This module validates those files, builds the engine, reads back the
parameters the engine will really use and reports the configured parameters
that are inert in the requested configuration.
"""
import hashlib
import json
import os
from collections import OrderedDict

import numpy as np
import yaml

from algorithms.pareto.archive import validate_archive_options

ELITE_MODES = ("single", "global_k", "bootstrap_k", "moead_topk", "old")
CROSSOVER_STRATEGIES = ("directional", "random_elite")

QUANTUM_UPDATE_KEYS = (
    "quantum_rate_schedule", "max_update_schedule",
    "static_quantum_rate", "static_max_update",
    "quantum_rate_schedule_params", "max_update_schedule_params",
    "max_prob_cap", "min_prob_factor",
)

REQUIRED = {
    "moqnas": (
        "name", "algorithm", "num_quantum_ind", "repetition", "update_quantum_gen",
        "elite_mode", "k_elites", "pool_factor", "ema_beta", "rank_weighting",
        "ref_dir_method", "moead_q_low", "moead_q_high", "topP_mult",
        "en_pop_crossover", "mo_crossover_strategy", "pop_crossover_method",
        "pop_crossover_rate", "crossover_frequency",
        "initial_pmf", "freeze_pmf", "quantum_update",
        "archive_source", "archive_identity",
    ),
    "nsga2": (
        "name", "algorithm", "population_size", "crossover_rate", "mutation_rate",
        "mutation_strategy", "elitism", "archive_source", "archive_identity",
    ),
    "nsga3": (
        "name", "algorithm", "population_size", "crossover_rate", "mutation_rate",
        "mutation_strategy", "elitism", "ref_divisions", "archive_source", "archive_identity",
    ),
    "random_search": ("name", "algorithm", "population_size"),
    # MOEA/D of Zhang & Li (2007) in the engine family of MOQNAS/NSGA (algorithms/ga/moead.py).
    "moead": (
        "name", "algorithm", "population_size", "weight_divisions", "neighbourhood_size",
        "scalarization", "normalization", "replacement", "evaluation", "crossover_rate",
        "mutation_rate", "mutation_strategy", "archive_source", "archive_identity",
    ),
    # Stand-alone reference implementation of the same algorithm (algorithms/ga/moead_zl2007.py),
    # validated on ZDT/DTLZ; kept to cross-check "moead".
    "moead_zl2007": (
        "name", "algorithm", "population_size", "weight_divisions", "neighbourhood_size",
        "scalarization", "normalization", "replacement", "crossover_rate", "mutation_rate",
        "archive_source", "archive_identity",
    ),
}
# Optional keys and the value used when absent (the original behaviour), so
# configurations written before the option existed keep their meaning and hash.
# stage X1: duplicate elimination for the NSGA baselines (benchmarks/dedup.py); absent = original.
_DEDUP = {"eliminate_duplicates": False, "duplicate_retry_limit": None}
OPTIONAL = {"nsga2": dict(_DEDUP),
            "nsga3": {"intercept_fallback": "legacy", **_DEDUP},
            # stage 3A.2: "engine" = the directions the engine builds (G0); see benchmarks.geometry
            # symmetry test (after 4B): the same duplicate elimination for MOQNAS; absent = original.
            # stage 3A.4: ref_dir_count = Nd < Nq shared directions (map i % Nd); absent/null = Nq, original.
            "moqnas": {"ref_dir_geometry": "engine", "ref_dir_rotation": "none", **_DEDUP,
                       "ref_dir_count": None,
                       # Stage B: S1/S2 variation and S3/S5 update rules (benchmarks.stageB); absent = original.
                       "stageB": None,
                       # Stage CL: contextual sampling models of the quantum individuals (benchmarks.stageCL).
                       "stageCL": None,
                       # Stage PL: observation channel of the S5 re-estimation (benchmarks.stagePL); absent = C5 rule.
                       "stagePL": None},
            "moead": dict(_DEDUP),
            "moead_zl2007": dict(_DEDUP)}

REQUIRED_PROTOCOL = ("name", "space", "table", "objectives", "budget", "allow_test_in_search")
# stage X1: budget currency. Absent = "requests" (B_sol, historical): ``budget`` requests.
# "distinct" (B_dist): at most ``distinct_budget`` distinct architectures, repeats served by
# the cache and free; ``budget`` is then the request cap and the engine horizon.
BUDGET_CURRENCIES = ("requests", "distinct")
OPTIONAL_PROTOCOL = {"budget_currency": "requests", "distinct_budget": None}


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate_protocol(protocol: dict) -> None:
    missing = [k for k in REQUIRED_PROTOCOL if k not in protocol]
    if missing:
        raise ValueError(f"protocol {protocol.get('name')!r}: missing keys {missing}")
    for obj in protocol["objectives"]:
        if set(obj) != {"name", "column"}:
            raise ValueError(f"protocol objective must have exactly name and column: {obj}")
    if int(protocol["budget"]) <= 0:
        raise ValueError("protocol budget must be a positive number of evaluation requests")
    currency = protocol.get("budget_currency", "requests")
    if currency not in BUDGET_CURRENCIES:
        raise ValueError(f"budget_currency={currency!r}; expected one of {BUDGET_CURRENCIES}")
    u = protocol.get("distinct_budget")
    if currency == "requests" and u is not None:
        raise ValueError("distinct_budget only applies with budget_currency: distinct")
    if currency == "distinct" and (u is None or not 0 < int(u) <= int(protocol["budget"])):
        raise ValueError("budget_currency: distinct needs 0 < distinct_budget <= budget (request cap)")


def budget_spec(protocol: dict) -> dict:
    """Budget of a protocol: currency, request horizon/cap and distinct budget."""
    currency = protocol.get("budget_currency", "requests")
    return {"currency": currency, "requests": int(protocol["budget"]),
            "distinct": None if currency == "requests" else int(protocol["distinct_budget"])}


def validate_variant(variant: dict) -> None:
    algo = variant.get("algorithm")
    if algo not in REQUIRED:
        raise ValueError(f"variant {variant.get('name')!r}: unknown algorithm {algo!r}; "
                         f"expected one of {sorted(REQUIRED)}")
    missing = [k for k in REQUIRED[algo] if k not in variant]
    if missing:
        raise ValueError(f"variant {variant['name']!r}: missing keys {missing} "
                         f"(every parameter must be explicit)")
    unknown = sorted(set(variant) - set(REQUIRED[algo]) - set(OPTIONAL.get(algo, {})) - {"description"})
    if unknown:
        raise ValueError(f"variant {variant['name']!r}: unknown keys {unknown}")
    if algo == "random_search":
        return
    validate_archive_options(variant["archive_source"], variant["archive_identity"])
    if algo in ("nsga2", "nsga3", "moqnas", "moead", "moead_zl2007"):
        dedup, retry = option(variant, "eliminate_duplicates"), option(variant, "duplicate_retry_limit")
        if not isinstance(dedup, bool):
            raise ValueError("eliminate_duplicates must be true or false")
        if dedup and (not isinstance(retry, int) or retry < 1):
            raise ValueError("eliminate_duplicates: true needs an explicit duplicate_retry_limit >= 1")
        if not dedup and retry is not None:
            raise ValueError("duplicate_retry_limit only applies with eliminate_duplicates: true")
    if algo == "nsga3":
        from algorithms.ga.nsga3 import INTERCEPT_FALLBACKS
        if option(variant, "intercept_fallback") not in INTERCEPT_FALLBACKS:
            raise ValueError(f"intercept_fallback={variant['intercept_fallback']!r}; "
                             f"expected one of {INTERCEPT_FALLBACKS}")
    if algo == "moead":
        from algorithms.ga.moead import EVALUATIONS, NORMALIZATIONS, REPLACEMENTS, SCALAR_METHODS
        for key, allowed in (("scalarization", SCALAR_METHODS), ("normalization", NORMALIZATIONS),
                             ("replacement", REPLACEMENTS), ("evaluation", EVALUATIONS)):
            if variant[key] not in allowed:
                raise ValueError(f"{key} must be one of {allowed}")
        if not 2 <= int(variant["neighbourhood_size"]) <= int(variant["population_size"]):
            raise ValueError("neighbourhood_size must be in [2, population_size]")
        return
    if algo == "moead_zl2007":
        from algorithms.ga.moead_zl2007 import NORMALIZATIONS, REPLACEMENTS
        if variant["scalarization"] != "tchebycheff":
            raise ValueError("moead_zl2007: only scalarization: tchebycheff is implemented")
        if variant["normalization"] not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if variant["replacement"] not in REPLACEMENTS:
            raise ValueError(f"replacement must be one of {REPLACEMENTS}")
        if (variant["archive_source"], variant["archive_identity"]) != ("evaluated", "genotype"):
            raise ValueError("moead_zl2007 keeps every evaluated genotype: archive_source: evaluated, "
                             "archive_identity: genotype")
        if not 2 <= int(variant["neighbourhood_size"]) <= int(variant["population_size"]):
            raise ValueError("neighbourhood_size must be in [2, population_size]")
        return
    if algo != "moqnas":
        return
    if variant["elite_mode"] not in ELITE_MODES:
        raise ValueError(f"elite_mode={variant['elite_mode']!r}; expected one of {ELITE_MODES}")
    from benchmarks.geometry import GEOMETRIES, ROTATIONS
    if option(variant, "ref_dir_geometry") not in GEOMETRIES:
        raise ValueError(f"ref_dir_geometry={variant['ref_dir_geometry']!r}; expected one of {GEOMETRIES}")
    if option(variant, "ref_dir_rotation") not in ROTATIONS:
        raise ValueError(f"ref_dir_rotation={variant['ref_dir_rotation']!r}; expected one of {ROTATIONS}")
    if option(variant, "ref_dir_geometry") == "engine" and option(variant, "ref_dir_rotation") != "none":
        raise ValueError("ref_dir_rotation only applies to ref_dir_geometry other than 'engine'")
    from benchmarks.geometry import validate_ref_dir_count
    validate_ref_dir_count(option(variant, "ref_dir_count"), int(variant["num_quantum_ind"]))
    if variant["mo_crossover_strategy"] not in CROSSOVER_STRATEGIES:
        raise ValueError(f"mo_crossover_strategy={variant['mo_crossover_strategy']!r}; "
                         f"expected one of {CROSSOVER_STRATEGIES}")
    qu = variant["quantum_update"]
    missing = [k for k in QUANTUM_UPDATE_KEYS if k not in qu]
    if missing:
        raise ValueError(f"variant {variant['name']!r}: quantum_update is missing {missing}")
    for block in ("quantum_rate_schedule_params", "max_update_schedule_params"):
        if set(qu[block]) != {"start", "end"}:
            raise ValueError(f"quantum_update.{block} must define exactly start and end")
    if not isinstance(variant["pop_crossover_method"], list):
        raise ValueError("pop_crossover_method must be a list of operator names")
    from benchmarks.stageB import validate as validate_stageB
    validate_stageB(option(variant, "stageB"))
    from benchmarks.stageCL import validate as validate_stageCL
    validate_stageCL(option(variant, "stageCL"))
    from benchmarks.stagePL import validate as validate_stagePL
    validate_stagePL(option(variant, "stagePL"), (option(variant, "stageB") or {}) if option(variant, "stagePL") else None)


def option(variant: dict, key: str):
    """Value of an optional key, or its default."""
    return variant.get(key, OPTIONAL[variant["algorithm"]][key])


def population_size(variant: dict) -> int:
    if variant["algorithm"] == "moqnas":
        return int(variant["num_quantum_ind"]) * int(variant["repetition"])
    return int(variant["population_size"])


def generations_for_budget(algorithm: str, budget: int, pop_size: int) -> int:
    """Generation argument that makes an engine issue exactly ``budget`` requests.

    MOQNAS evaluates generation 0 plus ``max_generations`` generations
    ((G+1)*N requests), and so does MOEA/D (initial population plus one child per
    subproblem and generation); NSGA-II/III evaluate ``num_generations`` batches (G*N).
    """
    if budget % pop_size:
        raise ValueError(f"budget {budget} is not a multiple of the population size {pop_size}")
    batches = budget // pop_size
    if algorithm in ("moqnas", "moead_zl2007"):
        if batches < 2:
            raise ValueError(f"{algorithm} needs a budget of at least two batches")
        return batches - 1
    return batches


def inert_parameters(variant: dict, num_objectives: int = 2) -> list:
    """Configured parameters that cannot influence the search in this variant."""
    out = []
    if variant["algorithm"] != "moqnas":
        return out
    if not variant["en_pop_crossover"]:
        out.append("en_pop_crossover=false: mo_crossover_strategy, pop_crossover_method, "
                   "pop_crossover_rate and crossover_frequency are inert")
    elif int(len_pop(variant) * float(variant["pop_crossover_rate"])) <= 0:
        out.append("pop_crossover_rate too small for this population: no child is ever crossed")
    if variant["elite_mode"] != "moead_topk":
        out.append(f"elite_mode={variant['elite_mode']}: moead_q_low, moead_q_high and topP_mult "
                   "are inert (they only act in moead_topk)")
    out.append("moead_q_high is always inert: the upper quantile is computed but never "
               "applied by the constraint mask")
    if variant["elite_mode"] != "bootstrap_k":
        out.append(f"elite_mode={variant['elite_mode']}: pool_factor is inert (bootstrap_k only)")
    if variant["elite_mode"] != "global_k":
        out.append(f"elite_mode={variant['elite_mode']}: ema_beta is inert (global_k only)")
    if variant["elite_mode"] in ("moead_topk", "old"):
        out.append(f"elite_mode={variant['elite_mode']}: rank_weighting is inert")
    if variant["freeze_pmf"]:
        out.append("freeze_pmf=true: update_quantum_gen, elite_mode, k_elites and the whole "
                   "quantum_update block are inert (the PMF is never updated)")
    qu = variant["quantum_update"]
    if qu["quantum_rate_schedule"] == "static":
        out.append("quantum_rate_schedule=static: quantum_rate_schedule_params are inert")
    else:
        out.append("quantum_rate_schedule=cosine: static_quantum_rate is inert")
    if qu["max_update_schedule"] == "static":
        out.append("max_update_schedule=static: max_update_schedule_params are inert")
    else:
        out.append("max_update_schedule=cosine: static_max_update is inert")
    out.append("intensity_min/intensity_max do not control the update intensity: the engine "
               "always passes its own U(0,1) draw (QNAS.random); they are not configurable here")
    sb = option(variant, "stageB") or {}
    if sb.get("update") is not None:
        out.append(f"stageB.update.rule={sb['update']['rule']}: the engine PMF update is replaced; "
                   "quantum_rate_schedule, max_update_schedule (+params), max_prob_cap and the update intensity are inert"
                   + ("" if sb["update"]["rule"] == "reest" else "; k_elites does not enter the differential rule "
                      "(the attractor is the best own-lineage / direction archive member)"))
    if variant["ref_dir_method"] and variant["elite_mode"] != "moead_topk" and not (
            variant["en_pop_crossover"] and variant["mo_crossover_strategy"] == "directional"):
        out.append("ref_dir_method and ref_dir_geometry are inert: neither the update nor the "
                   "crossover uses directions")
        if option(variant, "ref_dir_count") is not None:
            out.append("ref_dir_count is inert: neither the update nor the crossover uses directions")
    return out


def len_pop(variant: dict) -> int:
    return population_size(variant)


# --------------------------------------------------------------------------
# Engine construction
# --------------------------------------------------------------------------

def _initial_probs(variant: dict, space) -> list:
    pmf = variant["initial_pmf"]
    if pmf == "uniform":
        return []
    if isinstance(pmf, dict):
        if set(pmf) != set(space.alphabet):
            raise ValueError(f"initial_pmf must give a probability for each of {space.alphabet}")
        probs = [float(pmf[name]) for name in space.alphabet]
    else:
        probs = [float(p) for p in pmf]
        if len(probs) != len(space.alphabet):
            raise ValueError(f"initial_pmf needs {len(space.alphabet)} probabilities")
    if abs(sum(probs) - 1.0) > 1e-9 or min(probs) <= 0:
        raise ValueError("initial_pmf must be strictly positive and sum to 1")
    return probs


def build_engine(variant: dict, space, evaluator, run_dir: str, budget: int, log_level: str = "NONE",
                 objective_names=None, seed=None):
    """Instantiate and initialise the engine of a variant for a given budget.

    ``evaluator`` is any ``eval_func``; ``objective_names`` defaults to its
    ``objective_names`` attribute. ``seed`` is only needed by
    ``ref_dir_rotation: seed``.
    """
    validate_variant(variant)
    algo = variant["algorithm"]
    pop = population_size(variant)
    gens = generations_for_budget(algo, budget, pop)
    os.makedirs(run_dir, exist_ok=True)
    common = dict(
        eval_func=evaluator, experiment_path=run_dir,
        objectives=list(objective_names or evaluator.objective_names),
        log_file=os.path.join(run_dir, "search.log"), log_level=log_level,
        data_file=os.path.join(run_dir, "data_QNAS.pkl"),
    )

    if algo == "random_search":
        from algorithms.ga.random_search import RandomSearch
        return RandomSearch(evaluator, num_genes=space.num_genes, alphabet=space.alphabet,
                            batch_size=pop, num_batches=gens)

    if algo == "moead_zl2007":
        from algorithms.ga.moead_zl2007 import MOEADZL2007, lattice_size
        M = len(common["objectives"])
        if lattice_size(M, variant["weight_divisions"]) != pop:
            raise ValueError(f"population_size {pop} != lattice size C(H+M-1, M-1) = "
                             f"{lattice_size(M, variant['weight_divisions'])} for H="
                             f"{variant['weight_divisions']}, M={M} (the whole lattice is used)")
        if seed is None:
            seed = int(np.random.randint(0, 2 ** 31 - 1))
        dedup = option(variant, "eliminate_duplicates")
        return MOEADZL2007(
            evaluator, num_genes=space.num_genes, alphabet=space.alphabet,
            objective_names=common["objectives"], objective_senses=list(evaluator.objective_senses),
            divisions=int(variant["weight_divisions"]),
            neighbourhood_size=int(variant["neighbourhood_size"]),
            crossover_rate=float(variant["crossover_rate"]), mutation_rate=float(variant["mutation_rate"]),
            num_generations=gens, seed=seed, normalization=variant["normalization"],
            replacement=variant["replacement"], eliminate_duplicates=dedup,
            duplicate_retry_limit=option(variant, "duplicate_retry_limit"))

    if algo == "moead":
        from algorithms.ga.moead import MOEAD
        dedup = option(variant, "eliminate_duplicates")
        engine = MOEAD(**common, divisions=int(variant["weight_divisions"]),
                       T=int(variant["neighbourhood_size"]), scalar_method=variant["scalarization"],
                       normalization=variant["normalization"], replacement=variant["replacement"],
                       evaluation=variant["evaluation"], eliminate_duplicates=dedup,
                       duplicate_retry_limit=option(variant, "duplicate_retry_limit"))
        engine.archive_source = variant["archive_source"]
        engine.archive_identity = variant["archive_identity"]
        engine.initialize_ga(
            population_size=pop, num_generations=gens, max_num_nodes=space.num_genes,
            fn_list=list(space.alphabet), params_ranges={},      # no continuous genes
            crossover_rate=float(variant["crossover_rate"]),
            mutation_rate=float(variant["mutation_rate"]),
            early_stopping=False, elitism=False, patience=10 ** 9,
            mutation_strategy=variant["mutation_strategy"],
        )
        return engine

    if algo in ("nsga2", "nsga3"):
        dedup = option(variant, "eliminate_duplicates")
        if algo == "nsga2":
            from algorithms.ga.nsga2 import NSGA2 as cls
            extra = {}
        else:
            from algorithms.ga.nsga3 import NSGA3 as cls
            extra = {"ref_divisions": variant["ref_divisions"]}
        if dedup:
            from benchmarks.dedup import dedup_class
            cls = dedup_class(cls)
        engine = cls(**extra, **common)
        engine.initialize_ga(
            population_size=pop, num_generations=gens, max_num_nodes=space.num_genes,
            fn_list=list(space.alphabet), params_ranges={},      # no continuous genes
            crossover_rate=float(variant["crossover_rate"]),
            mutation_rate=float(variant["mutation_rate"]),
            early_stopping=False, elitism=bool(variant["elitism"]), patience=10 ** 9,
            mutation_strategy=variant["mutation_strategy"],
        )
        engine.archive_source = variant["archive_source"]
        engine.archive_identity = variant["archive_identity"]
        if algo == "nsga3":
            engine.intercept_fallback = option(variant, "intercept_fallback")
        if dedup:
            engine.setup_duplicate_elimination(option(variant, "duplicate_retry_limit"))
        return engine

    # ---- MOQNAS ----
    from algorithms.qnas.moqnas import MOQNAS
    freeze = bool(variant["freeze_pmf"])
    dedup = option(variant, "eliminate_duplicates")
    if dedup:
        from benchmarks.dedup import dedup_class
        MOQNAS = dedup_class(MOQNAS)
    engine = MOQNAS(**common)
    engine.initialize_moqnas(
        num_quantum_ind=int(variant["num_quantum_ind"]), repetition=int(variant["repetition"]),
        max_generations=gens,
        # A frozen PMF is obtained by scheduling the update beyond the horizon:
        # the update code is never called, so no random draw is spent on it.
        update_quantum_gen=(gens + 1) if freeze else int(variant["update_quantum_gen"]),
        quantum_update_config=dict(variant["quantum_update"]),
        params_ranges=OrderedDict(),             # empty continuous chromosome
        fn_list=list(space.alphabet), initial_probs=_initial_probs(variant, space),
        max_num_nodes=space.num_genes, reducing_fns_list=[],
        crossover_rate=0.0,                      # continuous crossover: nothing to cross
        en_pop_crossover=bool(variant["en_pop_crossover"]),
        pop_crossover_method=list(variant["pop_crossover_method"]),
        mo_crossover_strategy=variant["mo_crossover_strategy"],
        pop_crossover_rate=float(variant["pop_crossover_rate"]),
        crossover_frequency=int(variant["crossover_frequency"]),
        elite_mode=variant["elite_mode"], k_elites=int(variant["k_elites"]),
        pool_factor=int(variant["pool_factor"]), ema_beta=float(variant["ema_beta"]),
        rank_weighting=bool(variant["rank_weighting"]),
        ref_dir_method=variant["ref_dir_method"],
        # Rules of the native sequential space: neutralised with sentinels so
        # that sampling is the plain PMF (the benchmark has no NoOp chain,
        # and 'pool' would match 'avg_pool_3x3' by substring).
        terminal_op_name="__none__", pool_op_name="__none__", min_active_len=0,
        truncate_after_noop=False, avoid_consecutive_pool=False,
        enforce_noop_in_update=False, noop_max_prob=1.0, noop_ramp_cap=False,
        early_stopping=False, patience=10 ** 9, penalize_number=0,
        save_data_freq=1, replace_method="best",
    )
    helper = engine.qpop_net.moea_helper
    for key in ("moead_q_low", "moead_q_high", "topP_mult"):
        cast = int if key == "topP_mult" else float
        setattr(helper, key, cast(variant[key]))
        setattr(helper.config, key, cast(variant[key]))
    engine.archive_source = variant["archive_source"]
    engine.archive_identity = variant["archive_identity"]
    from benchmarks.geometry import install
    install(engine, option(variant, "ref_dir_geometry"), option(variant, "ref_dir_rotation"), seed,
            ref_dir_count=option(variant, "ref_dir_count"))
    if dedup:
        engine.setup_duplicate_elimination(option(variant, "duplicate_retry_limit"))
    from benchmarks.stageCL import install as install_stageCL   # before stageB: U1-NR sees the CL draws
    install_stageCL(engine, option(variant, "stageCL"), option(variant, "stageB"))
    from benchmarks.stageB import install as install_stageB
    install_stageB(engine, option(variant, "stageB"))
    from benchmarks.stagePL import install as install_stagePL   # after stageB: replaces its S5 observation set
    install_stagePL(engine, option(variant, "stagePL"), option(variant, "stageB"))
    return engine


# --------------------------------------------------------------------------
# Effective parameters (read back from the engine)
# --------------------------------------------------------------------------

def effective_parameters(engine) -> dict:
    """Parameters the engine will really use, read from its own objects."""
    name = type(engine).__name__
    if name == "RandomSearch":
        return {"algorithm": "random_search", "population_size": engine.batch_size,
                "num_batches": engine.num_batches, "evaluation_budget": engine.batch_size * engine.num_batches}
    if name == "MOEAD":
        eff = {
            "algorithm": "moead", "population_size": int(engine.population_size),
            "num_generations": int(engine.num_generations),
            "evaluation_budget": int(engine.population_size) * int(engine.num_generations),
            "weight_divisions": int(engine.divisions),
            "weight_vectors": engine.weights.round(6).tolist(),
            "weights_sum_to_one": bool(np.allclose(engine.weights.sum(1), 1)),
            "neighbourhood_size": int(engine.T), "neighbourhoods": engine.neighbors.tolist(),
            "scalarization": engine.scalar_method, "normalization": engine.normalization,
            "replacement": engine.replacement, "evaluation": engine.evaluation,
            "crossover_rate": float(engine.crossover_rate), "mutation_rate": float(engine.mutation_rate),
            "mutation_strategy": engine.mutation_strategy,
            "continuous_genes": int(engine.pop_params.shape[1]),
            "archive_source": engine.archive_source, "archive_identity": engine.archive_identity,
        }
        if engine.eliminate_duplicates:
            eff["eliminate_duplicates"] = True
            eff["duplicate_retry_limit"] = int(engine.duplicate_retry_limit)
        return eff
    if name == "MOEADZL2007":
        core = engine.core
        eff = {
            "algorithm": "moead_zl2007", "population_size": int(core.N),
            "num_generations": int(engine.num_generations),
            "evaluation_budget": int(core.N) * (int(engine.num_generations) + 1),
            "weight_divisions": int(core.divisions),
            "weight_vectors": core.W.round(6).tolist(), "weights_sum_to_one": bool(np.allclose(core.W.sum(1), 1)),
            "neighbourhood_size": int(core.T), "neighbourhoods": core.B.tolist(),
            "scalarization": "tchebycheff", "normalization": core.normalization,
            "replacement": core.replacement,
            "crossover_rate": float(engine.ops.crossover_rate), "mutation_rate": float(engine.ops.mutation_rate),
            "seed": int(engine.seed), "continuous_genes": 0,
            "archive_source": "evaluated", "archive_identity": "genotype",
        }
        if core.eliminate_duplicates:
            eff["eliminate_duplicates"] = True
            eff["duplicate_retry_limit"] = int(core.duplicate_retry_limit)
        return eff
    if name in ("NSGA2", "NSGA3"):
        eff = {
            "algorithm": name.lower(), "population_size": int(engine.population_size),
            "num_generations": int(engine.num_generations),
            "evaluation_budget": int(engine.population_size) * int(engine.num_generations),
            "crossover_rate": float(engine.crossover_rate), "mutation_rate": float(engine.mutation_rate),
            "mutation_strategy": engine.mutation_strategy, "elitism": bool(engine.elitism),
            "early_stopping": bool(engine.early_stopping),
            "continuous_genes": int(engine.pop_params.shape[1]),
            "archive_source": engine.archive_source, "archive_identity": engine.archive_identity,
        }
        if name == "NSGA3":
            eff["ref_divisions"] = engine.ref_divisions
            eff["intercept_fallback"] = engine.intercept_fallback
        if getattr(engine, "eliminate_duplicates", False):   # only reported when active
            eff["eliminate_duplicates"] = True
            eff["duplicate_retry_limit"] = int(engine.duplicate_retry_limit)
        return eff

    qn, helper = engine.qpop_net, engine.qpop_net.moea_helper
    probs = qn.probabilities
    eff = {
        "algorithm": "moqnas",
        "num_quantum_ind": int(qn.num_ind), "repetition": int(qn.repetition),
        "population_size": int(engine.pop_size), "max_generations": int(engine.max_generations),
        "evaluation_budget": int(engine.pop_size) * (int(engine.max_generations) + 1),
        "update_quantum_gen": int(engine.update_quantum_gen),
        "pmf_updates_scheduled": int(engine.max_generations) // int(engine.update_quantum_gen),
        "elite_mode": qn.elite_mode,
        "update_strategy": type(qn.update_strategy).__name__ if qn.update_strategy else None,
        "k_elites": int(qn.k_elites), "pool_factor": int(qn.pool_factor),
        "ema_beta": float(qn.ema_beta), "rank_weighting": bool(qn.rank_weighting),
        "ref_dir_method": helper.config.ref_dir_method,
        "ref_dir_geometry": getattr(engine, "ref_dir_geometry", "engine"),
        "ref_dir_rotation": getattr(engine, "ref_dir_rotation", "none"),
        "ref_dir_rotation_shift": int(getattr(engine, "ref_dir_rotation_shift", 0)),
        "reference_directions": np.asarray(helper._ref_dirs).round(6).tolist(),
        "individual_to_direction": [int(i) for i in helper._ind_to_dir],
        "moead_q_low": float(helper.moead_q_low), "moead_q_high": float(helper.moead_q_high),
        "topP_mult": int(helper.topP_mult),
        "en_pop_crossover": bool(engine.en_pop_crossover),
        "mo_crossover_strategy": engine.mo_crossover_strategy,
        "pop_crossover_method": list(engine.crossover_methods),
        "pop_crossover_rate": float(engine.pop_crossover_rate),
        "crossover_frequency": int(engine.crossover_frequency),
        "children_crossed_per_event": int(int(engine.pop_size) * float(engine.pop_crossover_rate)),
        "initial_pmf": np.asarray(probs[0, 0]).round(12).tolist(),
        "initial_pmf_identical_for_all_genes": bool(np.all(probs == probs[0, 0])),
        "quantum_update": {
            "quantum_rate_schedule": qn.rate_schedule_type,
            "max_update_schedule": qn.max_update_schedule_type,
            "static_quantum_rate": float(qn.static_update_rate),
            "static_max_update": float(qn.static_max_update),
            "quantum_rate_schedule_params": {"start": float(qn.rate_sched_start), "end": float(qn.rate_sched_end)},
            "max_update_schedule_params": {"start": float(qn.max_up_sched_start), "end": float(qn.max_up_sched_end)},
            "max_prob_cap": float(qn.max_prob), "min_prob": float(qn.min_prob),
            "schedule_total_updates": int(qn._U_total),
            "max_update_base": float(qn._suggest_max_update()),
        },
        "rules": {
            "no_op_id": qn.rules.no_op_id, "pool_ids": list(qn.rules.pool_ids),
            "truncate_after_noop": qn.rules.truncate_after_noop,
            "avoid_consecutive_pool": qn.rules.avoid_consecutive_pool,
            "enforce_noop_in_update": qn.rules.enforce_noop_in_update,
        },
        "continuous_genes": int(engine.qpop_params.chromosome.num_genes),
        "penalize_number": engine.penalize_number, "early_stopping": bool(engine.early_stopping),
        "archive_source": engine.archive_source, "archive_identity": engine.archive_identity,
    }
    if getattr(engine, "eliminate_duplicates", False):       # only reported when active
        eff["eliminate_duplicates"] = True
        eff["duplicate_retry_limit"] = int(engine.duplicate_retry_limit)
    if getattr(engine, "ref_dir_count", None) is not None:   # only reported when active
        eff["ref_dir_count"] = int(engine.ref_dir_count)
    if getattr(engine, "_stageB", None) is not None:         # only reported when active
        eff["stageB"] = engine._stageB["config"]
    if getattr(engine, "_stageCL", None) is not None:        # only reported when active
        eff["stageCL"] = engine._stageCL["config"]
    if getattr(engine, "_stagePL", None) is not None:        # only reported when active
        eff["stagePL"] = engine._stagePL["config"]
    return eff


def verify_effective(variant: dict, effective: dict, budget: int) -> list:
    """Compare the configured variant with what the engine reports. Returns mismatches."""
    bad = []

    def check(key, expected, got):
        if expected != got:
            bad.append(f"{key}: configured {expected!r}, effective {got!r}")

    check("evaluation_budget", int(budget), effective["evaluation_budget"])
    algo = variant["algorithm"]
    if algo == "random_search":
        return bad
    check("archive_source", variant["archive_source"], effective["archive_source"])
    check("archive_identity", variant["archive_identity"], effective["archive_identity"])
    check("continuous_genes", 0, effective["continuous_genes"])
    if algo in ("moead", "moead_zl2007"):
        keys = ("population_size", "weight_divisions", "neighbourhood_size", "normalization",
                "replacement", "crossover_rate", "mutation_rate")
        if algo == "moead":
            keys += ("scalarization", "evaluation", "mutation_strategy")
        for key in keys:
            check(key, variant[key], effective[key])
        check("weights_sum_to_one", True, effective["weights_sum_to_one"])
        check("eliminate_duplicates", option(variant, "eliminate_duplicates"),
              effective.get("eliminate_duplicates", False))
        check("duplicate_retry_limit", option(variant, "duplicate_retry_limit"),
              effective.get("duplicate_retry_limit"))
        return bad
    if algo in ("nsga2", "nsga3"):
        for key in ("crossover_rate", "mutation_rate", "mutation_strategy", "elitism"):
            check(key, variant[key], effective[key])
        if algo == "nsga3":
            check("intercept_fallback", option(variant, "intercept_fallback"), effective["intercept_fallback"])
        check("eliminate_duplicates", option(variant, "eliminate_duplicates"),
              effective.get("eliminate_duplicates", False))
        check("duplicate_retry_limit", option(variant, "duplicate_retry_limit"),
              effective.get("duplicate_retry_limit"))
        return bad

    for key in ("num_quantum_ind", "repetition", "elite_mode", "k_elites", "pool_factor",
                "ema_beta", "rank_weighting", "ref_dir_method", "moead_q_low", "moead_q_high",
                "topP_mult", "en_pop_crossover", "mo_crossover_strategy", "pop_crossover_method",
                "pop_crossover_rate", "crossover_frequency"):
        check(key, variant[key], effective[key])
    for key in ("ref_dir_geometry", "ref_dir_rotation"):
        check(key, option(variant, key), effective[key])
    check("ref_dir_count", option(variant, "ref_dir_count"), effective.get("ref_dir_count"))
    nd = option(variant, "ref_dir_count") or int(variant["num_quantum_ind"])
    check("number of reference directions", nd, len(effective["reference_directions"]))
    check("individual_to_direction", [i % nd for i in range(int(variant["num_quantum_ind"]))],
          effective["individual_to_direction"])
    check("eliminate_duplicates", option(variant, "eliminate_duplicates"), effective.get("eliminate_duplicates", False))
    check("duplicate_retry_limit", option(variant, "duplicate_retry_limit"), effective.get("duplicate_retry_limit"))
    check("stageB", option(variant, "stageB"), effective.get("stageB"))
    check("stageCL", option(variant, "stageCL"), effective.get("stageCL"))
    check("stagePL", option(variant, "stagePL"), effective.get("stagePL"))
    if variant["freeze_pmf"]:
        check("pmf_updates_scheduled (freeze_pmf)", 0, effective["pmf_updates_scheduled"])
    else:
        check("update_quantum_gen", variant["update_quantum_gen"], effective["update_quantum_gen"])
    qu, eq = variant["quantum_update"], effective["quantum_update"]
    for key in ("quantum_rate_schedule", "max_update_schedule", "static_quantum_rate",
                "static_max_update", "quantum_rate_schedule_params",
                "max_update_schedule_params", "max_prob_cap"):
        check(f"quantum_update.{key}", qu[key], eq[key])
    if variant["initial_pmf"] == "uniform":
        pmf = effective["initial_pmf"]
        check("initial_pmf uniform", True, bool(np.allclose(pmf, 1.0 / len(pmf))))
    check("initial_pmf_identical_for_all_genes", True, effective["initial_pmf_identical_for_all_genes"])
    rules = effective["rules"]
    check("rules.no_op_id (must be inert)", None, rules["no_op_id"])
    check("rules.pool_ids (must be inert)", [], rules["pool_ids"])
    for key in ("truncate_after_noop", "avoid_consecutive_pool", "enforce_noop_in_update"):
        check(f"rules.{key}", False, rules[key])
    return bad
