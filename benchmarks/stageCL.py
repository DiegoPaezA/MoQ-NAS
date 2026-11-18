"""Stage CL: contextual probabilistic models as the sampling distribution of the MoQ-NAS quantum individuals
(docs/stages/stageCL_design.md). Installed by ``install(engine, cfg, stageB_cfg)`` when a variant carries the optional
key ``stageCL``; absent / null installs nothing and the run is unchanged (C5 and every earlier arm bit-identical).

What changes: the PMF draws of every quantum individual i (the children that are not variation children) are drawn
from a model of the joint distribution fitted, at the start of every generation, to the observations of direction i.
Everything else is the C5 machinery: the archive, the direction elites, U1-NR variation (installed by stageB on top
of this hook, so it sees the new draws), the evaluator and the budget. The S5 PMF of the engine is still updated (it
is logged) but is not sampled.

    stageCL:
      model:   product | bayesnet | mixture | hmm           (benchmarks.contextual)
      graph:   chain | chain_random | series_forest | chow_liu | chow_liu_struct    (bayesnet only)
      beta:    back-off strength of the conditionals to the smoothed marginal (bayesnet)
      gate:    significance level of the per-edge G-test of independence (bayesnet; Bonferroni over the edges of
               the graph); an edge that is not significant is dropped and its child falls back to the marginal
      laplace: pseudo-count of the marginals / emissions (default 1.0, the S5 value)
      K / chi: mixture components / hidden states
      data:    elites       -> the K direction elites of i in the update pool (exactly the S5 observations)
               evaluated    -> the top-M of every architecture evaluated so far by the same direction score
      M:       size of the evaluated set (data: evaluated)
      dedup:   functional -> before fitting, observations that compute the same function as a better-ranked one
               are dropped (neutral variants; TSS: dead edges set to none, pmf_audit.tss_canonical). Stage CL
               iteration 2 (design, amendment 2).
      permute: true -> the columns of the observation set are permuted independently before fitting
               (dependencies destroyed, marginals kept): the attribution control.

The fit is memoryless (alpha = 1, like S5), so the state is a function of the pool and of the evaluator trace,
both restored on resume; randomness of fitting (EM initialisation, random orders, permutations) uses a RandomState
seeded by (generation, individual), and sampling uses the global numpy stream like the engine.
"""
import json
import os

import numpy as np

from benchmarks import contextual as CX

MODELS = ("product", "bayesnet", "mixture", "hmm")
GRAPHS = ("chain", "chain_random", "series_forest", "chow_liu", "chow_liu_struct")
DATA = ("elites", "evaluated")
def _tss_canonical(x):
    from benchmarks.pmf_audit import tss_canonical
    return tss_canonical(x)


STRUCTURES = {"nats_tss": {"edges": CX.TSS_EDGES, "canonical": _tss_canonical}}


def validate(cfg) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, dict):
        raise ValueError("stageCL must be a mapping or null")
    allowed = {"model", "graph", "beta", "gate", "laplace", "K", "chi", "data", "M", "permute", "dedup"}
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(f"unknown stageCL keys {sorted(extra)}")
    if cfg.get("model") not in MODELS:
        raise ValueError(f"stageCL.model must be one of {MODELS}")
    if (cfg["model"] == "bayesnet") != ("graph" in cfg):
        raise ValueError("stageCL.graph is required for (and only for) model: bayesnet")
    if "graph" in cfg and cfg["graph"] not in GRAPHS:
        raise ValueError(f"stageCL.graph must be one of {GRAPHS}")
    if cfg.get("data", "elites") not in DATA:
        raise ValueError(f"stageCL.data must be one of {DATA}")
    if (cfg.get("data") == "evaluated") != ("M" in cfg):
        raise ValueError("stageCL.M is required for (and only for) data: evaluated")
    if cfg.get("dedup") not in (None, "functional"):
        raise ValueError("stageCL.dedup must be 'functional' or absent")
    for k in ("beta", "laplace"):
        if k in cfg and not float(cfg[k]) > 0:
            raise ValueError(f"stageCL.{k} must be > 0")


def _spec(cfg):
    spec = {"model": cfg["model"], "laplace": float(cfg.get("laplace", 1.0))}
    for k in ("graph", "beta", "gate", "K", "chi"):
        if k in cfg:
            spec[k] = cfg[k]
    return spec


def _evaluated(engine):
    """(rows, first-observed objective values) of every architecture evaluated so far; cached per generation."""
    ev = engine.eval_func
    cache = engine._stageCL["state"].setdefault("_cache", {})
    key = (int(engine.current_gen), len(ev._trace))
    if cache.get("key") != key:
        first = {}
        for t in ev._trace:                     # (eval_no, generation, position, row, *values)
            if t[3] not in first:
                first[t[3]] = t[4:]
        rows = np.fromiter(first, dtype=int)
        cache.update(key=key, rows=rows, objs=np.array([first[r] for r in rows], dtype=float))
    return cache["rows"], cache["objs"]


def observations(engine, cfg, i, K):
    """Observation set of individual i at the current generation, or None before the first update pool."""
    from benchmarks.stageB import _direction_elites
    qn = engine.qpop_net
    helper = qn.moea_helper
    if cfg.get("data", "elites") == "elites":
        objs = getattr(qn, "current_pop_objs", None)
        if objs is None or engine.current_gen <= 1:
            return None
        return np.asarray(qn.current_pop[_direction_elites(helper, objs, i, K)], dtype=int)
    ev = engine.eval_func
    if engine.current_gen <= 1 or not ev._trace:
        return None
    rows, objs = _evaluated(engine)
    pick = _direction_elites(helper, objs, i, int(cfg["M"]))
    space = ev.space
    return np.array([space.from_arch_str(ev.table.arch_strs[r]) for r in rows[pick]], dtype=int)


def fit_individual(engine, cfg, i, K, L, F, structure):
    X = observations(engine, cfg, i, K)
    if X is None:
        return None
    if cfg.get("dedup") == "functional":
        canon = structure["canonical"]
        keep, seen = [], set()
        for k, x in enumerate(X):                # observations are in the elite order of the engine
            c = canon(x)
            if c not in seen:
                seen.add(c)
                keep.append(k)
        X = X[keep]
    engine._stageCL["state"]["_last_n_obs"] = len(X)
    rng = np.random.RandomState(int(engine.current_gen) * 1009 + i)
    if cfg.get("permute"):
        X = CX.permute_columns(X, rng)
    spec = _spec(cfg)
    spec["seed"] = int(engine.current_gen) * 1009 + i
    return CX.make_model(spec, CX.Space([F] * L), X, None, structure, rng)


def install(engine, cfg, stageB_cfg=None) -> dict | None:
    validate(cfg)
    if cfg is None:
        return None
    qn = engine.qpop_net
    Nq, R, L, F = qn.num_ind, qn.repetition, qn.chromosome.num_genes, qn.chromosome.num_functions
    var = (stageB_cfg or {}).get("variation")
    n_var = int(round(float(var["fraction"]) * R)) if var else 0
    space_name = engine.eval_func.space.name
    structure = STRUCTURES.get(space_name)
    if (cfg.get("graph") in ("series_forest", "chow_liu_struct") or cfg.get("dedup")) and structure is None:
        raise ValueError(f"no structural description for space {space_name}")
    state = {"fits": 0, "draws": 0, "n_params": [], "n_obs": []}
    engine._stageCL = {"config": cfg, "state": state}
    orig_cross = engine.crossover_network

    def crossover_network(new_pop_net):
        out = orig_cross(new_pop_net)
        if engine.current_gen <= 0:
            return out
        out = np.array(out, copy=True)
        for i in range(Nq):
            model = fit_individual(engine, cfg, i, int(qn.k_elites), L, F, structure)
            if model is None:
                continue                         # no update pool yet: the initial PMF draws are kept
            _log(engine, i, model, state["_last_n_obs"])
            slots = [r * Nq + i for r in range(n_var, R)]
            out[slots] = model.sample(len(slots), np.random)
            state["fits"] += 1
            state["draws"] += len(slots)
            if len(state["n_params"]) < 1000:
                state["n_params"].append(int(model.n_params()))
        return out

    engine.crossover_network = crossover_network
    return {"config": cfg}


def _log(engine, i, model, X_n):
    """One line per (generation, individual) in <run>/stageCL_log.jsonl (diagnostics only; on resume the regenerated
    generations are appended again and the last line of a (generation, individual) key wins)."""
    rec = {"g": int(engine.current_gen), "i": int(i), "n_obs": int(X_n), "n_params": int(model.n_params())}
    if isinstance(model, CX.BayesNet):
        rec["active"] = [[int(p), int(l)] for l, ps in enumerate(model.active) for p in ps]
    if engine.current_gen % 10 == 0:
        rec["neff"] = CX.effective_size(model, model.space)
    path = os.path.join(engine.experiment_path, "stageCL_log.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def effective(engine) -> dict | None:
    s = getattr(engine, "_stageCL", None)
    return None if s is None else {"config": s["config"]}
