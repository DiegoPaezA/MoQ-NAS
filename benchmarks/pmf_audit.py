"""Read-only utilities for the PMF learning audit.

Nothing here changes the optimizer. The update rule is the engine's own
``QPopulationNetwork._update`` and the direction-conditioned targets come
from the engine's own ``MOEADHelper``; both are called unchanged. The only
rule implemented here is the convex update written in the manuscript
(``p <- p + rho (q - p)``), used solely as an analytical comparison.

Groups of functions:
- update rules and schedules (``engine_update``, ``engine_step``,
  ``convex_step``, ``schedule``);
- probabilities of genotypes and patterns under per-gene PMFs
  (``genotype_prob``, ``set_mass``, ``pair_prob``);
- dependence between genes in a set of genotypes (``mutual_information``,
  ``mi_null``, ``total_correlation``);
- representation semantics (``tss_live_edges``, ``tss_canonical``,
  ``strip_noop``);
- loading of benchmark runs (``load_run``) and replay of their targets
  (``targets_for_generation``);
- synthetic elite generators and an open-loop replay (``replay``) and a
  closed-loop toy problem (``toy_closed_loop``) for controlled tests.
"""
import json
import os
import pickle
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from algorithms.qnas.helpers.configs import MOEAConfig
from algorithms.qnas.helpers.moea_helper import MOEADHelper
from algorithms.qnas.population import QPopulationNetwork

# ------------------------------------------------------------ update rules --


def engine_update(P_rows, winners, bump, max_prob=0.9, min_prob=0.002):
    """The engine's ``_update`` (winner +bump, others scaled down, clamp, renormalise)."""
    ns = SimpleNamespace(max_prob=float(max_prob), min_prob=float(min_prob))
    P = np.array(P_rows, dtype=float, copy=True)
    return QPopulationNetwork._update(ns, P, np.asarray(winners, dtype=int),
                                      np.asarray(bump, dtype=float))


def engine_step(P_rows, Q_rows, eta_base, rng, max_prob=0.9, min_prob=0.002):
    """One update of the selected rows exactly as ``update_quantum`` does it.

    winner = argmax(q + U(0, 1e-6)), bump = eta_base * max(q[winner], 1e-8).
    Returns the new rows and the winners.
    """
    Q = np.asarray(Q_rows, dtype=float)
    w = np.argmax(Q + rng.uniform(0, 1e-6, size=Q.shape), axis=1)
    bump = eta_base * np.maximum(Q[np.arange(len(w)), w], 1e-8)
    return engine_update(P_rows, w, bump, max_prob, min_prob), w


def convex_step(P_rows, Q_rows, rho, max_prob=0.9, min_prob=0.002):
    """Manuscript Eq. (7): p <- p + rho (q - p); then bounds and renormalisation.

    Analysis only: this rule is not implemented in the engine.
    """
    P = np.asarray(P_rows, dtype=float)
    rho = np.broadcast_to(np.asarray(rho, dtype=float).reshape(-1, 1), (P.shape[0], 1))
    P = P + rho * (np.asarray(Q_rows, dtype=float) - P)
    P = np.clip(P, min_prob, max_prob)
    return P / P.sum(axis=1, keepdims=True)


def schedule(u, U, F, quantum_update):
    """(eta, mu) of update ``u`` of ``U`` with the engine's own schedule functions."""
    rp = quantum_update.get("quantum_rate_schedule_params", {})
    mp = quantum_update.get("max_update_schedule_params", {})
    if quantum_update.get("quantum_rate_schedule", "cosine") == "static":
        eta = float(quantum_update.get("static_quantum_rate", 0.08))
    else:
        eta = QPopulationNetwork._cosine_schedule_cyclic(None, u, U, rp.get("start", 0.08), rp.get("end", 0.002))
    if quantum_update.get("max_update_schedule", "cosine") == "static":
        mu = float(quantum_update.get("static_max_update", 0.02))
    else:
        base = QPopulationNetwork._suggest_max_update(SimpleNamespace(chromosome=SimpleNamespace(num_functions=F)))
        mu = base * QPopulationNetwork._cosine_annealing_schedule(None, u, U, mp.get("start", 0.3), mp.get("end", 0.16))
    return float(eta), float(mu)


def histogram_rows(genotypes, cols, F):
    """Per selected gene, the operator frequencies among ``genotypes`` (the target q)."""
    G = np.asarray(genotypes, dtype=int)
    Q = np.zeros((len(cols), F))
    for r, j in enumerate(cols):
        Q[r] = np.bincount(G[:, j], minlength=F) / max(1, G.shape[0])
    return Q


# ------------------------------------------------- probabilities of sets ---


def genotype_prob(P, G):
    """Probability of each genotype in ``G`` (n, L) under per-gene PMFs ``P`` (L, F)."""
    G = np.asarray(G, dtype=int)
    return np.prod(P[np.arange(P.shape[0])[None, :], G], axis=1)


def set_mass(P, G):
    """Probability that one sample of the product distribution falls in the set ``G``."""
    G = np.unique(np.asarray(G, dtype=int), axis=0)
    return float(genotype_prob(P, G).sum())


def pair_prob(P, l1, o1, l2, o2):
    return float(P[l1, o1] * P[l2, o2])


def mixture_mass(Ps, weights, G):
    return float(sum(w * set_mass(P, G) for P, w in zip(Ps, weights)))


def marginals(G, F, smoothing=0.0):
    G = np.asarray(G, dtype=int)
    L = G.shape[1]
    P = np.stack([np.bincount(G[:, l], minlength=F) for l in range(L)]).astype(float) + smoothing
    return P / P.sum(axis=1, keepdims=True)


def mode_pmf(G, F, max_prob=0.9):
    """Fixed point of winner-takes-all for a stationary target: mass max_prob on each gene's mode."""
    M = marginals(G, F)
    P = np.full_like(M, (1 - max_prob) / (F - 1))
    P[np.arange(M.shape[0]), M.argmax(axis=1)] = max_prob
    return P


# ------------------------------------------------------- dependence ------


def _mi(x, y, F):
    joint = np.zeros((F, F))
    np.add.at(joint, (x, y), 1)
    joint /= joint.sum()
    px, py = joint.sum(1), joint.sum(0)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / np.outer(px, py)[nz])).sum())


def mutual_information(G, F):
    """Pairwise mutual information (nats) between genes of the genotypes ``G``."""
    G = np.asarray(G, dtype=int)
    L = G.shape[1]
    MI = np.zeros((L, L))
    for a, b in combinations(range(L), 2):
        MI[a, b] = MI[b, a] = _mi(G[:, a], G[:, b], F)
    return MI


def mi_null(G, F, n_perm=500, seed=0):
    """Permutation null: columns shuffled independently (marginals kept, dependence removed).

    Returns (observed MI matrix, mean null MI matrix, one-sided p-value matrix).
    """
    rng = np.random.default_rng(seed)
    G = np.asarray(G, dtype=int)
    obs = mutual_information(G, F)
    L = G.shape[1]
    ge = np.zeros((L, L))
    acc = np.zeros((L, L))
    for _ in range(n_perm):
        S = np.column_stack([rng.permutation(G[:, l]) for l in range(L)])
        m = mutual_information(S, F)
        acc += m
        ge += m >= obs - 1e-12
    return obs, acc / n_perm, (ge + 1) / (n_perm + 1)


def entropy_rows(P):
    P = np.clip(np.asarray(P, dtype=float), 1e-300, 1)
    return -(P * np.log(P)).sum(axis=-1)


def total_correlation(G, F):
    """Sum of marginal entropies minus the joint entropy of the empirical distribution (nats).

    Biased upwards for small sets; compare with ``mi_null`` style nulls.
    """
    G = np.asarray(G, dtype=int)
    _, counts = np.unique(G, axis=0, return_counts=True)
    p = counts / counts.sum()
    joint = float(-(p * np.log(p)).sum())
    return float(entropy_rows(marginals(G, F)).sum() - joint)


# ------------------------------------------------- representation -------

# NATS-Bench TSS gene order (official string): 1<-0, 2<-0, 2<-1, 3<-0, 3<-1, 3<-2
TSS_EDGES = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
TSS_NONE = 0


def tss_live_edges(genotype):
    """Edges that lie on some input->output path of non-``none`` edges (functional edges)."""
    on = [(s, d) for (s, d), op in zip(TSS_EDGES, genotype) if int(op) != TSS_NONE]
    fwd, bwd = {0}, {3}
    for s, d in sorted(on, key=lambda e: e[1]):
        if s in fwd:
            fwd.add(d)
    for s, d in sorted(on, key=lambda e: -e[0]):
        if d in bwd:
            bwd.add(s)
    return tuple(int((s, d) in on and s in fwd and d in bwd) for (s, d) in TSS_EDGES)


def tss_canonical(genotype):
    """Genotype with every non-functional edge set to ``none`` (same computation graph)."""
    live = tss_live_edges(genotype)
    return tuple(int(op) if l else TSS_NONE for op, l in zip(genotype, live))


def strip_noop(genotype, noop_id):
    """Native sequential space: the effective layer sequence (NoOp is an identity layer)."""
    return tuple(int(g) for g in genotype if int(g) != noop_id)


# ------------------------------------------------- benchmark runs -------


def load_run(run_dir):
    """Meta, trace, per-generation PMFs and guiding pools, genotype -> engine objectives."""
    with open(os.path.join(run_dir, "run_meta.json")) as f:
        meta = json.load(f)
    with np.load(os.path.join(run_dir, "eval_trace.npz")) as d:
        trace = {k: d[k] for k in d.files}
    with open(os.path.join(run_dir, "data_QNAS.pkl"), "rb") as f:
        data = pickle.load(f)
    with open(os.path.join(run_dir, "unique_networks.pkl"), "rb") as f:
        uniq = pickle.load(f)
    fit = {tuple(int(x) for x in k): np.asarray(v["fitness"], dtype=float) for k, v in uniq.items()}
    gens = sorted(data)
    P = {g: np.asarray(data[g]["net_probs"], dtype=float) for g in gens}
    pool = {g: np.asarray(data[g]["net_pop"], dtype=int) for g in gens}
    return SimpleNamespace(meta=meta, trace=trace, P=P, pool=pool, fit=fit, gens=gens,
                           eff=meta["effective_parameters"])


def helper_for(run):
    eff = run.eff
    senses = [str(s) for s in run.trace["objective_senses"]]
    cfg = MOEAConfig(moead_q_low=eff["moead_q_low"], moead_q_high=eff["moead_q_high"],
                     topP_mult=eff["topP_mult"], ref_dir_method=eff.get("ref_dir_method", "das-dennis"))
    h = MOEADHelper(len(senses), senses, eff["num_quantum_ind"], cfg)
    h._ref_dirs = np.asarray(eff["reference_directions"], dtype=float)
    h._ind_to_dir = np.asarray(eff["individual_to_direction"], dtype=int)
    return h


def direction_elites(run, helper, g):
    """Genotypes of the K direction-conditioned elites of each quantum individual at generation g."""
    pool = run.pool[g]
    objs = np.stack([run.fit[tuple(int(x) for x in a)] for a in pool])
    gg = helper._normalize_objectives_01(objs)
    cons = helper._quantile_thresholds(gg)
    K = run.eff["k_elites"]
    out = []
    for i in range(run.eff["num_quantum_ind"]):
        lam = helper._ref_dirs[helper._ind_to_dir[i]]
        out.append(pool[helper.elite_indices(gg, cons, lam, K)])
    return out


def previous_pmf(run, g):
    if g - 1 in run.P:
        return run.P[g - 1]
    P0 = np.asarray(run.eff["initial_pmf"], dtype=float)
    Nq = run.eff["num_quantum_ind"]
    return np.tile(P0, (Nq, run.P[g].shape[1], 1))


def row_genotypes(table, space):
    """(rows, L) genotype array for every table row."""
    return np.array([space.from_arch_str(s) for s in table.arch_strs], dtype=int)


# ------------------------------------------------- synthetic tests ------


def replay(elite_fn, L, F, T, rule, rng, quantum_update, p0=None, max_prob=0.9, min_prob=0.002,
           record=None):
    """Open-loop replay of one quantum individual.

    ``elite_fn(P, rng) -> (K, L)`` gives the guiding set of each update.
    ``rule``: 'wta' (engine), 'convex' (manuscript Eq. 7 with the same rho) or 'frozen'.
    The schedule, gene selection and intensity follow the benchmark engine:
    eta(u), mu(u) from ``schedule``; genes selected with prob. eta; intensity ~ U(0, 1).
    """
    P = np.full((L, F), 1.0 / F) if p0 is None else np.array(p0, dtype=float)
    hist = []
    for u in range(T):
        eta, mu = schedule(u, T, F, quantum_update)
        iota = rng.random()
        cols = np.flatnonzero(rng.random(L) <= eta)
        E = elite_fn(P, rng)
        if cols.size and rule != "frozen":
            Q = histogram_rows(E, cols, F)
            if rule == "wta":
                P[cols], _ = engine_step(P[cols], Q, iota * mu, rng, max_prob, min_prob)
            elif rule == "convex":
                c = Q.max(axis=1)
                P[cols] = convex_step(P[cols], Q, iota * mu * np.maximum(c, 1e-8), max_prob, min_prob)
            else:
                raise ValueError(rule)
        if record is not None:
            hist.append(record(P))
    return P, hist


def toy_fitness(G, a=1, b=2, base_op=3):
    """Synthetic single-objective landscape with a known dependency on genes 0 and 1.

    +2 per gene (2..L-1) equal to ``base_op``; genes 0 and 1: +6 only when they are equal and
    in {a, b}; each of them alone in {a, b} without its partner costs -2. Optima: (a, a, base...)
    and (b, b, base...), two incompatible modes of equal fitness.
    """
    G = np.asarray(G, dtype=int)
    f = 2.0 * (G[:, 2:] == base_op).sum(axis=1)
    in0, in1 = np.isin(G[:, 0], (a, b)), np.isin(G[:, 1], (a, b))
    match = (G[:, 0] == G[:, 1]) & in0
    return f + 6.0 * match - 2.0 * ((in0 | in1) & ~match)


def toy_closed_loop(rule, seed, L=6, F=5, Nq=5, R=4, T=99, K=5, quantum_update=None, crossover=False):
    """Tiny closed-loop EDA on ``toy_fitness`` (no NAS, no training).

    Each generation samples Nq*R genotypes (R per quantum individual), keeps a best-so-far
    archive of distinct genotypes, takes the top K as the common guiding set and updates every
    quantum individual with ``rule`` (as ``replay``). With ``crossover`` a share of 0.4 of the
    samples is replaced by a one-point recombination with a random top-K member, mimicking the
    engine's role of donors (not its exact operator mix).
    Returns per-generation records.
    """
    rng = np.random.default_rng(seed)
    qu = quantum_update or {"quantum_rate_schedule": "cosine", "max_update_schedule": "cosine",
                            "quantum_rate_schedule_params": {"start": 0.25, "end": 0.1},
                            "max_update_schedule_params": {"start": 1.0, "end": 0.8}}
    P = np.full((Nq, L, F), 1.0 / F)
    archive = {}
    rec = []
    for u in range(T + 1):
        S = np.stack([[rng.choice(F, p=P[k, l]) for l in range(L)] for _ in range(R) for k in range(Nq)])
        if crossover and archive:
            top = np.array(sorted(archive, key=lambda x: -archive[x])[:K])
            idx = rng.choice(len(S), int(0.4 * len(S)), replace=False)
            for i in idx:
                d = top[rng.integers(len(top))]
                c = rng.integers(1, L)
                S[i, c:] = d[c:]
        f = toy_fitness(S)
        for s, v in zip(map(tuple, S), f):
            archive[s] = v
        top = np.array(sorted(archive, key=lambda x: -archive[x])[:K])
        best = max(archive.values())
        mode_a = float(np.mean([P[k, 0, 1] * P[k, 1, 1] for k in range(Nq)]))
        mode_b = float(np.mean([P[k, 0, 2] * P[k, 1, 2] for k in range(Nq)]))
        mism = float(np.mean([P[k, 0, 1] * P[k, 1, 2] + P[k, 0, 2] * P[k, 1, 1] for k in range(Nq)]))
        rec.append({"gen": u, "best": best, "sampled_match": float(np.mean((S[:, 0] == S[:, 1]) & np.isin(S[:, 0], (1, 2)))),
                    "p_match_a": mode_a, "p_match_b": mode_b, "p_mismatch": mism,
                    "top_has_both_modes": bool(any(t[0] == t[1] == 1 for t in top) and any(t[0] == t[1] == 2 for t in top))})
        if u == T or rule == "frozen":
            continue
        eta, mu = schedule(u, T, F, qu)
        iota = rng.random()
        for k in range(Nq):
            cols = np.flatnonzero(rng.random(L) <= eta)
            if not cols.size:
                continue
            Q = histogram_rows(top, cols, F)
            if rule == "wta":
                P[k, cols], _ = engine_step(P[k, cols], Q, iota * mu, rng)
            else:
                P[k, cols] = convex_step(P[k, cols], Q, iota * mu * np.maximum(Q.max(axis=1), 1e-8))
    return rec


def elite_gen_single(pattern, noise=0.1, K=5):
    pattern = np.asarray(pattern, dtype=int)

    def fn(P, rng):
        E = np.tile(pattern, (K, 1))
        flip = rng.random(E.shape) < noise
        E[flip] = rng.integers(0, P.shape[1], size=flip.sum())
        return E
    return fn


def elite_gen_modes(patterns, weights=None, K=5):
    patterns = np.asarray(patterns, dtype=int)
    w = np.ones(len(patterns)) / len(patterns) if weights is None else np.asarray(weights, float)

    def fn(P, rng):
        return patterns[rng.choice(len(patterns), size=K, p=w)]
    return fn


def elite_gen_independent(q, L, K=5):
    q = np.asarray(q, dtype=float)

    def fn(P, rng):
        return rng.choice(len(q), size=(K, L), p=q)
    return fn


def elite_gen_neutral(K=5):
    """Neutral objectives: elites are just samples of the current PMF."""
    def fn(P, rng):
        return np.stack([[rng.choice(P.shape[1], p=P[l]) for l in range(P.shape[0])] for _ in range(K)])
    return fn
