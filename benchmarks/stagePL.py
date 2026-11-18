"""Stage PL: the observation channel of the independent PMFs of MoQ-NAS (docs/stages/stagePL_design.md).

Installed by ``install(engine, cfg)`` when a variant carries the optional key ``stagePL``; absent / null installs
nothing (C5 and every earlier arm unchanged). It requires the S5 re-estimation of Stage B
(``stageB.update.rule: reest``) and replaces only the *observation set and its weights* used by that re-estimation:

    p_{i,l}(v) = max{ p_min, (lambda + sum_{a in D_i} w_i(a) 1[a_l = v]) / (F lambda + sum_{a in D_i} w_i(a)) },
    renormalised, then mixed with the previous PMF with the Stage B alpha (alpha = 1 in C5: no memory).

The representation (one independent categorical PMF per gene and individual), the sampling, U1-NR, the archive,
the directions, the evaluator and the budget are untouched. Four separable pieces, none tied to L = 6 or F = 5:

    selection   candidates(engine, cfg, i)    -> ranked observation genotypes of direction i
    filtering   select(X, cfg, canonical)     -> subset (duplicate / functional / Hamming-distance constraints)
    weighting   weights(X, cfg)               -> w_i(a) >= 0 (uniform in PL-2; extension point for PL-3)
    estimation  estimate(X, w, F, lam, floor) -> (L, F) PMF

    stagePL:
      data:      elites     -> ranked direction elites of the update pool (the S5 observations)
                 evaluated  -> every architecture evaluated so far, ranked by the same direction score
      M:         size of the observation set (with data: elites and M = k_elites the rule is exactly S5)
      laplace:   pseudo-count lambda (default: the Stage B value)
      dedup:     none | genotype | functional   (functional needs a canonical form of the space; TSS provided)
      min_hamming: d >= 1: walking down the ranking, a candidate closer than d (Hamming) to an accepted observation
                 is skipped, until M are accepted or the ranking is exhausted ("diverse" selection)
      weights:   uniform        w(a) = 1
                 rank           w(a_k) proportional to 1 / (k + 1) for the k-th observation of the ranking (Zipf),
                                rescaled to mean 1 so that sum w = n: the pseudo-count / data ratio is that of the
                                uniform arm and only the relative weight of the observations changes (PL-3)
                 rank_permuted  the same multiset of weights, randomly permuted over the observations (control:
                                weight shape without quality information). The permutation uses its own generator
                                seeded by (generation, individual, n evaluated): no engine random number is consumed
      schedule:  progress-dependent observation set (final Stage PL schedule, docs/stages/stagePL_schedule_design.md).
                 With U = number of distinct architectures evaluated before the update (evaluator trace: past only),
                 the counts are the convex combination
                     c_i(U) = (1 - s(U)) c_i^E + s(U) c_i^D,
                 c^E = counts of the K direction elites of the update pool (the exact S5 / C5 set), c^D = counts of
                 the configured set (data: evaluated, M). Total mass K + (M - K) s(U), i.e. M(U) = 5 + 45 s(U) for
                 K = 5, M = 50. s = 0 uses c^E alone (bit-identical to C5), s = 1 uses c^D alone (bit-identical to
                 the unscheduled arm).
                     {kind: switch, U_switch: u}           s(U) = 1[U >= u]                         (S1)
                     {kind: ramp, U_start: a, U_end: b}    s(U) = clip(log(U/a) / log(b/a), 0, 1)   (S2)
      match_entropy: elites -> concentration control: after estimation, the PMF of individual i is tempered
                 (p ~ q^tau, one tau per individual, found by bisection) so that its mean normalised entropy equals
                 that of the S5 estimate from the K direction elites at the same update. Shape (which operations are
                 favoured) comes from D_i; the concentration level is the C5 one.

The fit is deterministic given the pool and the evaluator trace (both restored on resume), so no random number is
consumed and an arm with ``data: elites, M: K`` is bit-identical to C5 (tested). Diagnostics, one line per
(generation, individual), go to <run>/stagePL_log.jsonl.
"""
import json
import os

import numpy as np

DATA = ("elites", "evaluated")
DEDUP = ("none", "genotype", "functional")
WEIGHTS = ("uniform", "rank", "rank_permuted")
SCHEDULES = ("switch", "ramp")


def _tss_canonical(x):
    from benchmarks.pmf_audit import tss_canonical
    return tss_canonical(x)


CANONICAL = {"nats_tss": _tss_canonical}


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------

def validate(cfg, stageB_cfg=None) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, dict):
        raise ValueError("stagePL must be a mapping or null")
    extra = set(cfg) - {"data", "M", "laplace", "dedup", "min_hamming", "weights", "match_entropy", "schedule"}
    if extra:
        raise ValueError(f"unknown stagePL keys {sorted(extra)}")
    if cfg.get("data") not in DATA:
        raise ValueError(f"stagePL.data must be one of {DATA}")
    if not isinstance(cfg.get("M"), int) or cfg["M"] < 1:
        raise ValueError("stagePL.M must be a positive integer")
    if "laplace" in cfg and not float(cfg["laplace"]) > 0:
        raise ValueError("stagePL.laplace must be > 0")
    if cfg.get("dedup", "none") not in DEDUP:
        raise ValueError(f"stagePL.dedup must be one of {DEDUP}")
    if "min_hamming" in cfg and (not isinstance(cfg["min_hamming"], int) or cfg["min_hamming"] < 1):
        raise ValueError("stagePL.min_hamming must be an integer >= 1")
    if cfg.get("weights", "uniform") not in WEIGHTS:
        raise ValueError(f"stagePL.weights must be one of {WEIGHTS}")
    if cfg.get("match_entropy") not in (None, "elites"):
        raise ValueError("stagePL.match_entropy must be 'elites' or absent")
    if "schedule" in cfg:
        validate_schedule(cfg["schedule"])
        if cfg["data"] != "evaluated" or any(k in cfg for k in ("laplace", "dedup", "min_hamming", "match_entropy")) \
                or cfg.get("weights", "uniform") != "uniform":
            raise ValueError("stagePL.schedule combines only with data: evaluated, M and uniform weights")
    if stageB_cfg is not None:
        upd = (stageB_cfg or {}).get("update") or {}
        if upd.get("rule") != "reest":
            raise ValueError("stagePL requires stageB.update.rule: reest")


def validate_schedule(sch) -> None:
    if not isinstance(sch, dict) or sch.get("kind") not in SCHEDULES:
        raise ValueError(f"stagePL.schedule.kind must be one of {SCHEDULES}")
    if sch["kind"] == "switch":
        if set(sch) != {"kind", "U_switch"} or not isinstance(sch["U_switch"], int) or sch["U_switch"] < 0:
            raise ValueError("schedule switch needs exactly an integer U_switch >= 0")
    else:
        if set(sch) != {"kind", "U_start", "U_end"} or not all(isinstance(sch[k], int) for k in ("U_start", "U_end")) \
                or not 0 < sch["U_start"] < sch["U_end"]:
            raise ValueError("schedule ramp needs integers 0 < U_start < U_end")


# --------------------------------------------------------------------------------------------------
# Pure pieces (unit-tested with arbitrary L, F)
# --------------------------------------------------------------------------------------------------

def schedule_weight(U, sch) -> float:
    """s(U) in [0, 1], non-decreasing in U (U = distinct architectures evaluated before the update)."""
    if sch["kind"] == "switch":
        return 1.0 if U >= sch["U_switch"] else 0.0
    a, b = float(sch["U_start"]), float(sch["U_end"])
    if U <= a:
        return 0.0
    if U >= b:
        return 1.0
    return float(np.log(U / a) / np.log(b / a))


def mix_counts(CE, CD, s):
    """(1 - s) CE + s CD, returning the operand itself at the endpoints (exact identity, no float round-off)."""
    if s <= 0.0:
        return CE
    if s >= 1.0:
        return CD
    return (1.0 - s) * CE + s * CD

def select(X, cfg, canonical=None):
    """Filter a ranked observation array X (n, L) and keep at most M rows, preserving the ranking order."""
    X = np.asarray(X, dtype=int)
    M = int(cfg["M"])
    dedup = cfg.get("dedup", "none")
    dmin = int(cfg.get("min_hamming", 0))
    if dedup == "functional" and canonical is None:
        raise ValueError("functional dedup needs a canonical form of the space")
    keep, keys = [], set()
    for k in range(len(X)):
        x = X[k]
        if dedup != "none":
            key = canonical(x) if dedup == "functional" else tuple(int(v) for v in x)
            if key in keys:
                continue
        if dmin and keep and int(np.min(np.sum(X[keep] != x, axis=1))) < dmin:
            continue
        if dedup != "none":
            keys.add(key)
        keep.append(k)
        if len(keep) == M:
            break
    return X[keep]


def weights(X, cfg, key=None):
    """Observation weights w(a) for a ranked observation array X (best first). Mean 1 for every scheme."""
    n = len(X)
    kind = cfg.get("weights", "uniform")
    if kind == "uniform" or n == 0:
        return np.ones(n, dtype=float)
    w = 1.0 / np.arange(1, n + 1, dtype=float)
    w *= n / w.sum()
    if kind == "rank_permuted":
        w = np.random.default_rng(key).permutation(w)
    return w


def weighted_counts(X, w, F):
    """(L, F) array of sum_a w(a) 1[a_l = v]."""
    X = np.asarray(X, dtype=int)
    L = X.shape[1]
    C = np.zeros((L, F), dtype=float)
    for l in range(L):
        C[l] = np.bincount(X[:, l], weights=np.asarray(w, float), minlength=F)[:F]
    return C


def estimate(X, w, F, laplace, floor):
    """Weighted Laplace estimate of the independent marginals, floored at ``floor`` and renormalised."""
    C = weighted_counts(X, w, F)
    q = (C + laplace) / (C.sum(-1, keepdims=True) + F * laplace)
    q = np.maximum(q, floor)
    return q / q.sum(-1, keepdims=True)


def mean_entropy(P):
    """Mean normalised entropy of an (L, F) PMF matrix."""
    P = np.asarray(P, float)
    F = P.shape[-1]
    return float(-(P * np.log(np.clip(P, 1e-300, None))).sum(-1).mean() / np.log(F))


def temper(P, tau, floor):
    Q = np.power(np.clip(P, 1e-300, None), tau)
    Q = Q / Q.sum(-1, keepdims=True)
    Q = np.maximum(Q, floor)
    return Q / Q.sum(-1, keepdims=True)


def match_entropy(P, target, floor, lo=0.02, hi=60.0, iters=60):
    """Temper P (p ~ p^tau) so that its mean normalised entropy equals ``target`` (bisection on log tau; entropy
    decreases with tau). Returns (P_tau, tau). If the target is outside the reachable range, the bound is used."""
    a, b = np.log(lo), np.log(hi)
    if mean_entropy(temper(P, lo, floor)) <= target:
        return temper(P, lo, floor), lo
    if mean_entropy(temper(P, hi, floor)) >= target:
        return temper(P, hi, floor), hi
    for _ in range(iters):
        m = 0.5 * (a + b)
        if mean_entropy(temper(P, np.exp(m), floor)) > target:
            a = m
        else:
            b = m
    tau = float(np.exp(0.5 * (a + b)))
    return temper(P, tau, floor), tau


def set_diagnostics(X, canonical=None):
    """Dependence diagnostics of an observation set: distinct genotypes / functions, Hamming-1 clusters
    (connected components of the graph 'differ in at most one gene'), mean pairwise Hamming distance."""
    X = np.asarray(X, dtype=int)
    n = len(X)
    out = {"n": int(n), "n_geno": int(len({tuple(x) for x in X}))}
    if canonical is not None:
        out["n_func"] = int(len({canonical(x) for x in X}))
    if n < 2:
        out.update(n_clusters=int(n), mean_hamming=0.0)
        return out
    D = (X[:, None, :] != X[None, :, :]).sum(-1)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ii, jj = np.where(np.triu(D <= 1, 1))
    for a, b in zip(ii, jj):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    out["n_clusters"] = int(len({find(a) for a in range(n)}))
    out["mean_hamming"] = float(D[np.triu_indices(n, 1)].mean())
    return out


# --------------------------------------------------------------------------------------------------
# Engine glue
# --------------------------------------------------------------------------------------------------

def _evaluated(engine, state):
    """(rows, first-observed objective values) of every architecture evaluated so far (cached per trace length)."""
    ev = engine.eval_func
    key = len(ev._trace)
    if state.get("_key") != key:
        first = {}
        for t in ev._trace:                     # (eval_no, generation, position, row, *values)
            if t[3] not in first:
                first[t[3]] = t[4:]
        rows = np.fromiter(first, dtype=int)
        state.update(_key=key, _rows=rows, _objs=np.array([first[r] for r in rows], dtype=float))
    return state["_rows"], state["_objs"]


def candidates(engine, cfg, i, state, n):
    """Ranked observation genotypes of direction i: the top-n of the source by the direction score."""
    from benchmarks.stageB import _direction_elites
    qn = engine.qpop_net
    helper = qn.moea_helper
    if cfg["data"] == "elites":
        pool, objs = qn.current_pop, qn.current_pop_objs
        return np.asarray(pool[_direction_elites(helper, objs, i, n)], dtype=int)
    ev = engine.eval_func
    rows, objs = _evaluated(engine, state)
    pick = _direction_elites(helper, objs, i, min(n, len(rows)))
    space = ev.space
    return np.array([space.from_arch_str(ev.table.arch_strs[r]) for r in rows[pick]], dtype=int)


def install(engine, cfg, stageB_cfg) -> dict | None:
    from benchmarks.stageB import reestimate
    validate(cfg, stageB_cfg)
    if cfg is None:
        return None
    qn = engine.qpop_net
    Nq, L, F = qn.num_ind, qn.chromosome.num_genes, qn.chromosome.num_functions
    upd = stageB_cfg["update"]
    alpha = float(upd["alpha"])
    lam = float(cfg.get("laplace", upd["laplace"]))
    floor = float(qn.min_prob)
    canonical = CANONICAL.get(engine.eval_func.space.name)
    if cfg.get("dedup") == "functional" and canonical is None:
        raise ValueError(f"no canonical form for space {engine.eval_func.space.name}")
    filtering = cfg.get("dedup", "none") != "none" or "min_hamming" in cfg
    state = {"updates": 0}
    engine._stagePL = {"config": cfg, "state": state}
    log_path = os.path.join(engine.experiment_path, "stagePL_log.jsonl")

    def update_quantum(intensity=None, current_gen=None):
        P = qn.probabilities
        M = int(cfg["M"])
        n_rank = M if not filtering else 10 ** 9      # filtering walks down the full ranking
        recs = []
        newP = np.array(P, copy=True)
        sch = cfg.get("schedule")
        if sch is not None:
            from benchmarks.stageB import _direction_elites
            U = int(len(_evaluated(engine, state)[0]))
            s = schedule_weight(U, sch)
        for i in range(Nq):
            if sch is not None:
                K = int(qn.k_elites)
                E = np.asarray(qn.current_pop[_direction_elites(qn.moea_helper, qn.current_pop_objs, i, K)], dtype=int)
                CE = weighted_counts(E, np.ones(len(E)), F)
                X = candidates(engine, cfg, i, state, M) if s > 0 else E
                CD = weighted_counts(X, np.ones(len(X)), F) if s > 0 else CE
                newP[i] = reestimate(P[i], mix_counts(CE, CD, s), alpha, lam, floor)
                d = set_diagnostics(X if s >= 1 else (E if s <= 0 else np.vstack([E, X])), canonical)
                recs.append({"g": int(engine.current_gen), "i": int(i), **d, "entropy": mean_entropy(newP[i]),
                             "U": U, "s": s, "mass": float(mix_counts(CE, CD, s).sum(-1).mean())})
                continue
            X = candidates(engine, cfg, i, state, n_rank)
            if filtering:
                X = select(X, cfg, canonical)
            w = weights(X, cfg, key=[int(engine.current_gen), int(i), int(len(engine.eval_func._trace))])
            # the exact S5 expression (stageB.reestimate) on the weighted counts: with data: elites, M = K and
            # uniform weights the counts equal the S5 counts and the update is bit-identical to C5
            newP[i] = reestimate(P[i], weighted_counts(X, w, F), alpha, lam, floor)
            tau = None
            if cfg.get("match_entropy") == "elites":
                from benchmarks.stageB import _direction_elites
                E = np.asarray(qn.current_pop[_direction_elites(qn.moea_helper, qn.current_pop_objs, i,
                                                                int(qn.k_elites))], dtype=int)
                ref = reestimate(P[i], weighted_counts(E, np.ones(len(E)), F), alpha, float(upd["laplace"]), floor)
                newP[i], tau = match_entropy(newP[i], mean_entropy(ref), floor)
            d = set_diagnostics(X, canonical)
            rec = {"g": int(engine.current_gen), "i": int(i), **d, "entropy": mean_entropy(newP[i])}
            if tau is not None:
                rec["tau"] = tau
            recs.append(rec)
        qn.probabilities = newP
        state["updates"] += 1
        with open(log_path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    qn.update_quantum = update_quantum
    return {"config": cfg}


def effective(engine) -> dict | None:
    s = getattr(engine, "_stagePL", None)
    return None if s is None else {"config": s["config"]}
