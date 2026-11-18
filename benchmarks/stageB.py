"""Stage B mechanisms for MOQNAS in benchmark mode (docs/stages/stageB.md, stageB_qea_design.md).

Installed on a built MOQNAS engine by ``install(engine, cfg)`` when a variant carries the optional key
``stageB``; absent / null installs nothing and the run is the original one (E3 / E6 untouched, the engine
code in ``algorithms/qnas`` is not modified).

Two independent slots, at most one mechanism each (one mechanism per change):

``variation`` (S1, S2 and their local control), applied to the children after the engine's crossover hook:
    operator: s2 | uniform1 | uniform1_nr | eag
    fraction: share of the R children of every quantum individual produced by the operator (positions with
              repetition index r < round(fraction * R)); the others are the plain PMF draws.
    eag_model_prob: (eag only) probability that a gene is re-sampled from the PMF instead of copied.
  Reference e of a child of individual i: drawn uniformly among the K direction elites of i (the same
  elites that guide the PMF update: archive, weighted sum on the min-max normalised archive, top-K).
  - uniform1: one gene l ~ U{1..L}; new operator ~ U(alphabet minus e_l).           (Hamming exactly 1)
  - uniform1_nr (Stage B1c, A1): uniform1 conditioned on novelty. The child is drawn uniformly among the
              L * (F - 1) Hamming-1 neighbours of e that have not been evaluated in the run (the evaluator's
              distinct set, restored on resume) and are not already in the current batch. If the neighbourhood of
              e is saturated, the other direction elites of i are tried in random order (the child stays at
              Hamming 1 of a direction elite of i); if all are saturated, the plain uniform1 child of the first
              reference is used (a fallback, which may repeat).                          (Hamming exactly 1)
  - s2:       gene l with w(l) proportional to 1 - p[i, l, e_l]; operator o ~ p[i, l, .] restricted to o != e_l.
                                                                                     (Hamming exactly 1)
  - eag:      every gene is re-sampled from p[i, l, .] with probability eag_model_prob, copied from e otherwise
              (guided mutation in the spirit of EA/G, Zhang, Sun & Tsang 2005; Hamming 0..L).

``update`` (S3, S5), replacing the engine's PMF update (schedules, intensity and elite histogram unused):
    rule: ahk | dcga | reest
  - ahk  (amplitudes): Givens rotation of a_{i,l} = sqrt(p_{i,l}) in a plane (e_loser, e_winner).
          credit: attractor -> every own draw x with s_i(b) > s_i(x) against the attractor b, angle / R per draw
                               (Han-Kim-like; the credit run in B1, where it failed CB2/CB4: stageB.md §5);
                  duel      -> R // 2 disjoint duels between own draws (cGA-like), angle / (R // 2) per duel
                               (kept for the record; rejected at B0 as dominated: stageB.md §3.3).
  - dcga (classical twin): the same credit, Euclidean transfer of ``transfer`` probability loser -> winner.
  - reest: p <- (1 - alpha) p + alpha q_hat, q_hat = Laplace-smoothed marginals of the K direction elites.
  Attractor b_i: best member (by s_i) of the archive restricted to members created before this generation
  and descended from individual i (child position mod Nq == i); if none, the best of that restricted archive
  for direction i. Observations: the children of i drawn from P_i in this generation (variation children are
  not draws of P_i and are excluded).

Pure functions are kept separate from the engine glue so that they can be unit-tested (tests/benchmarks/
test_stageB.py) and simulated (scripts/benchmarks/stageB0_validation.py).
"""
import math

import numpy as np

VARIATION_OPERATORS = ("s2", "uniform1", "uniform1_nr", "eag")
UPDATE_RULES = ("ahk", "dcga", "reest")
# attractor: Han-Kim-like (observation vs best own-lineage archive member); passed B0 with a drift warning, run in B1.
# duel: cGA-like (two disjoint duels between own draws per generation; winner by s_i); rejected at B0 (dominated).
CREDITS = ("attractor", "duel")


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------

def validate(cfg) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, dict) or set(cfg) - {"variation", "update"}:
        raise ValueError("stageB must be a mapping with keys among 'variation' and 'update'")
    var, upd = cfg.get("variation"), cfg.get("update")
    if var is None and upd is None:
        raise ValueError("stageB: give 'variation' and/or 'update' (or omit the key)")
    if var is not None:
        op = var.get("operator")
        if op not in VARIATION_OPERATORS:
            raise ValueError(f"stageB.variation.operator must be one of {VARIATION_OPERATORS}")
        allowed = {"operator", "fraction"} | ({"eag_model_prob"} if op == "eag" else set())
        if set(var) != allowed:
            raise ValueError(f"stageB.variation for {op} needs exactly {sorted(allowed)}")
        if not 0 < float(var["fraction"]) <= 1:
            raise ValueError("stageB.variation.fraction must be in (0, 1]")
        if op == "eag" and not 0 < float(var["eag_model_prob"]) <= 1:
            raise ValueError("stageB.variation.eag_model_prob must be in (0, 1]")
    if upd is not None:
        rule = upd.get("rule")
        if rule not in UPDATE_RULES:
            raise ValueError(f"stageB.update.rule must be one of {UPDATE_RULES}")
        need = {"ahk": {"rule", "angle", "credit"}, "dcga": {"rule", "transfer", "credit"},
                "reest": {"rule", "alpha", "laplace"}}[rule]
        if set(upd) != need:
            raise ValueError(f"stageB.update for {rule} needs exactly {sorted(need)}")
        if rule in ("ahk", "dcga") and upd["credit"] not in CREDITS:
            raise ValueError(f"stageB.update.credit must be one of {CREDITS}")
        if rule == "ahk" and not 0 < float(upd["angle"]) < math.pi / 2:
            raise ValueError("stageB.update.angle must be in (0, pi/2)")
        if rule == "dcga" and not 0 < float(upd["transfer"]) < 1:
            raise ValueError("stageB.update.transfer must be in (0, 1)")
        if rule == "reest" and (not 0 < float(upd["alpha"]) <= 1 or float(upd["laplace"]) <= 0):
            raise ValueError("stageB.update: alpha in (0, 1] and laplace > 0")


def events_per_generation(credit: str, repetition: int) -> int:
    """Number of credit events per individual and generation: R observations (attractor) or R // 2 duels."""
    return int(repetition) if credit == "attractor" else int(repetition) // 2


def matched_transfer(angle: float, events: int, num_functions: int) -> float:
    """Euclidean transfer of the dcga twin that equals, at the uniform PMF, the probability moved by one ahk
    event (rotation by angle / events in a plane holding mass 2/F): rho = (2/F)(sin^2(pi/4 + t) - 1/2) = sin(2t)/F."""
    t = float(angle) / int(events)
    return math.sin(2 * t) / int(num_functions)


# --------------------------------------------------------------------------------------------------
# Pure update rules (one gene / one individual)
# --------------------------------------------------------------------------------------------------

def givens_rotate(a: np.ndarray, x: int, b: int, theta: float, floor: float) -> np.ndarray:
    """Rotate the amplitude vector a (a >= 0, ||a|| = 1) by theta in the plane (e_x, e_b), from x towards b.

    Only components x and b change; their joint norm r is preserved, hence ||a|| = 1 exactly. The angle is
    capped so that a_x >= sqrt(floor) (support preservation, R3). Returns a new array."""
    a = np.array(a, dtype=float)
    if x == b:
        return a
    r = math.hypot(a[x], a[b])
    if r <= math.sqrt(floor):
        return a
    phi = math.atan2(a[b], a[x])                          # in [0, pi/2]
    phi_max = math.acos(min(1.0, math.sqrt(floor) / r))   # keeps a_x = r cos(phi) >= sqrt(floor)
    phi_new = min(phi + float(theta), phi_max)
    if phi_new <= phi:
        return a
    a[x], a[b] = r * math.cos(phi_new), r * math.sin(phi_new)
    return a


def euclid_transfer(p: np.ndarray, x: int, b: int, rho: float, floor: float) -> np.ndarray:
    """Move min(rho, p_x - floor) probability from x to b (differential cGA-like step on the simplex)."""
    p = np.array(p, dtype=float)
    if x == b:
        return p
    d = min(float(rho), max(p[x] - floor, 0.0))
    p[x] -= d
    p[b] += d
    return p


def differential_update(P_i: np.ndarray, obs: np.ndarray, better: np.ndarray, b: np.ndarray, rule: str,
                        step: float, floor: float) -> np.ndarray:
    """Apply ahk (step = angle per observation) or dcga (step = transfer) to the PMF P_i (L, F).

    obs (n, L) are own observations in a fixed order; better[k] is s(b) > s(obs[k]). Gene by gene, every
    observation with x_l != b_l and better[k] moves mass from x_l to b_l."""
    P = np.array(P_i, dtype=float)
    for k in range(obs.shape[0]):
        if not better[k]:
            continue
        for l in range(P.shape[0]):
            x, t = int(obs[k, l]), int(b[l])
            if x == t:
                continue
            if rule == "ahk":
                a = givens_rotate(np.sqrt(np.clip(P[l], 0, None)), x, t, step, floor)
                P[l] = a * a
            else:
                P[l] = euclid_transfer(P[l], x, t, step, floor)
    return P


def duel_update(P_i: np.ndarray, obs: np.ndarray, scores: np.ndarray, rule: str, step: float,
                floor: float) -> np.ndarray:
    """cGA-like differential credit: disjoint pairs (0, 1), (2, 3), ... of own draws; in every pair with
    different scores, every gene where the two draws differ moves mass from the loser's operator to the
    winner's (ahk: Givens rotation by ``step``; dcga: Euclidean transfer ``step``). Ties: no update.
    Under neutral scores the winner is a fair coin: dcga is a martingale; ahk has E[dp_k] = (p_j - p_k) sin^2(step)
    for a duel between operators j and k (second-order pull towards equal masses, no drift away from uniform)."""
    P = np.array(P_i, dtype=float)
    for a in range(0, obs.shape[0] - 1, 2):
        sa, sb = float(scores[a]), float(scores[a + 1])
        if sa == sb:
            continue
        w, z = (obs[a], obs[a + 1]) if sa > sb else (obs[a + 1], obs[a])
        for l in range(P.shape[0]):
            x, t = int(z[l]), int(w[l])
            if x == t:
                continue
            if rule == "ahk":
                av = givens_rotate(np.sqrt(np.clip(P[l], 0, None)), x, t, step, floor)
                P[l] = av * av
            else:
                P[l] = euclid_transfer(P[l], x, t, step, floor)
    return P


def reestimate(P: np.ndarray, counts: np.ndarray, alpha: float, laplace: float, floor: float) -> np.ndarray:
    """S5: P <- (1 - alpha) P + alpha q_hat with q_hat = (counts + laplace) / (sum + F * laplace)."""
    F = P.shape[-1]
    q = (counts + laplace) / (counts.sum(-1, keepdims=True) + F * laplace)
    out = (1 - alpha) * P + alpha * q
    out = np.maximum(out, floor)
    return out / out.sum(-1, keepdims=True)


# --------------------------------------------------------------------------------------------------
# Pure variation operators
# --------------------------------------------------------------------------------------------------

def child_uniform1(e: np.ndarray, F: int, rng=np.random) -> np.ndarray:
    c = np.array(e, dtype=int)
    l = int(rng.randint(len(c)))
    alt = [o for o in range(F) if o != c[l]]
    c[l] = alt[int(rng.randint(len(alt)))]
    return c


def hamming1_neighbours(e: np.ndarray, F: int) -> np.ndarray:
    """All L * (F - 1) genotypes at Hamming distance 1 from e, ordered by (gene, operator)."""
    e = np.asarray(e, dtype=int)
    out = []
    for l in range(len(e)):
        for o in range(F):
            if o != e[l]:
                c = e.copy()
                c[l] = o
                out.append(c)
    return np.array(out, dtype=int)


def child_uniform1_nr(e: np.ndarray, F: int, excluded, rng=np.random):
    """uniform1 conditioned on novelty: uniform among the Hamming-1 neighbours whose key is not in ``excluded``.

    ``excluded`` is a callable genotype -> bool (True = already evaluated or already in the batch).
    Returns (child, saturated); saturated=True (child None, no random number consumed) when every neighbour is
    excluded.
    """
    nb = hamming1_neighbours(e, F)
    free = [c for c in nb if not excluded(c)]
    if not free:
        return None, True
    return np.array(free[int(rng.randint(len(free)))], dtype=int), False


def s2_weights(e: np.ndarray, P_i: np.ndarray) -> np.ndarray:
    w = 1.0 - P_i[np.arange(len(e)), np.asarray(e, int)]
    w = np.clip(w, 0.0, None)
    return w / w.sum() if w.sum() > 0 else np.full(len(e), 1.0 / len(e))


def child_s2(e: np.ndarray, P_i: np.ndarray, rng=np.random) -> np.ndarray:
    c = np.array(e, dtype=int)
    L, F = P_i.shape
    l = int(rng.choice(L, p=s2_weights(c, P_i)))
    q = np.array(P_i[l], dtype=float)
    q[c[l]] = 0.0
    q = q / q.sum() if q.sum() > 0 else np.where(np.arange(F) == c[l], 0.0, 1.0 / (F - 1))
    c[l] = int(rng.choice(F, p=q))
    return c


def child_eag(e: np.ndarray, P_i: np.ndarray, model_prob: float, rng=np.random) -> np.ndarray:
    c = np.array(e, dtype=int)
    L, F = P_i.shape
    for l in range(L):
        if rng.rand() < model_prob:
            c[l] = int(rng.choice(F, p=P_i[l] / P_i[l].sum()))
    return c


def eag_prob_for_one_change(L: int, F: int) -> float:
    """Model probability giving one expected modified gene at the uniform PMF: beta * L * (1 - 1/F) = 1."""
    return 1.0 / (L * (1.0 - 1.0 / F))


# --------------------------------------------------------------------------------------------------
# Engine glue
# --------------------------------------------------------------------------------------------------

def _lineage(ident, Nq: int, pop_size: int):
    """(generation, individual) of an engine id 'gen_pos'; individual = pos mod Nq (tile parent map)."""
    try:
        g, p = str(ident).split("_")
        g, p = int(g), int(p)
    except ValueError:
        return None, None
    return g, (p % Nq if p < pop_size else None)


def _direction_elites(helper, pool_objs: np.ndarray, i: int, K: int) -> np.ndarray:
    g = helper._normalize_objectives_01(pool_objs)
    cons = helper._quantile_thresholds(g)
    lam = helper._ref_dirs[helper._ind_to_dir[i]]
    return helper.elite_indices(g, cons, lam, K)


def install(engine, cfg) -> dict | None:
    """Install the Stage B mechanisms on a built MOQNAS engine. ``None`` installs nothing."""
    validate(cfg)
    if cfg is None:
        return None
    qn = engine.qpop_net
    Nq, R, L, F = qn.num_ind, qn.repetition, qn.chromosome.num_genes, qn.chromosome.num_functions
    pop_size = Nq * R
    state = {"batch": None, "pmf_mask": np.ones(pop_size, dtype=bool), "events": 0, "moved": 0.0,
             "nr_children": 0, "nr_fallbacks": 0}
    engine._stageB = {"config": cfg, "state": state}
    var, upd = cfg.get("variation"), cfg.get("update")

    # ---- variation (after the engine's crossover hook, before evaluation) ----
    orig_cross = engine.crossover_network

    def crossover_network(new_pop_net):
        out = orig_cross(new_pop_net)
        state["pmf_mask"] = np.ones(len(out), dtype=bool)
        if var is None or engine.current_gen <= 0:
            return out
        arch, objs = engine.pareto_global_population, engine.pareto_global_fitnesses
        if arch is None or len(arch) == 0:
            return out
        n_var = int(round(float(var["fraction"]) * R))
        helper = qn.moea_helper
        elites = {i: _direction_elites(helper, objs, i, int(qn.k_elites)) for i in range(Nq)}
        out = np.array(out, copy=True)
        if var["operator"] == "uniform1_nr":
            ev = engine.eval_func
            key = ev.space.genotype_to_arch_str
            seen = {ev.table.arch_strs[r] for r in ev._seen_rows}   # read only; restored by the evaluator on resume
            batch = {key(x) for k, x in enumerate(out) if k >= n_var * Nq}  # PMF draws of this generation

            def excluded(g):
                return key(g) in seen or key(g) in batch
        for r in range(n_var):
            for i in range(Nq):
                c = r * Nq + i
                if var["operator"] == "uniform1_nr":
                    # references: the direction elites of i in random order, then the other archive members in
                    # random order; if every neighbourhood is saturated the PMF draw already in slot c is kept.
                    own = [int(elites[i][k]) for k in np.random.permutation(len(elites[i]))]
                    rest = [int(k) for k in np.random.permutation(len(arch)) if int(k) not in set(own)]
                    fb = True
                    for k in own + rest:
                        cand, fb = child_uniform1_nr(arch[k], F, excluded)
                        if not fb:
                            out[c] = cand
                            break
                    state["nr_far"] = state.get("nr_far", 0) + int(not fb and k not in own)
                    batch.add(key(out[c]))
                    state["nr_children"] += 1
                    state["nr_fallbacks"] += int(fb)
                    state["pmf_mask"][c] = bool(fb)      # a kept PMF draw is a PMF observation
                    continue
                e = arch[elites[i][int(np.random.randint(len(elites[i])))]]
                if var["operator"] == "uniform1":
                    out[c] = child_uniform1(e, F)
                elif var["operator"] == "s2":
                    out[c] = child_s2(e, qn.probabilities[i])
                else:
                    out[c] = child_eag(e, qn.probabilities[i], float(var["eag_model_prob"]))
                state["pmf_mask"][c] = False
        return out

    engine.crossover_network = crossover_network

    # ---- record the evaluated batch (observations for the differential rules) ----
    orig_record = engine._record_evaluated

    def _record_evaluated(nets, fits, params, ids):
        state["batch"] = (np.array(nets, copy=True), np.array(fits, copy=True), list(ids))
        return orig_record(nets, fits, params, ids)

    engine._record_evaluated = _record_evaluated

    if upd is None:
        return {"variation": var, "update": None}

    # ---- PMF update ----
    floor = float(qn.min_prob)
    rule = upd["rule"]

    def update_quantum(intensity=None, current_gen=None):
        gen = int(engine.current_gen)
        P = qn.probabilities
        before = P.copy()
        if rule == "reest":
            pool, pool_objs = qn.current_pop, qn.current_pop_objs
            counts = np.zeros_like(P)
            for i in range(Nq):
                pick = _direction_elites(qn.moea_helper, pool_objs, i, int(qn.k_elites))
                for l in range(L):
                    counts[i, l] = np.bincount(pool[pick, l].astype(int), minlength=F)
            qn.probabilities = reestimate(P, counts, float(upd["alpha"]), float(upd["laplace"]), floor)
        else:
            nets, fits, ids = state["batch"]
            arch, afit, aids = engine.pareto_global_population, engine.pareto_global_fitnesses, engine.pareto_global_ids
            lin = [_lineage(a, Nq, pop_size) for a in aids]
            prev = np.array([g is not None and g < gen for g, _ in lin], dtype=bool)
            if not prev.any():
                prev[:] = True
            helper = qn.moea_helper
            allobj = np.vstack([afit[prev], fits])
            gall = helper._normalize_objectives_01(allobj)
            ga, gb = gall[:prev.sum()], gall[prev.sum():]
            a_idx = np.where(prev)[0]
            credit = upd["credit"]
            ev = events_per_generation(credit, R)
            step = float(upd["angle"]) / ev if rule == "ahk" else float(upd["transfer"])
            mask = state["pmf_mask"][:len(nets)]
            for i in range(Nq):
                lam = helper._ref_dirs[helper._ind_to_dir[i]]
                sa = ga @ lam
                own = np.array([lin[j][1] == i for j in a_idx], dtype=bool)
                cand = np.where(own)[0] if own.any() else np.arange(len(a_idx))
                kb = cand[int(np.argmax(sa[cand]))]
                b, sb = arch[a_idx[kb]], sa[kb]
                rows = [c for c in range(len(nets)) if c % Nq == i and c < pop_size and mask[c]]
                if not rows:
                    continue
                obs = nets[rows].astype(int)
                if credit == "duel":
                    sc = gb[rows] @ lam
                    state["events"] += int(sum(sc[a] != sc[a + 1] for a in range(0, len(rows) - 1, 2)))
                    qn.probabilities[i] = duel_update(P[i], obs, sc, rule, step, floor)
                    continue
                better = (gb[rows] @ lam) < sb
                state["events"] += int(sum(int(bt) * int(np.sum(o != b)) for o, bt in zip(obs, better)))
                qn.probabilities[i] = differential_update(P[i], obs, better, b, rule, step, floor)
        state["moved"] += float(0.5 * np.abs(qn.probabilities - before).sum(-1).mean())

    qn.update_quantum = update_quantum
    return {"variation": var, "update": upd}


def effective(engine) -> dict | None:
    sb = getattr(engine, "_stageB", None)
    return None if sb is None else {"config": sb["config"]}
