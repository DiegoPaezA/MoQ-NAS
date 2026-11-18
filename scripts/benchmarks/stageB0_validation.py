"""Stage B0: technical validation of the Stage B update rules and variation operators (no table, no search).

Simulates one quantum individual (L = 6 genes, F = 5 operators, R = 4 observations per generation, 52
generations ~ U = 1000 under B_dist) with three update rules:
  e3   = the engine rule of E3 (cyclic-cosine selection eta(u), cosine max_update, U(0,1) intensity, mode of the
         target histogram, convex step towards the winner, cap 0.9, floor 0.002), re-implemented from
         algorithms/qnas/population.py for the simulation only;
  ahk  = benchmarks.stageB Givens rotation (angle 0.02 pi per generation, angle / R per observation);
  dcga = benchmarks.stageB Euclidean twin (transfer matched at the uniform PMF).
Regimes:
  informative: fixed attractor b* (e3: the K = 5 elites all equal b*), credit always true;
  neutral:     attractor redrawn uniformly with probability `renew` per generation, credit ~ Bernoulli(0.8)
               (as in a neutral engine run: the archive best beats a fresh draw most of the time);
               e3: a persistent set of 5 uniform elites, each redrawn with probability `renew` per generation
               (same persistence as the attractor, so that the comparison is symmetric).
Outputs: data/benchmarks/analysis/stageB/b0/{b0.json, b0.md}. Also the sig-cGA power analysis and the
locality of the variation operators.

    python scripts/benchmarks/stageB0_validation.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from benchmarks import stageB as B  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB", "b0")
L, F, R, G, U_TOTAL, FLOOR, CAP = 6, 5, 4, 52, 99, 0.002, 0.9
ANGLE = 0.0628319
CREDITS = ("attractor", "duel")


def step_for(rule, credit):
    ev = B.events_per_generation(credit, R)
    return ANGLE / ev if rule == "ahk" else B.matched_transfer(ANGLE, ev, F)


def diff_update(P, obs, rng, rule, credit, regime, b, credit_p=0.8):
    if credit == "attractor":
        better = np.ones(R, bool) if regime == "informative" else rng.random(R) < credit_p
        return B.differential_update(P, obs, better, b, rule, step_for(rule, credit), FLOOR)
    # duel: informative = number of genes equal to the target b (OneMax-like); neutral = fair coin
    sc = (obs == b).sum(1).astype(float) if regime == "informative" else rng.random(R)
    return B.duel_update(P, obs, sc, rule, step_for(rule, credit), FLOOR)
SEEDS = range(200)


def e3_step(P, q, u, rng):
    eta = 0.10 + 0.15 * 0.5 * (1 + math.cos(2 * math.pi * u / U_TOTAL))
    mu = 0.07 * (0.8 + 0.2 * 0.5 * (1 + math.cos(math.pi * min(u, U_TOTAL) / U_TOTAL)))
    iota = rng.random()
    P = P.copy()
    for l in range(L):
        if rng.random() > eta:
            continue
        w = int(np.argmax(q[l] + rng.uniform(0, 1e-6, F)))
        d = min(iota * mu * q[l, w], max(CAP - P[l, w], 0))
        lam = d / (1 - P[l, w]) if P[l, w] < 1 else 0
        P[l] = (1 - lam) * P[l] + lam * np.eye(F)[w]
        P[l] = np.maximum(P[l], FLOOR); P[l] /= P[l].sum()
    return P


def simulate(rule, regime, seed, renew=0.3, credit="duel"):
    rng = np.random.default_rng(seed)
    P = np.full((L, F), 1 / F)
    b = rng.integers(0, F, L)
    elites = rng.integers(0, F, (5, L))
    tv, conc = [], []
    for u in range(G):
        if regime == "neutral" and rng.random() < renew:
            b = rng.integers(0, F, L)
        if regime == "neutral":                 # persistent elite set with the same renewal rate (symmetric model)
            new = rng.random(5) < renew
            elites[new] = rng.integers(0, F, (int(new.sum()), L))
        obs = np.array([[rng.choice(F, p=P[l]) for l in range(L)] for _ in range(R)])
        before = P.copy()
        if rule == "e3":
            if regime == "informative":
                elites = np.tile(b, (5, 1))
            q = np.stack([np.bincount(elites[:, l], minlength=F) / 5 for l in range(L)])
            P = e3_step(P, q, u, rng)
        else:
            P = diff_update(P, obs, rng, rule, credit, regime, b)
        tv.append(float(0.5 * np.abs(P - before).sum(1).mean()))
        Pc = np.clip(P, 1e-12, 1)
        conc.append(float(1 - np.mean(-(Pc * np.log(Pc)).sum(1) / math.log(F))))
    target = float(np.mean(P[np.arange(L), b])) if regime == "informative" else float("nan")
    return {"tv_mean": float(np.mean(tv)), "tv_first10": float(np.mean(tv[:10])), "concentration": conc[-1],
            "p_attractor": target, "conc_curve": conc}


ARMS = (("e3", None), ("ahk", "attractor"), ("dcga", "attractor"), ("ahk", "duel"), ("dcga", "duel"))


def sweep():
    out = {}
    for regime in ("informative", "neutral"):
        for rule, credit in ARMS:
            tag = rule if credit is None else f"{rule}-{credit}"
            rs = [simulate(rule, regime, s, credit=credit) for s in SEEDS]
            out[f"{regime}|{tag}"] = {k: float(np.median([r[k] for r in rs])) for k in
                                       ("tv_mean", "tv_first10", "concentration", "p_attractor")}
            out[f"{regime}|{tag}"]["conc_q90"] = float(np.quantile([r["concentration"] for r in rs], 0.9))
            curve = np.median([r["conc_curve"] for r in rs], axis=0)
            out[f"{regime}|{tag}"]["gens_to_p05"] = None
            if regime == "informative":
                gens = []
                for s in list(SEEDS)[:50]:
                    rng_rule = simulate_track(rule, s, credit)
                    gens.append(rng_rule)
                out[f"{regime}|{tag}"]["gens_to_p05"] = float(np.median(gens))
            out[f"{regime}|{tag}"]["conc_curve_median"] = curve[::5].round(4).tolist()
    for renew in (0.1, 0.5):
        for rule, credit in ARMS:
            tag = rule if credit is None else f"{rule}-{credit}"
            rs = [simulate(rule, "neutral", s, renew=renew, credit=credit) for s in SEEDS]
            out[f"neutral_renew{renew}|{tag}"] = {"concentration": float(np.median([r["concentration"] for r in rs]))}
    return out


def simulate_track(rule, seed, credit=None, horizon=400):
    """Generations until the mean probability of the attractor reaches 0.5 (informative regime)."""
    rng = np.random.default_rng(seed)
    P = np.full((L, F), 1 / F)
    b = rng.integers(0, F, L)
    for u in range(horizon):
        if np.mean(P[np.arange(L), b]) >= 0.5:
            return u
        obs = np.array([[rng.choice(F, p=P[l]) for l in range(L)] for _ in range(R)])
        if rule == "e3":
            P = e3_step(P, np.stack([np.eye(F)[b[l]] for l in range(L)]), u, rng)
        else:
            P = diff_update(P, obs, rng, rule, credit, "informative", b)
    return horizon


def sigcga_power():
    """Can a sig-cGA-style significance test fire within the budget? (categorical adaptation, per (i, l)).

    Evidence: R = 4 own draws -> 2 disjoint pairs per generation (independent duels); the winner's operator is
    appended to the history H_{i,l} (as in sig-cGA, Doerr & Krejca, Alg. 1). Under no selection bias the
    winner's operator ~ p. 'up' for operator k if, on a suffix of length 2^m, count_k >= 2^m p_k + s(eps, 2^m p_k),
    s(eps, mu) = eps * max(sqrt(mu ln n), ln n). n is taken as the number of (i, l, k) frequencies, Nq L F = 150.
    eps from the paper's guidance eps >= 3 (r + 1 + q) is far above what is usable; we report the smallest eps
    that keeps the run-wide false-positive probability <= 0.05 under the null (Monte Carlo), and the largest
    possible winner frequency of an operator that ALWAYS wins when drawn: 1 - (1 - p_k)^2.
    """
    rng = np.random.default_rng(0)
    n = 5 * L * F
    lnn = math.log(n)
    hist_len = 2 * (G - 1)                     # entries per (i, l) over the run
    windows = [2 ** m for m in range(1, int(math.log2(hist_len)) + 1)]

    def fires(Hk, p, eps):
        for w in windows:
            if len(Hk) < w:
                break
            c = int(np.sum(Hk[-w:]))
            mu = w * p
            if c >= mu + eps * max(math.sqrt(mu * lnn), lnn):
                return True
        return False

    def fp_rate(eps, reps=400):
        hit = 0
        for _ in range(reps):
            any_fire = False
            for _ in range(5 * L):             # one run: all (i, l) histories, all k, checked every generation
                H = rng.choice(F, size=hist_len)          # winner operators under the null at p = 1/F
                for k in range(F):
                    Hk = (H == k).astype(int)
                    for t in range(2, hist_len + 1, 2):
                        if fires(Hk[:t], 1 / F, eps):
                            any_fire = True
                            break
                    if any_fire:
                        break
                if any_fire:
                    break
            hit += any_fire
        return hit / reps

    eps_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    fp = {e: fp_rate(e) for e in eps_grid}
    eps_ok = min([e for e in eps_grid if fp[e] <= 0.05], default=None)
    pmax = 1 - (1 - 1 / F) ** 2
    detect = {}
    for winfreq in (0.25, 0.30, pmax):
        hits = 0
        for _ in range(400):
            Hk = (rng.random(hist_len) < winfreq).astype(int)
            hits += any(fires(Hk[:t], 1 / F, eps_ok) for t in range(2, hist_len + 1, 2)) if eps_ok else 0
        detect[round(winfreq, 3)] = hits / 400
    return {"history_entries_per_gene": hist_len, "n_for_ln": n, "false_positive_run_wide": fp,
            "eps_for_fp_le_0.05": eps_ok, "max_winner_frequency_at_p_0.2": pmax,
            "power_by_winner_frequency": detect}


def locality():
    rs = np.random.RandomState(0)
    P = np.full((L, F), 1 / F)
    beta = B.eag_prob_for_one_change(L, F)
    e = np.zeros(L, int)
    d_eag = np.array([np.sum(B.child_eag(e, P, beta, rs) != e) for _ in range(20000)])
    Pl = np.full((L, F), 0.05); Pl[:, 0] = 0.8                 # learned PMF agreeing with the reference
    d_eag_l = np.array([np.sum(B.child_eag(e, Pl, beta, rs) != e) for _ in range(20000)])
    return {"eag_model_prob": beta,
            "eag_uniform": {"mean": float(d_eag.mean()), "p0": float(np.mean(d_eag == 0)), "p1": float(np.mean(d_eag == 1)),
                            "p_ge2": float(np.mean(d_eag >= 2))},
            "eag_learned_agreeing": {"mean": float(d_eag_l.mean()), "p0": float(np.mean(d_eag_l == 0))},
            "s2_uniform1": "Hamming exactly 1 by construction (tests/benchmarks/test_stageB.py)"}


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"constants": {"L": L, "F": F, "R": R, "generations": G, "angle": ANGLE,
                         "transfer": {c: B.matched_transfer(ANGLE, B.events_per_generation(c, R), F) for c in CREDITS},
                         "floor": FLOOR, "seeds": len(SEEDS)},
           "rules": sweep(), "sigcga": sigcga_power(), "locality": locality()}
    with open(os.path.join(OUT, "b0.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = ["# Stage B0 — simulation results (generated)", "",
             "| regime | rule | TV/gen (median) | TV first 10 gens | concentration @52 | q90 | p(attractor) @52 | gens to p=0.5 |",
             "|---|---|---|---|---|---|---|---|"]
    for k, v in res["rules"].items():
        if "|" in k and "tv_mean" in v:
            reg, rule = k.split("|")
            lines.append(f"| {reg} | {rule} | {v['tv_mean']:.4f} | {v['tv_first10']:.4f} | {v['concentration']:.3f} | "
                         f"{v['conc_q90']:.3f} | {v['p_attractor']:.3f} | {v['gens_to_p05'] if v['gens_to_p05'] is not None else ''} |")
    lines += ["", "Neutral, attractor renewal sensitivity: " + json.dumps(
        {k: v["concentration"] for k, v in res["rules"].items() if k.startswith("neutral_renew")}),
              "", "sig-cGA power: " + json.dumps(res["sigcga"]), "", "Locality: " + json.dumps(res["locality"])]
    with open(os.path.join(OUT, "b0.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
