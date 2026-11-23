"""Acceptance criteria A1-A7 of the surrogate (NSS_surrogate_validation_plan.md §4), fixed before any F1 label existed."""
import math

import numpy as np
from scipy import stats

THRESHOLDS = {"A1_rho": 0.70, "A1_rho_ci_low": 0.55, "A2_tau": 0.50, "A3_decile_recall": 0.60, "A4_dominance_error": 0.15,
              "A4_front_recovery": 0.60, "A4_epsilon_pts": 1.0, "A5_cov_low": 0.65, "A5_cov_high": 0.95, "A6_mae_over_seed_sd": 1.5,
              "A7_lofo_mean_rho": 0.50, "A7_lofo_min_rho": 0.30, "interval_level": 0.80}
Z80 = 1.2815515655446004


def spearman(a, b):
    return float(stats.spearmanr(a, b)[0])


def bootstrap_rho_ci(y, p, n_boot=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    r = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1 and len(set(p[i])) > 1:
            r.append(spearman(y[i], p[i]))
    lo, hi = np.quantile(r, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def decile_recall(y, p, top=0.10, within=0.20):
    n = len(y)
    kt, kp = max(1, math.ceil(top * n)), max(1, math.ceil(within * n))
    best = set(np.argsort(-np.asarray(y), kind="stable")[:kt])
    pred = set(np.argsort(-np.asarray(p), kind="stable")[:kp])
    return len(best & pred) / len(best)


def dominance_error(acc, pred, flops):
    """Fraction of pairs (a, b) with a dominating b in (error, FLOPs) as measured that the prediction inverts."""
    err, perr = 100.0 - np.asarray(acc), 100.0 - np.asarray(pred)
    f = np.asarray(flops, dtype=float)
    pairs = bad = 0
    for a in range(len(err)):
        for b in range(len(err)):
            if a != b and err[a] <= err[b] and f[a] <= f[b] and (err[a] < err[b] or f[a] < f[b]):
                pairs += 1
                bad += int(perr[a] > perr[b])          # FLOPs are exact, so only an inverted predicted error breaks the dominance
    return (bad / pairs) if pairs else 0.0, pairs


def front(err, flops):
    err, f = np.asarray(err, dtype=float), np.asarray(flops, dtype=float)
    return [i for i in range(len(err)) if not any(j != i and err[j] <= err[i] and f[j] <= f[i] and (err[j] < err[i] or f[j] < f[i]) for j in range(len(err)))]


def front_recovery(acc, pred, flops, eps_pts=1.0):
    """Share of the measured front that lies inside the epsilon-widened predicted front (plan A4)."""
    err, perr, f = 100.0 - np.asarray(acc), 100.0 - np.asarray(pred), np.asarray(flops, dtype=float)
    measured = front(err, f)
    widened = [i for i in range(len(perr)) if not any(j != i and perr[j] + eps_pts < perr[i] and f[j] <= f[i] for j in range(len(perr)))]
    return (len(set(measured) & set(widened)) / len(measured)) if measured else 1.0, len(measured), len(widened)


def evaluate(y, p, lo, hi, flops, seed_sd, level=0.80):
    """All criteria except A7 (which needs refits) on a held-out set. Accuracies in percent."""
    y, p, lo, hi = map(lambda v: np.asarray(v, dtype=float), (y, p, lo, hi))
    T = THRESHOLDS
    rho = spearman(y, p)
    ci = bootstrap_rho_ci(y, p)
    tau = float(stats.kendalltau(y, p)[0])
    rec = decile_recall(y, p)
    dom, npairs = dominance_error(y, p, flops)
    fr, nfront, nwide = front_recovery(y, p, flops, T["A4_epsilon_pts"])
    cov = float(np.mean((y >= lo) & (y <= hi)))
    mae = float(np.mean(np.abs(y - p)))
    res = {"n": int(len(y)), "A1": {"rho": rho, "ci95": ci, "pass": bool(rho >= T["A1_rho"] and ci[0] >= T["A1_rho_ci_low"])},
           "A2": {"tau": tau, "pass": bool(tau >= T["A2_tau"])},
           "A3": {"recall": rec, "pass": bool(rec >= T["A3_decile_recall"])},
           "A4": {"dominance_error": dom, "pairs": npairs, "front_recovery": fr, "front_size": nfront, "widened_front_size": nwide,
                  "pass": bool(dom <= T["A4_dominance_error"] and fr >= T["A4_front_recovery"])},
           "A5": {"coverage": cov, "level": level, "pass": bool(T["A5_cov_low"] <= cov <= T["A5_cov_high"])},
           "A6": {"mae": mae, "limit": T["A6_mae_over_seed_sd"] * seed_sd, "seed_sd": seed_sd, "pass": bool(mae <= T["A6_mae_over_seed_sd"] * seed_sd)}}
    return res


def lofo_verdict(rhos):
    vals = list(rhos.values())
    mean, mn = float(np.mean(vals)), float(np.min(vals))
    return {"per_family": rhos, "mean": mean, "min": mn, "pass": bool(mean >= THRESHOLDS["A7_lofo_mean_rho"] and mn >= THRESHOLDS["A7_lofo_min_rho"])}
