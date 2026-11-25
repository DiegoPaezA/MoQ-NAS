"""Acceptance criteria A1-A7 of the surrogate (NSS_surrogate_validation_plan.md §4), fixed before any F1 label existed; at the end, the version-2 criteria of
NSS_surrogate_validation_plan_v2.md (F2 labels)."""
import json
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


def dominance_error(acc, pred, flops, min_gap=0.0):
    """Fraction of pairs (a, b) with a dominating b in (error, FLOPs) as measured that the prediction inverts. With
    ``min_gap`` > 0 only the pairs whose measured accuracies differ by at least ``min_gap`` points count (plan v2, A4')."""
    err, perr = 100.0 - np.asarray(acc), 100.0 - np.asarray(pred)
    f = np.asarray(flops, dtype=float)
    pairs = bad = 0
    for a in range(len(err)):
        for b in range(len(err)):
            if a != b and err[a] <= err[b] and f[a] <= f[b] and (err[a] < err[b] or f[a] < f[b]):
                if min_gap > 0 and err[b] - err[a] < min_gap - 1e-9:
                    continue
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


# --------------------------------------------------------------------------- version 2 (F2 labels)
# NSS_surrogate_validation_plan_v2.md: criteria relative to the label noise of the target fidelity. The noise references are
# always computed from a noise file (``load_noise_reference``); no sigma is written in code. Version 1 above is unchanged.
THRESHOLDS_V2 = {"A1_rho": 0.80, "A1_rho_over_seed_rho": 0.95, "A1_rho_ci_low": 0.70, "A2_tau": 0.50, "A3_decile_recall": 0.60,
                 "A4_gap_sigmas": 2.0, "A4_dominance_floor": 0.05, "A4_dominance_over_seed": 1.5, "A4_front_recovery": 0.60,
                 "A4_epsilon_pts": 1.0, "A5_cov_low": 0.65, "A5_cov_high": 0.95, "A6_mae_over_sigma": 1.5,
                 "A8_rho": 0.70, "A8_rho_over_f2_rho": 0.90, "A9_tau": 0.80, "interval_level": 0.80}


def noise_reference(rows, gap_sigmas=THRESHOLDS_V2["A4_gap_sigmas"]):
    """Seed-to-seed references from repeated trainings. ``rows``: dicts with flops and acc (one value per seed, >= 2 seeds,
    percent). sigma: root of the mean per-architecture variance (ddof 1). rho / mae: mean over the seed pairs. Dominance
    error: mean over the ORDERED seed pairs (seed i defines the dominating pairs and their gap, seed j predicts)."""
    A = np.array([r["acc"] for r in rows], dtype=float)
    if A.ndim != 2 or A.shape[0] < 3 or A.shape[1] < 2:
        raise ValueError("noise rows need >= 3 architectures with the same number (>= 2) of seeds")
    f = np.array([r["flops"] for r in rows], dtype=float)
    sigma = float(np.sqrt(A.var(axis=1, ddof=1).mean()))
    gap = gap_sigmas * sigma
    k = A.shape[1]
    unordered = [(i, j) for i in range(k) for j in range(i + 1, k)]
    ordered = [(i, j) for i in range(k) for j in range(k) if i != j]
    gapped = [dominance_error(A[:, i], A[:, j], f, min_gap=gap) for i, j in ordered]
    if any(n == 0 for _, n in gapped):
        raise ValueError(f"no dominating pair with a gap >= {gap:.3f} points for some seed: the A4' reference is undefined")
    return {"n_arch": int(A.shape[0]), "n_seeds": int(k), "sigma": sigma,
            "rho": float(np.mean([spearman(A[:, i], A[:, j]) for i, j in unordered])),
            "mae": float(np.mean([np.abs(A[:, i] - A[:, j]).mean() for i, j in unordered])),
            "gap_sigmas": float(gap_sigmas), "min_gap": gap,
            "dominance_error": float(np.mean([e for e, _ in gapped])), "dominance_pairs": [n for _, n in gapped],
            "dominance_error_all_pairs": float(np.mean([dominance_error(A[:, i], A[:, j], f)[0] for i, j in ordered]))}


def load_noise_reference(path, gap_sigmas=THRESHOLDS_V2["A4_gap_sigmas"]):
    with open(path) as fh:
        return noise_reference(json.load(fh)["rows"], gap_sigmas)


def perfect_predictor_floors(truth, flops, sigma, min_gap, n_rep=200, seed=0):
    """MAE and dominance errors of a predictor that knows the true accuracy, when the labels carry gaussian noise ``sigma``."""
    truth, rng = np.asarray(truth, dtype=float), np.random.default_rng(seed)
    mae, dom, dom_gap = [], [], []
    for _ in range(n_rep):
        meas = truth + rng.normal(0, sigma, len(truth))
        mae.append(np.abs(meas - truth).mean())
        dom.append(dominance_error(meas, truth, flops)[0])
        e, n = dominance_error(meas, truth, flops, min_gap=min_gap)
        if n:
            dom_gap.append(e)
    return {"mae": float(np.mean(mae)), "dominance_error_all_pairs": float(np.mean(dom)),
            "dominance_error": float(np.mean(dom_gap)) if dom_gap else None}


def a1_v2(y, p, ref, thresholds=THRESHOLDS_V2):
    rho, ci = spearman(y, p), bootstrap_rho_ci(y, p)
    limit = max(thresholds["A1_rho"], thresholds["A1_rho_over_seed_rho"] * ref["rho"])
    return {"rho": rho, "ci95": ci, "limit": limit, "seed_rho": ref["rho"],
            "pass": bool(rho >= limit and ci[0] >= thresholds["A1_rho_ci_low"])}


def a4_v2(y, p, flops, ref, thresholds=THRESHOLDS_V2):
    dom, pairs = dominance_error(y, p, flops, min_gap=ref["min_gap"])
    limit = max(thresholds["A4_dominance_floor"], thresholds["A4_dominance_over_seed"] * ref["dominance_error"])
    fr, nfront, nwide = front_recovery(y, p, flops, thresholds["A4_epsilon_pts"])
    return {"dominance_error": dom, "pairs": pairs, "min_gap": ref["min_gap"], "limit": limit,
            "seed_dominance_error": ref["dominance_error"], "dominance_error_all_pairs": dominance_error(y, p, flops)[0],
            "front_recovery": fr, "front_size": nfront, "widened_front_size": nwide,
            "pass": bool(pairs > 0 and dom <= limit and fr >= thresholds["A4_front_recovery"])}


def a6_v2(y, p, ref, thresholds=THRESHOLDS_V2):
    mae = float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))
    limit = thresholds["A6_mae_over_sigma"] * ref["sigma"]
    return {"mae": mae, "limit": limit, "sigma": ref["sigma"], "pass": bool(mae <= limit)}


def a8_validity(pred, f2, f3, thresholds=THRESHOLDS_V2):
    """pred: surrogate (F2) predictions; f2: measured F2; f3: measured F3, same architectures, none of them used to fit."""
    rho, rho_f2 = spearman(pred, f3), spearman(f2, f3)
    limit = max(thresholds["A8_rho"], thresholds["A8_rho_over_f2_rho"] * rho_f2)
    return {"n": int(len(f3)), "rho": rho, "ci95": bootstrap_rho_ci(f3, pred), "rho_f2_f3": rho_f2, "limit": limit,
            "pass": bool(rho >= limit)}


def a9_ranking_robustness(hv_a, hv_b, thresholds=THRESHOLDS_V2):
    """hv_a, hv_b: {arm: [hypervolume per seed]} of the same arms on two surrogates fitted on different bootstrap resamples.
    Arms are ranked by median hypervolume; Kendall tau-b between the two rankings."""
    if set(hv_a) != set(hv_b) or len(hv_a) < 3:
        raise ValueError("A9 needs the same arms (at least 3) under both surrogates")
    arms = sorted(hv_a)
    a = [float(np.median(hv_a[k])) for k in arms]
    b = [float(np.median(hv_b[k])) for k in arms]
    tau = float(stats.kendalltau(a, b)[0])
    return {"arms": arms, "median_hv_a": a, "median_hv_b": b, "tau": tau, "pass": bool(tau >= thresholds["A9_tau"])}


def evaluate_v2(y, p, lo, hi, flops, ref, thresholds=THRESHOLDS_V2):
    """A1'-A6' on the held-out test (A7: ``lofo_verdict``; A8, A9: their own functions). Accuracies in percent."""
    y, p, lo, hi = map(lambda v: np.asarray(v, dtype=float), (y, p, lo, hi))
    tau = float(stats.kendalltau(y, p)[0])
    rec = decile_recall(y, p)
    cov = float(np.mean((y >= lo) & (y <= hi)))
    return {"n": int(len(y)), "A1": a1_v2(y, p, ref, thresholds),
            "A2": {"tau": tau, "pass": bool(tau >= thresholds["A2_tau"])},
            "A3": {"recall": rec, "pass": bool(rec >= thresholds["A3_decile_recall"])},
            "A4": a4_v2(y, p, flops, ref, thresholds),
            "A5": {"coverage": cov, "level": thresholds["interval_level"],
                   "pass": bool(thresholds["A5_cov_low"] <= cov <= thresholds["A5_cov_high"])},
            "A6": a6_v2(y, p, ref, thresholds)}
