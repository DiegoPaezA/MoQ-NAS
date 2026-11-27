"""Analysis of the verification of the finalists of the exploratory search (campaign n6_verify_f3_c10), validation split only.
Rules: docs/benchmark_factory/NSS_proxy_pilot_analysis_rules.md. Descriptive; no test between arms and no winner.

    python scripts/factory/nss_n6_verify_analysis.py --check    # integrity and progress; reads no accuracy
    python scripts/factory/nss_n6_verify_analysis.py            # full analysis; only with the 80 + 64 jobs completed

Writes data/benchmarks/analysis/nss_proxy_pilot/verification.json; nothing is overwritten.
"""
import argparse
import glob
import json
import os
from itertools import combinations

import numpy as np
from _common import ROOT
from nss_n5_f2_noise_analysis import percent
from scipy import stats

from benchmark_factory.surrogate import criteria as C
from benchmarks.native_surrogate import hv

CAMPAIGN = "n6_verify_f3_c10"
CAMPAIGN_F2 = "n6_verify_f2_c10"
F2_NOISE = os.path.join(ROOT, "data", "factory", "analysis", "n5_label_noise_f2_c10.json")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "nss_proxy_pilot")
EXPECTED = {"fidelity_id": "F3", "gpu": "NVIDIA A30", "precision": "bf16", "epochs": 200,
            "code_sha": "b5c7761dec74eecca9f61f14d87a1d74b88cd86a"}
EXPECTED_F2 = {**EXPECTED, "fidelity_id": "F2", "epochs": 50}
GAP_SIGMAS = 2.0
MIN_DOMINANCE_PAIRS = 10
F2_TO_F3_SHIFT = 0.92          # points; mean F3 - F2 of the 30 calibration architectures (RTX 4090, N5_F2.md)
NOISE_REPS, NOISE_SEED = 2000, 3114


def load_results(directory):
    """{job_id: [completed results]} of results/<job>/<attempt>/result.json."""
    out = {}
    for f in sorted(glob.glob(os.path.join(directory, "results", "*", "*", "result.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if r["status"] == "completed":
            out.setdefault(r["job_id"], []).append(r)
    return out


def check(matrix, results, expected=EXPECTED):
    """(missing job ids, problems). Looks at identity and provenance only, never at a metric."""
    missing, problems = [], []
    for j in matrix["jobs"]:
        found = results.get(j["job_id"], [])
        if not found:
            missing.append(j["job_id"])
            continue
        if len(found) > 1:
            problems.append(f"{j['job_id']}: {len(found)} completed attempts")
        r = found[0]
        c, env = r["contract"], r["env"]
        got = {"arch_id": c["arch_id"], "training_seed": c["training_seed"], "split_id": c["split_id"],
               "protocol_id": c["protocol_id"], "fidelity_id": c["fidelity_id"], "gpu": env["gpu"],
               "precision": env["precision"], "code_sha": env["code_sha"], "code_dirty": env["code_dirty"],
               "epochs": r["metrics"]["selected_epoch"]}
        want = {**expected, "arch_id": j["arch_id"], "training_seed": j["training_seed"], "split_id": matrix["split_id"],
                "protocol_id": matrix["protocol_id"], "code_dirty": False}
        problems += [f"{j['job_id']}: {k} is {got[k]!r}, expected {v!r}" for k, v in want.items() if got[k] != v]
    # both campaigns share the results directory of the server: another fidelity is the other campaign, not a problem
    problems += [f"result {k} is not in the matrix" for k in sorted(set(results) - {j["job_id"] for j in matrix["jobs"]})
                 if results[k][0]["contract"]["fidelity_id"] == expected["fidelity_id"]]
    return missing, problems


def seed_noise(by_arch, seeds):
    """Pooled between-seed sd (ddof 1) of the block C architectures, all with the same ``seeds``."""
    A = np.array([[by_arch[a][s] for s in seeds] for a in sorted(by_arch)], dtype=float)
    return {"n_arch": int(A.shape[0]), "n_seeds": int(A.shape[1]), "sigma": float(np.sqrt(A.var(axis=1, ddof=1).mean())),
            "sd_per_arch": {a: float(v) for a, v in zip(sorted(by_arch), A.std(axis=1, ddof=1))}}


def order_inversions(y, p, min_gap):
    """(fraction, pairs): unordered pairs whose measured accuracies differ by >= ``min_gap`` and that the prediction does
    not order the same way (a predicted tie counts as an inversion)."""
    pairs = bad = 0
    for a, b in combinations(range(len(y)), 2):
        if abs(y[a] - y[b]) >= min_gap and y[a] != y[b]:
            pairs += 1
            bad += int((y[a] - y[b]) * (p[a] - p[b]) <= 0)
    return (bad / pairs if pairs else None), pairs


def agreement(rows, sigma, truth="f3", pred="predicted", shift=F2_TO_F3_SHIFT):
    """``pred`` against the measured ``truth`` accuracy, in percent; ``sigma`` is the seed noise of ``truth``. ``shift``:
    the prior level difference truth - pred, for the second MAE (None: same level expected, not reported)."""
    y = np.array([r[truth] for r in rows])
    p = np.array([r[pred] for r in rows])
    flops = [r["flops"] for r in rows]
    gap = GAP_SIGMAS * sigma
    inv, pairs = order_inversions(y, p, gap)
    dom, dpairs = C.dominance_error(y, p, flops, min_gap=gap)
    d = p - y
    out = {"n": len(rows), "spearman": C.spearman(y, p), "spearman_ci95": C.bootstrap_rho_ci(y, p),
           "kendall": float(stats.kendalltau(y, p)[0]), "bias": float(d.mean()), "mae": float(np.abs(d).mean()),
           "sd_of_difference": float(d.std(ddof=1)), "order_inversion": inv, "order_pairs": pairs,
           "dominance_error": dom if dpairs >= MIN_DOMINANCE_PAIRS else None, "dominance_pairs": dpairs}
    if shift is not None:
        out["mae_after_prior_shift"] = float(np.abs(d + shift).mean())
    return out


def arm_hv(members, rows, accuracy, ref):
    """{arm: hypervolume} of each arm's finalists with ``accuracy`` {arch_id: percent}."""
    return {arm: hv([1.0 - accuracy[a] / 100.0 for a in ids], [rows[a]["flops"] / 1e6 for a in ids], ref)
            for arm, ids in members.items()}


def hv_reading(members, rows, ref, sigma, reps=NOISE_REPS, seed=NOISE_SEED):
    arms = sorted(members)
    predicted = arm_hv(members, rows, {a: r["predicted"] for a, r in rows.items()}, ref)
    verified = arm_hv(members, rows, {a: r["f3"] for a, r in rows.items()}, ref)
    ids = sorted({a for m in members.values() for a in m})
    base = np.array([rows[a]["f3"] for a in ids])
    rng = np.random.default_rng(seed)
    sim = []
    for _ in range(reps):          # one draw per architecture: a finalist shared by two arms moves the same for both
        acc = dict(zip(ids, base + rng.normal(0.0, sigma, len(ids))))
        h = arm_hv(members, rows, acc, ref)
        sim.append([h[a] for a in arms])
    sim = np.array(sim)
    pairs = {}
    for i, j in combinations(range(len(arms)), 2):
        share = float(np.mean(sim[:, i] > sim[:, j]) + 0.5 * np.mean(sim[:, i] == sim[:, j]))
        pairs[f"{arms[i]}>{arms[j]}"] = {"share": share, "stable_under_noise": bool(share >= 0.975 or share <= 0.025)}
    return {"predicted": predicted, "verified": verified,
            "kendall_tau_b": float(stats.kendalltau([predicted[a] for a in arms], [verified[a] for a in arms])[0]),
            "under_noise": {a: {"q025": float(np.quantile(sim[:, i], 0.025)), "median": float(np.median(sim[:, i])),
                                "q975": float(np.quantile(sim[:, i], 0.975)),
                                "share_first": float(np.mean(sim[:, i] >= sim.max(axis=1)))} for i, a in enumerate(arms)},
            "pairs_under_noise": pairs,
            "points_below_ideal_error": sum(1.0 - rows[a]["f3"] / 100.0 < ref["ideal"][0] for a in ids),
            "points_total": len(ids)}


def dominating(discarded, finalists, margin):
    """[{discarded, finalist}]: measured F3 domination; with ``margin`` > 0 the accuracy advantage must reach it."""
    out = []
    for b in discarded:
        for f in finalists:
            gain, saving = b["f3"] - f["f3"], f["flops"] - b["flops"]
            wins = gain >= margin if margin > 0 else gain >= 0 and (gain > 0 or saving > 0)
            if saving >= 0 and wins:
                out.append({"discarded": b["arch_id"], "finalist": f["arch_id"]})
    return out


def require_complete(matrix, results, expected):
    missing, problems = check(matrix, results, expected)
    if missing or problems:
        raise ValueError(f"{matrix['campaign']}: {len(missing)} jobs without result; problems: {problems[:5]}")


def analyse(matrix, results, matrix_f2, results_f2, finals, ref, sigma_f2, expected=EXPECTED, expected_f2=EXPECTED_F2):
    """``sigma_f2``: seed noise of F2 in points, measured before (``F2_NOISE``)."""
    require_complete(matrix, results, expected)
    require_complete(matrix_f2, results_f2, expected_f2)
    f2 = {j["arch_id"]: percent(results_f2[j["job_id"]][0]["metrics"]["val_accuracy"]) for j in matrix_f2["jobs"]}
    f3 = {}
    for j in matrix["jobs"]:
        f3.setdefault(j["arch_id"], {})[j["training_seed"]] = percent(results[j["job_id"]][0]["metrics"]["val_accuracy"])
    rows = {r["arch_id"]: {"arch_id": r["arch_id"], "predicted": 100.0 * (1.0 - r["predicted_error"]), "f3": f3[r["arch_id"]][1],
                           "f2": f2[r["arch_id"]], "flops": r["flops"], "used_to_fit": r["used_to_fit"]}
            for r in finals["A"] + finals["B"]}
    seeds = [1] + [int(s) for s in finals["C"]["training_seeds"]]
    noise = seed_noise({a: f3[a] for a in finals["C"]["arch_ids"]}, seeds)
    sigma = noise["sigma"]
    a_rows = [rows[r["arch_id"]] for r in finals["A"]]
    b_rows = [rows[r["arch_id"]] for r in finals["B"]]
    unseen = lambda part: [r for r in part if not r["used_to_fit"]]
    members = {}
    for r in finals["A"]:
        for x in r["arms"]:
            members.setdefault(x["arm"], []).append(r["arch_id"])
    overall = agreement(unseen(a_rows), sigma)["bias"]
    bias = {}
    for arm, ids in sorted(members.items()):
        part = unseen([rows[a] for a in ids])
        mean = float(np.mean([r["predicted"] - r["f3"] for r in part]))
        bias[arm] = {"n": len(part), "bias": mean, "excess_over_all_finalists": mean - overall}
    sets = {"finalists": unseen(a_rows), "discarded": unseen(b_rows), "finalists_and_discarded": unseen(a_rows + b_rows)}
    return {"values_are": "F2 and F3 validation accuracy (percent), A30; predictions are of F2",
            "campaigns": [matrix["campaign"], matrix_f2["campaign"]], "noise": noise, "sigma_f2_prior": sigma_f2,
            "Q1_predicted_vs_f3": {k: agreement(v, sigma) for k, v in sets.items()},
            "Q2_predicted_vs_f2": {k: agreement(v, sigma_f2, truth="f2", shift=None) for k, v in sets.items()},
            "Q2_f2_vs_f3": {k: agreement(v, sigma, pred="f2") for k, v in sets.items()},
            "Q3_hypervolume": hv_reading(members, rows, ref, sigma),
            "Q4_bias_per_arm": bias,
            "Q5_discarded_dominating_finalists": {"any_advantage": dominating(b_rows, a_rows, 0.0),
                                                  "advantage_over_gap": dominating(b_rows, a_rows, GAP_SIGMAS * sigma)},
            "rows": [{**rows[a], "f3_seeds": {str(s): v for s, v in sorted(f3[a].items())}} for a in sorted(rows)]}


def main():
    queue = os.path.join(ROOT, "data", "factory", "queue")
    server = os.path.join(ROOT, "data", "factory", "server")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(server, CAMPAIGN))
    ap.add_argument("--results-f2", default=os.path.join(server, CAMPAIGN_F2))
    ap.add_argument("--out", default=os.path.join(OUT, "verification.json"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    parts, bad, incomplete = [], 0, 0
    for campaign, directory, expected in ((CAMPAIGN, a.results, EXPECTED), (CAMPAIGN_F2, a.results_f2, EXPECTED_F2)):
        with open(os.path.join(queue, f"{campaign}_matrix.json")) as fh:
            matrix = json.load(fh)
        results = load_results(directory)
        missing, problems = check(matrix, results, expected)
        print(f"{campaign}: {len(matrix['jobs']) - len(missing)} of {len(matrix['jobs'])} completed; {len(problems)} problems")
        for x in problems:
            print(" ", x)
        parts += [matrix, results]
        bad, incomplete = bad + len(problems), incomplete + len(missing)
    if a.check:
        raise SystemExit(1 if bad else 0)
    if bad or incomplete:
        raise SystemExit("no analysis: it needs every job completed and no problem (rules, section 2)")
    if os.path.exists(a.out):
        raise SystemExit("output exists, not overwritten: " + a.out)
    with open(os.path.join(OUT, "finalists.json")) as fh:
        finals = json.load(fh)
    with open(os.path.join(OUT, "hv_reference.json")) as fh:
        ref = json.load(fh)
    out = analyse(*parts, finals, ref, C.load_noise_reference(F2_NOISE)["sigma"])
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
