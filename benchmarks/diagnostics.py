"""Diagnostics of one benchmark run, computed only from its saved artefacts.

Inputs: ``run_meta.json``, ``eval_trace.npz``, ``pareto_history.pkl`` and, for
MOQNAS, ``data_QNAS.pkl`` (PMF per generation). The exact front comes from
the table, which the search never reads for that purpose.

Front quality is measured on two sets, kept apart on purpose:
- ``trace``: non-dominated set of every evaluated architecture (main indicator);
- ``archive``: the algorithm's retained archive at the last generation.
Indicator definitions and the per-instance reference: ``benchmarks.indicators``.
"""
import json
import os
import pickle

import numpy as np

from . import indicators as I
from .pareto_tools import nondominated_mask, to_min

# Fixed request counts at which the front of everything evaluated so far is
# also measured (roadmap v1.1, stage 2): HV/HV* saturates near the end of B.
CHECKPOINTS = (100, 250, 500, 1000, 2000)
# Early HV-AUC (stage 3): HV-AUC of the first c requests, i.e. the mean of HV/HV*
# after t_k = round(k c / 50) requests, k = 1..50 (same definition as the full
# HV-AUC, ``indicators.anytime_hv``, on the prefix of length c).
EARLY_AUC = (250, 500, 1000)
# Quality against the number of *distinct* architectures evaluated (stage 3):
# HV/HV* and IGD+ of the first u distinct architectures, in order of first evaluation.
UNIQUE_CHECKPOINTS = (250, 500)


def region_directions(M: int) -> np.ndarray:
    """Fixed partition of the objective space used to describe where the found
    front points lie, independent of any MoQ-NAS geometry: the M axes, the edge
    midpoints and (M >= 3) the centroid."""
    eye = np.eye(M)
    dirs = [eye[m] for m in range(M)] + [(eye[a] + eye[b]) / 2 for a in range(M) for b in range(a + 1, M)]
    if M >= 3:
        dirs.append(np.full(M, 1.0 / M))
    return np.array(dirs)


def front_regions(ref) -> np.ndarray:
    """Region of every exact-front point: largest cosine between its
    maximisation-form normalised objectives g = 1 - (f - ideal)/(nadir - ideal)
    and the region directions (ties: first region)."""
    g = 1.0 - I.normalize(np.asarray(ref["front"], float), ref)
    R = region_directions(ref["num_objectives"])
    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    return np.argmax(gn @ Rn.T, axis=1)


def region_recall(found_rows, ref) -> dict:
    reg = front_regions(ref)
    n = np.bincount(reg, minlength=len(region_directions(ref["num_objectives"])))
    hit = np.isin(np.asarray(ref["rows"]), np.asarray(list(found_rows), dtype=int))
    k = np.bincount(reg[hit], minlength=len(n))
    rec = np.array([k[r] / n[r] for r in range(len(n)) if n[r] > 0])
    return {"region_front_sizes": n.tolist(), "region_found": k.tolist(),
            "region_recall_min": float(rec.min()), "region_recall_mean": float(rec.mean()),
            "regions_uncovered": int(np.sum((n > 0) & (k == 0)))}


# ---------------------------------------------------------------- PMF ------

def normalized_entropy(P: np.ndarray) -> float:
    """Mean entropy of the per-gene PMFs, divided by log(F). P: (..., F)."""
    P = np.clip(np.asarray(P, dtype=float), 1e-12, 1.0)
    H = -(P * np.log(P)).sum(axis=-1)
    return float(H.mean() / np.log(P.shape[-1]))


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (p + q)
    kl = lambda a, b: float((a * np.log(a / b)).sum())   # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mean_pairwise_jsd(P: np.ndarray) -> float:
    """Mean over genes and pairs of quantum individuals of the JSD (nats). P: (Nq, L, F)."""
    Nq, L, _ = P.shape
    vals = [jsd(P[a, j], P[b, j]) for a in range(Nq) for b in range(a + 1, Nq) for j in range(L)]
    return float(np.mean(vals)) if vals else 0.0


def extreme_direction_gap(P: np.ndarray, ref_dirs, ind_to_dir) -> float:
    """Mean total-variation distance between the PMFs of the individuals assigned
    to the extreme directions (one objective each), averaged over genes and over
    every pair of objectives. With M = 2 there is a single pair. NaN if some
    objective has no individual on its axis."""
    ref_dirs = np.asarray(ref_dirs, dtype=float)
    M = ref_dirs.shape[1]
    ext = [int(np.argmax(ref_dirs[:, m])) for m in range(M)]
    if any(ref_dirs[e, m] < 1 - 1e-9 for m, e in enumerate(ext)):
        return float("nan")
    owners = [[i for i, d in enumerate(ind_to_dir) if d == e] for e in ext]
    if not all(owners):
        return float("nan")
    tv = [0.5 * np.abs(P[owners[a][0]] - P[owners[b][0]]).sum(axis=-1).mean()
          for a in range(M) for b in range(a + 1, M)]
    return float(np.mean(tv))


# ------------------------------------------------------------ fronts -------

def reference_front(table, objective_columns, senses):
    """Per-instance reference (exact front, ideal, nadir, HV*); see ``indicators``."""
    return I.build_reference(table, objective_columns, senses)


def front_quality(F_min: np.ndarray, rows, ref) -> dict:
    """HV/HV*, IGD+ and exact-front recall of a set of evaluated solutions."""
    F_min = np.asarray(F_min, dtype=float).reshape(-1, ref["num_objectives"])
    nd = nondominated_mask(F_min)
    return {
        "hv_ratio": I.hv_ratio(F_min, ref),
        "igd_plus": I.igd_plus_to_front(F_min, ref),
        "exact_front_found": I.exact_front_found(rows, F_min, ref),
        "exact_front_size": len(ref["rows"]),
        "nd_points": int(len(np.unique(F_min[nd], axis=0))) if len(F_min) else 0,
    }


# ------------------------------------------------------------ one run ------

def diagnose_run(run_dir: str, table, ref=None) -> dict:
    with open(os.path.join(run_dir, "run_meta.json")) as f:
        meta = json.load(f)
    with np.load(os.path.join(run_dir, "eval_trace.npz")) as d:
        trace = {k: d[k] for k in d.files}
    senses = [str(s) for s in trace["objective_senses"]]
    cols = [o["column"] for o in meta["protocol"]["objectives"]]
    if ref is None:
        ref = reference_front(table, cols, senses)
    # neutral-objective runs: judge the evaluated architectures by their true values
    true_F = to_min(np.column_stack([table.column(c)[trace["row"]] for c in cols]), senses)

    rows = trace["row"]
    out = {
        "variant": meta["variant"]["name"] + ("__neutral" if meta.get("neutral_objectives") else ""),
        "seed": meta["seed"],
        "evaluations": int(len(rows)),
        "unique_architectures": int(len(np.unique(rows))),
        "repetition_rate": float(1 - len(np.unique(rows)) / max(1, len(rows))),
    }
    out.update({f"trace_{k}": v for k, v in front_quality(true_F, rows, ref).items()})
    # anytime: rows of the trace are in request order (generation, position)
    order = np.lexsort((trace["position"], trace["generation"]))
    t, curve = I.anytime_hv(true_F[order], ref)
    out["trace_hv_auc"] = float(curve.mean())
    out["anytime_requests"] = t.tolist()
    out["anytime_hv_ratio"] = curve.tolist()
    out["indicator_version"] = I.INDICATOR_VERSION
    F_ord, rows_ord = true_F[order], rows[order]
    for c in CHECKPOINTS:
        if c <= len(F_ord):
            out[f"hv_at_{c}"] = I.hv_ratio(F_ord[:c], ref)
            out[f"igdp_at_{c}"] = I.igd_plus_to_front(F_ord[:c], ref)
            out[f"front_at_{c}"] = I.exact_front_found(rows_ord[:c], F_ord[:c], ref)
    for c in EARLY_AUC:
        if c <= len(F_ord):
            out[f"hv_auc_{c}"] = I.hv_auc(F_ord[:c], ref, budget=c)
    _, first = np.unique(rows_ord, return_index=True)
    first = np.sort(first)                         # request index of each distinct architecture
    for u in UNIQUE_CHECKPOINTS:
        if u <= len(first):
            F_u = F_ord[first[:u]]
            out[f"hv_at_unique_{u}"] = I.hv_ratio(F_u, ref)
            out[f"igdp_at_unique_{u}"] = I.igd_plus_to_front(F_u, ref)
            out[f"requests_to_unique_{u}"] = int(first[u - 1] + 1)
    tu, cu = I.anytime_hv(F_ord[first], ref)
    out["anytime_unique"] = tu.tolist()
    out["anytime_unique_hv_ratio"] = cu.tolist()
    if ref["num_objectives"] >= 2:
        out.update(region_recall(rows, ref))

    archive = meta.get("final_archive")
    if archive:
        ids = [f"{g}_{p}" for g, p in zip(trace["generation"], trace["position"])]
        pos = {i: k for k, i in enumerate(ids)}
        arows = np.array([rows[pos[i]] for i in archive["ids"]], dtype=int)
        aF = true_F[[pos[i] for i in archive["ids"]]]
        out.update({f"archive_{k}": v for k, v in front_quality(aF, arows, ref).items()})
        out["archive_size"] = len(archive["ids"])
        out["archive_unique_genotypes"] = int(len(np.unique(arows)))
        out["archive_mean_generation_of_origin"] = float(np.mean([int(i.split("_")[0]) for i in archive["ids"]]))
        nd_trace = set(int(r) for r in rows[nondominated_mask(true_F)])
        out["archive_recall_of_trace_front"] = len(set(arows.tolist()) & nd_trace) / max(1, len(nd_trace))
        out["archive_dominated_members"] = int((~nondominated_mask(np.vstack([true_F, aF]))[len(true_F):]).sum())

    data_path = os.path.join(run_dir, "data_QNAS.pkl")
    if os.path.exists(data_path):
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        P = np.asarray(data[max(data)]["net_probs"])
        eff = meta["effective_parameters"]
        out["pmf_entropy_final"] = normalized_entropy(P)
        out["pmf_jsd_between_individuals"] = mean_pairwise_jsd(P)
        out["pmf_extreme_direction_gap"] = extreme_direction_gap(
            P, eff["reference_directions"], eff["individual_to_direction"])
        out["pmf_entropy_by_generation"] = [normalized_entropy(np.asarray(data[g]["net_probs"])) for g in sorted(data)]
        gens = sorted(data)
        out["pmf_generations_changed"] = int(sum(
            not np.array_equal(np.asarray(data[a]["net_probs"]), np.asarray(data[b]["net_probs"]))
            for a, b in zip(gens, gens[1:])))

    log_path = os.path.join(run_dir, "direction_log.json")
    if os.path.exists(log_path):
        with open(log_path) as f:
            summ = json.load(f)["summary"]
        for k in ("elite_jaccard_mean", "elite_identical_pair_share", "masked_pool_share", "distinct_donor_share"):
            if k in summ:
                out[k] = summ[k]
        out["direction_log_errors"] = len(summ.get("errors", []))
    return out


# ------------------------------------------------------------ statistics ---

def a12(x, y) -> float:
    """Vargha-Delaney A12: P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return float(gt + 0.5 * eq)


def bootstrap_ci_median_diff(x, y, n=5000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = [np.median(rng.choice(x, len(x))) - np.median(rng.choice(y, len(y))) for _ in range(n)]
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj
