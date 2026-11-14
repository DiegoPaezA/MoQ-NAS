"""Quality indicators with a common reference per problem instance.

An *instance* is a protocol: table + objective columns. Its reference is
computed offline from the whole table and stored once
(``data/benchmarks/references/<protocol>.json``), so every run of every
algorithm is measured against the same front, normalisation and reference
point. The search never reads it.

Conventions (``INDICATOR_VERSION``):
- every objective in minimisation form (maximised columns are negated);
- normalisation by the ideal and nadir of the **exact** front:
  ``(f - ideal) / (nadir - ideal)`` (span 1 for a constant objective);
- hypervolume with reference point ``1.1`` in every normalised objective,
  reported as ``HV / HV*`` (``HV*`` = hypervolume of the exact front);
  points that do not dominate the reference point contribute nothing;
- IGD+ of the normalised non-dominated set against the normalised exact front;
- anytime curve: ``HV/HV*`` of all architectures evaluated up to request
  ``t_k = round(k * B / K)``, ``k = 1..K`` (``K = 50`` by default);
  ``HV-AUC = mean_k HV/HV*(t_k)`` (normalised area under the curve, in [0, 1]).
Missing values (NaN) are an error: they are never dropped silently.
"""
import json
import os

import numpy as np

from .pareto_tools import hypervolume, igd_plus, nondominated_mask, to_min

INDICATOR_VERSION = "1"
REF_POINT = 1.1
ANYTIME_POINTS = 50


# ------------------------------------------------------------ reference ----

def build_reference(table, objective_columns, senses, protocol_name=None) -> dict:
    """Exact front of the instance and everything the indicators need."""
    if len(objective_columns) != len(senses):
        raise ValueError("one sense per objective column is required")
    F = to_min(np.column_stack([table.column(c) for c in objective_columns]), senses)
    bad = ~np.all(np.isfinite(F), axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} table rows have missing values in {objective_columns}; "
                         "choose objectives with complete data")
    rows = np.flatnonzero(nondominated_mask(F))
    front = F[rows]
    ideal, nadir = front.min(axis=0), front.max(axis=0)
    ref = {
        "indicator_version": INDICATOR_VERSION,
        "protocol": protocol_name,
        "table_sha256": table.sha256,
        "objective_columns": list(objective_columns),
        "senses": list(senses),
        "num_objectives": len(senses),
        "rows": rows.astype(int).tolist(),
        "front": front.tolist(),
        "ideal": ideal.tolist(),
        "nadir": nadir.tolist(),
        "ref_point": [REF_POINT] * len(senses),
    }
    ref["hv_star"] = hypervolume(normalize(front, ref), ref["ref_point"])
    return ref


def save_reference(ref: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(ref, f, indent=1)


def load_reference(path: str, table=None) -> dict:
    with open(path) as f:
        ref = json.load(f)
    if ref.get("indicator_version") != INDICATOR_VERSION:
        raise ValueError(f"{path}: indicator version {ref.get('indicator_version')} != {INDICATOR_VERSION}")
    if table is not None and ref["table_sha256"] != table.sha256:
        raise ValueError(f"{path} was built from another table ({ref['table_sha256'][:12]})")
    return ref


def _arrays(ref):
    return (np.asarray(ref["front"], float), np.asarray(ref["ideal"], float),
            np.asarray(ref["nadir"], float), np.asarray(ref["ref_point"], float))


def normalize(F_min: np.ndarray, ref: dict) -> np.ndarray:
    _, ideal, nadir, _ = _arrays(ref)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    return (np.asarray(F_min, float) - ideal) / span


# ------------------------------------------------------------ indicators ---

def _check(F_min, ref):
    F = np.asarray(F_min, dtype=float)
    if F.ndim != 2:
        F = F.reshape(-1, ref["num_objectives"])
    if F.shape[1] != ref["num_objectives"]:
        raise ValueError(f"{F.shape[1]} objectives given, the reference has {ref['num_objectives']}")
    if F.size and not np.all(np.isfinite(F)):
        raise ValueError("objective values contain NaN or inf")
    return F


def hv_ratio(F_min, ref: dict) -> float:
    """HV/HV* of a set of solutions (any set: dominated points are ignored)."""
    F = _check(F_min, ref)
    if len(F) == 0:
        return 0.0
    nd = F[nondominated_mask(F)]
    return hypervolume(normalize(nd, ref), ref["ref_point"]) / ref["hv_star"]


def igd_plus_to_front(F_min, ref: dict) -> float:
    F = _check(F_min, ref)
    if len(F) == 0:
        return float("inf")
    front, *_ = _arrays(ref)
    nd = F[nondominated_mask(F)]
    return igd_plus(normalize(nd, ref), normalize(front, ref))


def anytime_hv(F_min_in_request_order, ref: dict, budget: int = None, points: int = ANYTIME_POINTS):
    """HV/HV* of the evaluated set after ``t_k`` requests, k = 1..points.

    Returns ``(t, hv)``. The non-dominated set is updated incrementally:
    ND(A ∪ B) = ND(ND(A) ∪ B).
    """
    F = _check(F_min_in_request_order, ref)
    B = int(budget if budget is not None else len(F))
    if B > len(F):
        raise ValueError(f"budget {B} exceeds the {len(F)} recorded requests")
    t = np.unique(np.round(np.arange(1, points + 1) * B / points).astype(int))
    t = t[t > 0]
    hv, current, start = [], np.empty((0, F.shape[1])), 0
    for end in t:
        block = np.vstack([current, F[start:end]])
        current = block[nondominated_mask(block)]
        start = end
        hv.append(hypervolume(normalize(current, ref), ref["ref_point"]) / ref["hv_star"])
    return t, np.asarray(hv)


def hv_auc(F_min_in_request_order, ref: dict, budget: int = None, points: int = ANYTIME_POINTS) -> float:
    _, hv = anytime_hv(F_min_in_request_order, ref, budget, points)
    return float(hv.mean()) if len(hv) else 0.0


def exact_front_found(rows, F_min, ref: dict) -> int:
    """Number of exact-front architectures (table rows) among the given ones."""
    F = _check(F_min, ref)
    if len(F) == 0:
        return 0
    nd_rows = {int(r) for r in np.asarray(rows)[nondominated_mask(F)]}
    return len(nd_rows & set(ref["rows"]))
