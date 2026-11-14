"""Vectorised Pareto utilities used offline (export report, diagnostics, analysis).

They work in minimisation form: convert first with :func:`to_min`.
"""
import numpy as np


def to_min(values, senses) -> np.ndarray:
    """Flip maximisation objectives so that every column is minimised."""
    F = np.array(values, dtype=float, copy=True)
    for j, s in enumerate(senses):
        if s == "max":
            F[:, j] = -F[:, j]
    return F


def nondominated_mask(F: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Boolean mask of the non-dominated rows of ``F`` (minimisation).

    Duplicated vectors do not dominate each other, so all copies of a
    non-dominated vector are kept.
    """
    F = np.asarray(F, dtype=float)
    n = F.shape[0]
    mask = np.ones(n, dtype=bool)
    if n == 0:
        return mask
    for start in range(0, n, chunk):
        block = F[start:start + chunk]                       # (b, M)
        le = np.all(F[None, :, :] <= block[:, None, :], axis=2)   # F[k] <= block[i]
        lt = np.any(F[None, :, :] < block[:, None, :], axis=2)
        mask[start:start + chunk] = ~np.any(le & lt, axis=1)
    return mask


def hypervolume(F_norm: np.ndarray, ref_point) -> float:
    """Hypervolume of already-normalised minimisation vectors."""
    from pymoo.indicators.hv import HV
    F_norm = np.asarray(F_norm, dtype=float)
    if F_norm.size == 0:
        return 0.0
    return float(HV(ref_point=np.asarray(ref_point, dtype=float))(F_norm))


def igd_plus(F_norm: np.ndarray, reference_front_norm: np.ndarray) -> float:
    from pymoo.indicators.igd_plus import IGDPlus
    if np.asarray(F_norm).size == 0:
        return float("inf")
    return float(IGDPlus(np.asarray(reference_front_norm, dtype=float))(np.asarray(F_norm, dtype=float)))
