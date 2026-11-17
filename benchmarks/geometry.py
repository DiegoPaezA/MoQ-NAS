"""Alternative reference-direction geometries for MoQ-NAS (roadmap v1.1, stage 3A.2).

The engine builds its directions in ``MOEADHelper._make_ref_directions``
(``engine`` geometry, G0). This module defines the other geometries and
installs them on an already built engine, so the engine code and its default
behaviour are untouched. Every geometry here is deterministic: no random
draw is consumed, so the search RNG stream is the same as with G0.

Geometries (``D`` directions, ``M`` objectives):

- ``engine`` (G0): whatever the engine built (Das-Dennis with the smallest
  ``H`` that gives ``D`` points; axes first, the rest shuffled with a fixed seed).
- ``extremes_centroid`` (G1): the ``M`` axes, the centroid, and, when
  ``D > M + 1``, edge midpoints ``(e_a + e_b) / 2`` in lexicographic pair
  order ``(0,1), (0,2), ...``. For ``M = 3, D = 5`` that is one midpoint,
  ``(0,1)``: an asymmetry that ``rotation`` controls.
- ``maximin_interior`` (G2): exact maximin of the minimum pairwise angle over
  the strictly interior points of the Das-Dennis lattice with ``H = 12``
  (every weight >= 1/12; ``H = 12`` puts the centroid on the lattice for
  ``M = 3`` and ``M = 4``). No pure axis is allowed. Ties: larger sum of
  pairwise angles, then smaller spread of the per-objective weight totals,
  then the first index tuple in lattice order.

``rotation`` is a cyclic shift of the objective columns by ``r`` positions
(new column ``m`` = old column ``(m + r) % M``). It is applied only if it
changes the set of directions; a symmetric set keeps its original form.
The final order of the directions (which quantum individual gets which
direction, ``i % D``) is canonical: directions whose largest weight is on
objective ``M-1`` first, then ``M-2``, ... (the engine puts its axes in this
order), ties by larger maximum weight, then lattice order.
"""
import itertools
from functools import lru_cache

import numpy as np

GEOMETRIES = ("engine", "extremes_centroid", "maximin_interior")
ROTATIONS = ("none", "seed")
MAXIMIN_H = 12


def lattice(M: int, H: int) -> np.ndarray:
    """Das-Dennis lattice in the engine's own order (no copy of its logic)."""
    from algorithms.qnas.helpers.moea_helper import MOEADHelper
    return MOEADHelper._das_dennis(None, M, H)      # the method does not use ``self``


def _canonical_order(D: np.ndarray) -> np.ndarray:
    keys = [(-int(np.argmax(d)), -float(np.max(d)), k) for k, d in enumerate(D)]
    return D[[k for *_, k in sorted(keys)]]


def extremes_centroid(M: int, D: int) -> np.ndarray:
    pairs = list(itertools.combinations(range(M), 2))
    if M < 3 or not (M + 1 <= D <= M + 1 + len(pairs)):
        raise ValueError(f"extremes_centroid needs M >= 3 and M+1 <= D <= {M + 1 + len(pairs)} (M={M}, D={D})")
    eye = np.eye(M)
    dirs = [eye[m] for m in range(M)] + [np.full(M, 1.0 / M)]
    dirs += [(eye[a] + eye[b]) / 2 for a, b in pairs[:D - M - 1]]
    return np.array(dirs)


@lru_cache(maxsize=None)
def _maximin(M: int, D: int, H: int):
    L = lattice(M, H)
    C = L[np.all(L >= 1.0 / H - 1e-12, axis=1)]
    if len(C) < D:
        raise ValueError(f"only {len(C)} interior lattice points for M={M}, H={H}")
    U = C / np.linalg.norm(C, axis=1, keepdims=True)
    A = np.degrees(np.arccos(np.clip(U @ U.T, -1.0, 1.0)))
    n, tol = len(C), 1e-9
    best, sets = [-1.0], []

    def search(chosen, start, cur):                 # branch and bound on the minimum angle
        if len(chosen) == D:
            if cur > best[0] + tol:
                best[0] = cur
                sets.clear()
            if cur >= best[0] - tol:
                sets.append(tuple(chosen))
            return
        for k in range(start, n - (D - len(chosen)) + 1):
            m = min([cur] + [A[k, j] for j in chosen])
            if m < best[0] - tol:
                continue
            search(chosen + [k], k + 1, m)

    search([], 0, np.inf)

    def tiebreak(s):
        W = C[list(s)].sum(axis=0)
        return (-round(sum(A[i, j] for i, j in itertools.combinations(s, 2)), 9),
                round(float(W.max() - W.min()), 9), s)

    chosen = min(sets, key=tiebreak)
    return C[list(chosen)], float(best[0]), len(sets)


def maximin_interior(M: int, D: int, H: int = MAXIMIN_H) -> np.ndarray:
    return _maximin(M, D, H)[0].copy()


def rotate(D: np.ndarray, r: int) -> np.ndarray:
    M = D.shape[1]
    R = D[:, [(m + r) % M for m in range(M)]]
    same = {tuple(np.round(d, 12)) for d in R} == {tuple(np.round(d, 12)) for d in D}
    return D if same else R


def build(geometry: str, M: int, D: int, rotation: int = 0) -> np.ndarray:
    if geometry == "extremes_centroid":
        dirs = extremes_centroid(M, D)
    elif geometry == "maximin_interior":
        dirs = maximin_interior(M, D)
    else:
        raise ValueError(f"geometry {geometry!r} is built by the engine or unknown; expected one of {GEOMETRIES}")
    return _canonical_order(rotate(dirs, rotation))


def rotation_for(rotation: str, seed, M: int) -> int:
    if rotation == "none":
        return 0
    if rotation == "seed":
        if seed is None:
            raise ValueError("ref_dir_rotation=seed needs the run seed")
        return (int(seed) - 1) % M
    raise ValueError(f"ref_dir_rotation={rotation!r}; expected one of {ROTATIONS}")


def validate_ref_dir_count(count, num_quantum_ind: int) -> None:
    """Stage 3A.4: ``ref_dir_count`` is None (= Nq, original) or an Nd with 1 <= Nd <= Nq and Nq % Nd == 0."""
    if count is None:
        return
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"ref_dir_count must be null or an integer, got {count!r}")
    if not 1 <= count <= num_quantum_ind or num_quantum_ind % count:
        raise ValueError(f"ref_dir_count={count} needs 1 <= Nd <= Nq and Nd dividing Nq (Nq={num_quantum_ind}), "
                         "so that every direction gets the same number of quantum individuals")


def install(engine, geometry: str, rotation: str = "none", seed=None, ref_dir_count=None) -> dict:
    """Replace the directions of a built MOQNAS engine. Returns what was installed.

    ``ref_dir_count`` (stage 3A.4) = Nd < Nq directions shared by the quantum individuals with the engine's own
    map ``i % Nd`` (individuals ``d, d + Nd, d + 2 Nd, ...`` share direction ``d``). With ``geometry: engine``
    the Nd directions are the engine's own construction for Nd (``_make_ref_directions(M, Nd)``, local fixed-seed
    RNG, no global draw). ``None`` installs nothing: the run is the original one.
    """
    helper = engine.qpop_net.moea_helper
    validate_ref_dir_count(ref_dir_count, helper.num_quantum_ind)
    M = helper.num_objectives
    D = helper._ref_dirs.shape[0] if ref_dir_count is None else int(ref_dir_count)
    r = rotation_for(rotation, seed, M)
    if geometry != "engine":
        helper._ref_dirs = build(geometry, M, D, r)
    elif ref_dir_count is not None:
        helper._ref_dirs = helper._make_ref_directions(M=M, D=D, method=helper.config.ref_dir_method)
    if geometry != "engine" or ref_dir_count is not None:
        helper._ind_to_dir = np.array([i % D for i in range(helper.num_quantum_ind)], dtype=int)
    engine.ref_dir_geometry, engine.ref_dir_rotation = geometry, rotation
    engine.ref_dir_rotation_shift = r if geometry != "engine" else 0
    engine.ref_dir_count = ref_dir_count
    return {"geometry": geometry, "rotation": rotation, "shift": engine.ref_dir_rotation_shift,
            "ref_dir_count": ref_dir_count}


def report(D) -> dict:
    """Geometric description of a set of directions (descriptive, no judgement)."""
    D = np.asarray(D, float)
    M = D.shape[1]
    U = D / np.linalg.norm(D, axis=1, keepdims=True)
    A = np.degrees(np.arccos(np.clip(U @ U.T, -1.0, 1.0)))
    np.fill_diagonal(A, np.inf)
    W = D.sum(axis=0)
    centroid = np.full(M, 1.0 / np.sqrt(M))
    return {
        "directions": D.round(4).tolist(),
        "distinct": len(np.unique(D.round(12), axis=0)) == len(D),
        "axes": int(sum(np.any(np.all(np.isclose(D, np.eye(M)[m]), axis=1)) for m in range(M))),
        "strictly_interior": int(np.sum(np.all(D > 1e-9, axis=1))),
        "min_angle_deg": float(A.min()),
        "mean_nn_angle_deg": float(A.min(axis=1).mean()),
        "max_angle_to_centroid_deg": float(np.degrees(np.arccos(np.clip(U @ centroid, -1, 1))).max()),
        "weight_per_objective": W.round(4).tolist(),
        "weight_spread": float(W.max() - W.min()),
        # directions whose largest weight is on a single objective (ties, e.g. the centroid, excluded)
        "dominant_objective_counts": np.bincount(
            [int(np.argmax(d)) for d in D if np.sum(np.isclose(d, d.max())) == 1], minlength=M).tolist(),
    }
