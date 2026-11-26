"""Proxy pilot on NSS-v1a (docs/benchmark_factory/NSS_proxy_pilot_plan.md): the trained F2 predictor behind the existing
``SurrogateBackend``, the hypervolume used to compare arms, and the finalist rules, all fixed before the first search.
Nothing here changes the engines, the tabular path or the native mode."""
import pickle

import numpy as np

from benchmark_factory import ids
from benchmark_factory.catalog.s3_selection import front_region
from benchmark_factory.surrogate.features import featurize

from .nss import SurrogateBackend
from .pareto_tools import hypervolume, nondominated_mask

Z80 = 1.2815515655446004


def _single_thread(model):
    """Forests sum their trees in thread order; one job makes a prediction the same on every call."""
    for m in [model, getattr(model, "first", None)]:
        for est in getattr(m, "fitted", []):
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1


class ProxyModel:
    """A stored predictor (``{model, selected, f1_model}``) with the interface of ``SurrogateBackend``:
    ``predict(features) -> (error, spread)`` as fractions; ``version`` carries the hash of the file."""

    def __init__(self, path, sha256=None):
        found = ids.file_sha256(path)
        if sha256 and found != sha256:
            raise ValueError(f"{path}: sha256 {found[:12]} is not the declared {sha256[:12]}")
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        if bundle["selected"]["features"] != "v1+f1" or bundle["f1_model"] is None:
            raise ValueError("the pilot needs the predictor with the F1 feature")
        self.model, self.f1 = bundle["model"], bundle["f1_model"]
        _single_thread(self.model)
        _single_thread(self.f1)
        self.version = f"{bundle['selected']['name']}:{found[:16]}"

    def accuracy(self, X):
        """(accuracy in percent, spread) of the feature matrix X (without the F1 column, which is added here)."""
        X = np.atleast_2d(X)
        return self.model.predict(np.column_stack([X, self.f1.predict(X)[0]]))

    def predict(self, x):
        mean, spread = self.accuracy(x)
        return 1.0 - float(mean[0]) / 100.0, float(spread[0]) / 100.0


def backend(path, space, sha256=None):
    def features(arch_id, genotype, static):
        return featurize(space.spec(genotype), static["flops"], static["params"])
    return SurrogateBackend(ProxyModel(path, sha256), features)


# --------------------------------------------------------------------------- hypervolume

def hv(error, flops_m, ref):
    """Hypervolume of the points in (error, MFLOPs), both minimised, normalised by the fixed ideal / nadir of ``ref``;
    reference point ``ref['ref_point']`` in both. A point outside it contributes nothing."""
    F = np.column_stack([error, flops_m]).astype(float)
    ideal, nadir = np.asarray(ref["ideal"], float), np.asarray(ref["nadir"], float)
    Z = (F - ideal) / (nadir - ideal)
    Z = Z[np.all(Z < ref["ref_point"], axis=1)]
    if not len(Z):
        return 0.0
    return float(hypervolume(Z[nondominated_mask(Z)], ref["ref_point"]))


# --------------------------------------------------------------------------- finalists (plan §5)

def front(points):
    """``points``: {arch_id: (error, MFLOPs)}. The non-dominated ids, by increasing FLOPs."""
    names = sorted(points)
    F = np.array([points[a] for a in names], float)
    keep = [a for a, k in zip(names, nondominated_mask(F)) if k]
    return sorted(keep, key=lambda a: (points[a][1], a))


def finalists(points, k=8):
    """Block A for one arm: [(arch_id, group)]. The predicted front split into ``k`` groups of (nearly) equal size by
    FLOPs; in each, the lowest predicted error (tie: arch_id). A front with at most ``k`` members is taken whole."""
    ordered = front(points)
    groups = [[a] for a in ordered] if len(ordered) <= k else [list(g) for g in np.array_split(np.array(ordered), k)]
    return [(str(min(g, key=lambda a: (points[a][0], a))), i) for i, g in enumerate(groups)]


def discarded(points, chosen, n=16, bins=4, epsilon=0.01, seed=3111):
    """Block B: [(arch_id, bin, order inside the bin)]. Uniform draws, the same number per FLOPs bin, among the visited
    architectures within ``epsilon`` (error fraction) of the predicted front that are not finalists."""
    names = sorted(points)
    err = np.array([points[a][0] for a in names])
    flops = np.array([points[a][1] for a in names])
    near = front_region(-err, flops, epsilon)
    pool = sorted((a for a, k in zip(names, near) if k and a not in set(chosen)), key=lambda a: (points[a][1], a))
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} discarded architectures near the front, {n} requested")
    rng = np.random.default_rng(seed)
    out = []
    for b, chunk in enumerate(np.array_split(np.array(pool), bins)):
        out += [(str(a), b, i) for i, a in enumerate(rng.choice(chunk, size=n // bins, replace=False))]
    return out


def noise_subset(names, n=8, seed=3112):
    """Block C: ``n`` finalists, uniformly."""
    return sorted(str(a) for a in np.random.default_rng(seed).choice(sorted(set(names)), size=n, replace=False))
