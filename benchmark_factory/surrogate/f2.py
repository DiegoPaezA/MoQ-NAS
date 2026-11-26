"""F2 surrogate (NSS_surrogate_validation_plan_v2.md §5-§6): candidates, the multifidelity F1 feature, the selection rule and the
learning curve. Pure functions of arrays: nothing here reads a file. Accuracies in percent. Every model offers
``fit(X, y)`` and ``predict(X) -> (mean, spread)``."""
import itertools
from functools import partial

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import criteria as C

FAMILIES = ("ridge", "random_forest", "extra_trees", "hgb", "stack")
FEATURE_SETS = ("v1", "v1+f1")
TIE_RHO = 0.005
HGB_GRID = {"learning_rate": [0.03, 0.06], "max_iter": [300, 700], "max_leaf_nodes": [8, 20], "min_samples_leaf": [10, 25],
            "l2_regularization": [0.0, 5.0]}
CURVE_SEED = 2040


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))


def _forest(cls, seed=0):
    return cls(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)


def _hgb(params):
    return HistGradientBoostingRegressor(random_state=0, **params)


def _oof(make, X, y, seed=0):
    """Out-of-fold predictions of a plain sklearn estimator (5 folds)."""
    out = np.zeros(len(y))
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(X):
        out[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return out


class Constant:
    """A regressor with a constant spread: the standard deviation of its out-of-fold residuals."""
    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        self.sigma = float(np.std(y - _oof(self.make, X, y)))
        self.m = self.make().fit(X, y)
        return self

    def predict(self, X):
        mu = self.m.predict(X)
        return mu, np.full(len(mu), self.sigma)


class Trees:
    """Forest: the spread is the disagreement between trees."""
    def __init__(self, cls):
        self.cls = cls

    def fit(self, X, y):
        self.m = _forest(self.cls).fit(X, y)
        return self

    def predict(self, X):
        per = np.stack([t.predict(X) for t in self.m.estimators_])
        return per.mean(0), per.std(0)


class Stack:
    """Ridge, Extra Trees, Random Forest and the tuned HGB combined by a non-negative linear model fitted on their out-of-fold
    predictions; spread: disagreement between the bases plus the out-of-fold residual spread (as the version-1 final model)."""
    def __init__(self, hgb_params):
        # partials of module-level functions: a fitted model can be pickled
        self.makes = [_ridge, partial(_forest, ExtraTreesRegressor), partial(_forest, RandomForestRegressor), partial(_hgb, hgb_params)]

    def fit(self, X, y):
        oof = np.stack([_oof(mk, X, y) for mk in self.makes], 1)
        self.meta = LinearRegression(positive=True).fit(oof, y)
        self.sigma = float(np.std(y - self.meta.predict(oof)))
        self.fitted = [mk().fit(X, y) for mk in self.makes]
        return self

    def predict(self, X):
        P = np.stack([m.predict(X) for m in self.fitted], 1)
        return self.meta.predict(P), np.sqrt(P.var(1) + self.sigma ** 2)


def make(family, hgb_params):
    if family == "ridge":
        return Constant(_ridge)
    if family == "random_forest":
        return Trees(RandomForestRegressor)
    if family == "extra_trees":
        return Trees(ExtraTreesRegressor)
    if family == "hgb":
        return Constant(partial(_hgb, hgb_params))
    if family == "stack":
        return Stack(hgb_params)
    raise ValueError(family)


def tune_hgb(X, y, grid=HGB_GRID, seed=0):
    """HGB hyperparameters with the lowest 5-fold MAE on TRAIN."""
    best, best_mae = None, np.inf
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        mae = float(np.mean(np.abs(y - _oof(lambda: HistGradientBoostingRegressor(random_state=0, **kw), X, y, seed))))
        if mae < best_mae:
            best, best_mae = kw, mae
    return best, best_mae


def f1_feature(X_f1, y_f1, ids_f1, X, ids, factory):
    """Prediction of an F1 surrogate for the architectures ``ids``. It is fitted ONLY with the given F1 rows (the F1 train
    role); an architecture among them gets its out-of-fold prediction, any other the prediction of the full fit. A measured
    F1 accuracy never becomes a feature."""
    ids_f1 = list(ids_f1)
    oof = np.zeros(len(y_f1))
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=0).split(X_f1):
        oof[te] = factory().fit(X_f1[tr], y_f1[tr]).predict(X_f1[te])[0]
    full = factory().fit(X_f1, y_f1).predict(X)[0]
    pos = {a: k for k, a in enumerate(ids_f1)}
    return np.array([oof[pos[a]] if a in pos else full[k] for k, a in enumerate(ids)])


def scores(y, p, flops, ref):
    """Information on a non-test set: rank, error and the dominance error with the gap of the noise reference."""
    dom, pairs = C.dominance_error(y, p, flops, min_gap=ref["min_gap"])
    return {"rho": C.spearman(y, p), "mae": float(np.mean(np.abs(y - p))), "dominance_error": dom, "pairs": pairs,
            "front_recovery": C.front_recovery(y, p, flops, C.THRESHOLDS_V2["A4_epsilon_pts"])[0]}


def cv_support(factory, X, y, repeats=5, seed=0):
    rho, mae = [], []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X):
        p = factory().fit(X[tr], y[tr]).predict(X[te])[0]
        rho.append(C.spearman(y[te], p))
        mae.append(np.mean(np.abs(y[te] - p)))
    return {"rho": float(np.mean(rho)), "rho_sd": float(np.std(rho)), "mae": float(np.mean(mae))}


def select(validation, tie=TIE_RHO):
    """validation: {name: {rho, mae}}. Highest rho; the candidates closer than ``tie`` to it are decided by the lowest MAE."""
    top = max(v["rho"] for v in validation.values())
    close = [n for n, v in validation.items() if top - v["rho"] < tie]
    return min(close, key=lambda n: (validation[n]["mae"], -validation[n]["rho"], n))


def learning_curve(factory, X, y, repeats=10, holdout=0.20, fractions=(0.25, 0.5, 1.0), seed=CURVE_SEED):
    """``repeats`` random holdouts; on the rest (N rows) the family is fitted with nested random subsets of each fraction and
    scored by rho on the holdout. ``delta`` = mean rho(N) - rho(N/2), the quantity of the stop rule."""
    if 0.5 not in fractions or 1.0 not in fractions:
        raise ValueError("the stop rule needs the fractions 0.5 and 1.0")
    rng = np.random.default_rng(seed)
    runs = {f: [] for f in fractions}
    sizes = {}
    for _ in range(repeats):
        order = rng.permutation(len(y))
        k = int(round(holdout * len(y)))
        hold, rest = order[:k], order[k:]
        for f in fractions:
            sub = rest[:int(round(f * len(rest)))]
            sizes[f] = len(sub)
            runs[f].append(C.spearman(y[hold], factory().fit(X[sub], y[sub]).predict(X[hold])[0]))
    diff = np.array(runs[1.0]) - np.array(runs[0.5])
    return {"repeats": repeats, "seed": seed, "holdout": int(k),
            "points": [{"fraction": f, "n": sizes[f], "rho": float(np.mean(runs[f])), "sd": float(np.std(runs[f], ddof=1))} for f in fractions],
            "delta": float(diff.mean()), "delta_sd": float(diff.std(ddof=1))}
