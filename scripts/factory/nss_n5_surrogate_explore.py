"""N5, Enmienda 2 of NSS_surrogate_validation_plan.md: richer candidate models, chosen with TRAIN (repeated CV) and VALIDATION only.
The test architectures are never loaded into any fit or score here (``te`` is excluded from every array).

    python scripts/factory/nss_n5_surrogate_explore.py [--out data/factory/analysis/n5_surrogate_explore.json]
"""
import argparse
import itertools
import json
import os
import warnings

import numpy as np
from _common import paths
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nss_n5_surrogate as N
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import models as M

warnings.filterwarnings("ignore")
ANA = None


def hgb(seed=0, **kw):
    p = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=seed)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def cv_scores(make, X, y, flops, repeats, seed=0):
    rho, mae, dom = [], [], []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X):
        m = make().fit(X[tr], y[tr])
        p = m.predict(X[te])
        rho.append(C.spearman(y[te], p)); mae.append(float(np.mean(np.abs(y[te] - p))))
        dom.append(C.dominance_error(y[te], p, flops[te])[0])
    return {"cv_rho": float(np.mean(rho)), "cv_mae": float(np.mean(mae)), "cv_dom": float(np.mean(dom))}


class Stack:
    """Out-of-fold predictions of the base models, combined by a non-negative ridge meta-model."""
    def __init__(self, bases, seed=0):
        self.bases, self.seed = bases, seed

    def fit(self, X, y):
        oof = np.zeros((len(y), len(self.bases)))
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=1, random_state=self.seed).split(X):
            for j, mk in enumerate(self.bases):
                oof[te, j] = mk().fit(X[tr], y[tr]).predict(X[te])
        from sklearn.linear_model import LinearRegression
        self.meta = LinearRegression(positive=True).fit(oof, y)
        self.fitted = [mk().fit(X, y) for mk in self.bases]
        return self

    def predict(self, X):
        return self.meta.predict(np.stack([m.predict(X) for m in self.fitted], 1))


class Wrap:
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    ids, X, y, role, flops, fam = N.load(p, [os.path.join(ana, "n4_catalog_c10.json"), os.path.join(ana, "n5_c003_f1_c10.json")])
    tr, va = role == "train", role == "val"                      # test deliberately not used
    Xt, yt, ft = X[tr], y[tr], flops[tr]
    Xv, yv, fv = X[va], y[va], flops[va]
    res = {}

    def evaluate(name, make, cv_repeats=2):
        m = make().fit(Xt, yt)
        pv = m.predict(Xv)
        r = {"val_rho": C.spearman(yv, pv), "val_mae": float(np.mean(np.abs(yv - pv))), "val_dom": C.dominance_error(yv, pv, fv)[0]}
        r.update(cv_scores(make, Xt, yt, ft, cv_repeats))
        res[name] = r
        print(f"{name:34} val rho={r['val_rho']:.3f} mae={r['val_mae']:.3f} dom={r['val_dom']:.3f} | cv rho={r['cv_rho']:.3f} mae={r['cv_mae']:.3f} dom={r['cv_dom']:.3f}", flush=True)

    evaluate("gb_current(10 seeds)", lambda: M.Boosting(0, members=3).__class__ and _GB())
    grid = {"learning_rate": [0.03, 0.06], "max_iter": [300, 700], "max_leaf_nodes": [8, 20], "min_samples_leaf": [10, 25], "l2_regularization": [0.0, 5.0]}
    best, bestcv = None, 1e9
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        s = cv_scores(lambda: Wrap(hgb(**kw)), Xt, yt, ft, 1)
        if s["cv_mae"] < bestcv:
            best, bestcv = kw, s["cv_mae"]
    print("best HGB (train CV MAE):", best, round(bestcv, 3))
    res["hgb_best_params"] = best
    evaluate("hgb_tuned", lambda: Wrap(hgb(**best)))
    evaluate("hgb_tuned_bag5", lambda: _Bag([hgb(seed=k, **best) for k in range(5)]))
    evaluate("stack(ridge,et,rf,hgb)", lambda: Stack([lambda: Wrap(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))),
                                                     lambda: Wrap(ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0)),
                                                     lambda: Wrap(RandomForestRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0)),
                                                     lambda: Wrap(hgb(**best))]))
    json.dump(res, open(a.out or os.path.join(ana, "n5_surrogate_explore.json"), "w"), indent=1)


class _GB:
    def __init__(self):
        from sklearn.ensemble import GradientBoostingRegressor
        self.m = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class _Bag:
    def __init__(self, ms):
        self.ms = ms

    def fit(self, X, y):
        for m in self.ms:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], 0)


if __name__ == "__main__":
    main()
