"""N5, Enmienda 2: final candidate (stacking) and the SECOND and LAST read of the test set (NSS_surrogate_validation_plan.md §9).
Refuses to run if its output exists, so the test cannot be read twice. Interval: spread between base models plus the out-of-fold
residual spread, scaled on VALIDATION only. A7 uses train+val only.
"""
import json
import os
import sys
import warnings

import numpy as np
from _common import paths
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nss_n5_surrogate as N
import nss_n5_surrogate_explore as E
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import models as M

warnings.filterwarnings("ignore")
BEST = {'learning_rate': 0.06, 'max_iter': 700, 'max_leaf_nodes': 8, 'min_samples_leaf': 10, 'l2_regularization': 0.0}     # chosen on train CV in explore


def bases():
    return [lambda: E.Wrap(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))),
            lambda: E.Wrap(ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0)),
            lambda: E.Wrap(RandomForestRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0)),
            lambda: E.Wrap(E.hgb(**BEST))]


class StackU:
    def __init__(self):
        self.bases = bases()

    def fit(self, X, y):
        oof = np.zeros((len(y), len(self.bases)))
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=1, random_state=0).split(X):
            for j, mk in enumerate(self.bases):
                oof[te, j] = mk().fit(X[tr], y[tr]).predict(X[te])
        self.meta = LinearRegression(positive=True).fit(oof, y)
        self.sigma = float(np.std(y - self.meta.predict(oof)))
        self.fitted = [mk().fit(X, y) for mk in self.bases]
        return self

    def predict(self, X):
        P = np.stack([m.predict(X) for m in self.fitted], 1)
        return self.meta.predict(P), np.sqrt(P.var(1) + self.sigma ** 2)


def main():
    p = paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    dest = os.path.join(ana, "n5_surrogate_c10_stack.json")
    if os.path.exists(dest):
        sys.exit("the second test read already happened: " + dest)
    ids, X, y, role, flops, fam = N.load(p, [os.path.join(ana, "n4_catalog_c10.json"), os.path.join(ana, "n5_c003_f1_c10.json")])
    tr, va, te = role == "train", role == "val", role == "test"
    m = StackU().fit(X[tr], y[tr])
    mu, sd = m.predict(X[va])
    scale = M.calibrate_scale(y[va], mu, sd, C.THRESHOLDS["interval_level"])
    out = {"n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "model": "stacking(ridge,extra_trees,random_forest,hgb)",
           "hgb_params": BEST, "interval_scale": scale, "meta_weights": [float(w) for w in m.meta.coef_],
           "validation": {"rho": C.spearman(y[va], mu), "mae": float(np.mean(np.abs(y[va] - mu)))}}
    pool = tr | va
    rhos = {}
    for f in sorted(set(fam[pool])):
        hold, rest = pool & (fam == f), pool & (fam != f)
        if hold.sum() >= 5:
            rhos[str(f)] = {"rho": C.spearman(y[hold], StackU().fit(X[rest], y[rest]).predict(X[hold])[0]), "n": int(hold.sum())}
    out["A7"] = C.lofo_verdict({k: v["rho"] for k, v in rhos.items()})
    out["A7"]["n_per_family"] = {k: v["n"] for k, v in rhos.items()}
    mt, st = m.predict(X[te])                                   # <<< the test read
    half = C.Z80 * scale * st
    out["test"] = C.evaluate(y[te], mt, mt - half, mt + half, flops[te], N.SEED_SD)
    crit = [out["test"][k]["pass"] for k in ("A1", "A2", "A3", "A4", "A5", "A6")] + [out["A7"]["pass"]]
    out["verdict"] = {"all_pass": bool(all(crit)), "per_criterion": dict(zip(["A1", "A2", "A3", "A4", "A5", "A6", "A7"], crit))}
    out["rows_test"] = [{"arch_id": ids[i], "acc": float(y[i]), "pred": float(mt[k]), "sd": float(st[k])} for k, i in enumerate(np.where(te)[0])]
    json.dump(out, open(dest, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "model", "validation", "verdict")}, indent=1))
    print("A7:", {k: round(v["rho"], 2) for k, v in rhos.items()}, "mean", round(out["A7"]["mean"], 2))
    print("test:", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in out["test"][k].items()} for k in ("A1", "A2", "A3", "A4", "A5", "A6")})


if __name__ == "__main__":
    main()
