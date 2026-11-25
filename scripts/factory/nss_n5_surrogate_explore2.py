"""N5, Enmienda 2 (continued): noise floor of A4/A6 and two richer candidates (interaction features, small MLP). TRAIN + VALIDATION only."""
import json
import os
import warnings

import numpy as np
from _common import paths
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nss_n5_surrogate as N
import nss_n5_surrogate_explore as E
from benchmark_factory.surrogate import criteria as C

warnings.filterwarnings("ignore")


def main():
    p = paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    ids, X, y, role, flops, fam = N.load(p, [os.path.join(ana, "n4_catalog_c10.json"), os.path.join(ana, "n5_c003_f1_c10.json")])
    tr, va = role == "train", role == "val"
    Xt, yt, Xv, yv, fv = X[tr], y[tr], X[va], y[va], flops[va]
    rng = np.random.default_rng(0)
    # noise floor: a perfect predictor t of the true accuracy, labels measured with seed sd s (N3: 0.35); true = validation labels
    res = {}
    for s in (0.35, 0.5):
        mae, dom = [], []
        for _ in range(200):
            meas = yv + rng.normal(0, s, len(yv))
            mae.append(np.mean(np.abs(meas - yv)))
            dom.append(C.dominance_error(meas, yv, fv)[0])
        res[f"floor_sd_{s}"] = {"mae": float(np.mean(mae)), "dom": float(np.mean(dom))}
        print(f"noise floor sd={s}: MAE={np.mean(mae):.3f}  dominance error={np.mean(dom):.3f}", flush=True)
    print("spread of validation labels: sd", round(float(yv.std()), 2), flush=True)

    names = N.feature_names()
    stage_cols = [i for i, n in enumerate(names) if n.startswith(("s1.", "s2.", "s3.", "depth.s"))]
    S = Xt[:, stage_cols]
    k = len(stage_cols)
    iu = np.triu_indices(k, 1)

    def inter(A):
        a = A[:, stage_cols]
        return np.hstack([A, a[:, iu[0]] * a[:, iu[1]]])

    Xti, Xvi = inter(Xt), inter(Xv)
    best = {'learning_rate': 0.06, 'max_iter': 700, 'max_leaf_nodes': 8, 'min_samples_leaf': 10, 'l2_regularization': 0.0}

    def run(name, make, A, B, rep=2):
        m = make().fit(A, yt)
        pv = m.predict(B)
        cv = E.cv_scores(make, A, yt, flops[tr], rep)
        res[name] = {"val_rho": C.spearman(yv, pv), "val_mae": float(np.mean(np.abs(yv - pv))), "val_dom": C.dominance_error(yv, pv, fv)[0], **cv}
        print(f"{name:30} val rho={C.spearman(yv, pv):.3f} mae={np.mean(np.abs(yv - pv)):.3f} dom={C.dominance_error(yv, pv, fv)[0]:.3f} | cv rho={cv['cv_rho']:.3f} mae={cv['cv_mae']:.3f} dom={cv['cv_dom']:.3f}", flush=True)

    run("hgb + interactions", lambda: E.Wrap(E.hgb(**best)), Xti, Xvi)

    class MLPBag:
        def __init__(self):
            self.ms = [make_pipeline(StandardScaler(), MLPRegressor((128, 64), alpha=1e-1, learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                                                                    validation_fraction=0.15, n_iter_no_change=30, random_state=s)) for s in range(5)]

        def fit(self, A, b):
            for m in self.ms:
                m.fit(A, b - 80.0)
            return self

        def predict(self, A):
            return np.mean([m.predict(A) for m in self.ms], 0) + 80.0

    run("mlp(128,64) bag5", MLPBag, Xt, Xv, rep=1)
    json.dump(res, open(os.path.join(ana, "n5_surrogate_explore2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
