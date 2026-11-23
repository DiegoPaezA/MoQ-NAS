"""Candidate models of the surrogate (plan §3) with an uncertainty estimate each. Accuracies in percent."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ("ridge", "random_forest", "extra_trees", "gradient_boosting")


class Ridge:
    """Reference (plan §3.1). Its uncertainty is the constant residual spread of the training fit's cross-validation."""
    name = "ridge"

    def __init__(self, seed=0):
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))

    def fit(self, X, y):
        self.m.fit(X, y)
        self.sigma = float(np.std(y - self.m.predict(X)) * 1.15)       # in-sample residuals understate the error a little
        return self

    def predict(self, X):
        mu = self.m.predict(X)
        return mu, np.full(len(mu), self.sigma)


class Forest:
    """Random Forest / Extra Trees: uncertainty = spread between trees."""
    def __init__(self, kind, seed=0, n=300):
        cls = RandomForestRegressor if kind == "random_forest" else ExtraTreesRegressor
        self.name = kind
        self.m = cls(n_estimators=n, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict(self, X):
        per = np.stack([t.predict(X) for t in self.m.estimators_])
        return per.mean(0), per.std(0)


class Boosting:
    """Gradient boosting (LightGBM/XGBoost are not in the pinned environment: sklearn's GradientBoostingRegressor, plan §3.3);
    uncertainty = spread of an ensemble of 10 seeds with row subsampling."""
    name = "gradient_boosting"

    def __init__(self, seed=0, members=10):
        self.members = [GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed * 100 + k)
                        for k in range(members)]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        per = np.stack([m.predict(X) for m in self.members])
        return per.mean(0), per.std(0)


def make(name, seed=0):
    if name == "ridge":
        return Ridge(seed)
    if name in ("random_forest", "extra_trees"):
        return Forest(name, seed)
    if name == "gradient_boosting":
        return Boosting(seed)
    raise ValueError(name)


class Ensemble:
    """Weighted mean of the members; weights proportional to 1 / MAE^2 on the validation set (plan §3.4)."""
    name = "ensemble"

    def __init__(self, members, weights):
        w = np.asarray(weights, dtype=float)
        self.members, self.w = members, w / w.sum()

    def predict(self, X):
        out = [m.predict(X) for m in self.members]
        mu = sum(w * o[0] for w, o in zip(self.w, out))
        var = sum(w * (o[1] ** 2 + (o[0] - mu) ** 2) for w, o in zip(self.w, out))     # within + between members
        return mu, np.sqrt(var)


def calibrate_scale(y, mu, sd, level=0.80):
    """Smallest factor s so that mu +- z*s*sd covers ``level`` of the calibration set (done on VALIDATION, never on the test)."""
    from .criteria import Z80
    r = np.abs(np.asarray(y) - mu) / np.maximum(sd, 1e-9)
    return float(np.quantile(r, level) / Z80)
