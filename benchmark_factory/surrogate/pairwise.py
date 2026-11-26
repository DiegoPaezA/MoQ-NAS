"""Improvement round of the F2 surrogate (plan v2, round amendment): a network trained with a pairwise ranking loss, its
average with the current model, and the pre-declared selection rule. Pure functions of arrays: nothing here reads a file.
Accuracies in percent. Every model offers ``fit(X, y)`` and ``predict(X) -> (mean, spread)``."""
import numpy as np
import torch
from sklearn.model_selection import RepeatedKFold

from . import criteria as C

HIDDEN = 128
LAYERS = 2
DROPOUT = 0.1
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-2
EPOCHS = 300
PAIR_WEIGHT = 1.0
MEMBERS = 10                 # ensemble seeds 0 .. MEMBERS - 1
CV_SEED = 2048
MIN_GAIN = 0.01              # a new candidate must lower the dominance error by at least one point
MAX_RHO_LOSS = 0.005


class PairwiseNet:
    """Ensemble of small networks. Loss: Huber on the standardized accuracy plus the logistic ranking loss over the pairs
    whose measured accuracies differ by at least ``gap`` points (the gap of A4'), with temperature ``gap``. Mean: average of
    the members; spread: their standard deviation."""
    def __init__(self, gap, epochs=EPOCHS, members=MEMBERS):
        if gap <= 0:
            raise ValueError("the ranking loss needs a positive gap")
        self.gap, self.epochs, self.members = float(gap), int(epochs), int(members)

    def _train(self, x, z, i, j, temperature, seed):
        torch.manual_seed(seed)
        layers, width = [], x.shape[1]
        for _ in range(LAYERS):
            layers += [torch.nn.Linear(width, HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(DROPOUT)]
            width = HIDDEN
        net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        for _ in range(self.epochs):
            opt.zero_grad()
            out = net(x)[:, 0]
            loss = torch.nn.functional.huber_loss(out, z)
            if len(i):
                loss = loss + PAIR_WEIGHT * torch.nn.functional.softplus(-(out[i] - out[j]) / temperature).mean()
            loss.backward()
            opt.step()
            schedule.step()
        return net.eval()

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.center, self.scale = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        self.y_mean, self.y_sd = float(y.mean()), float(y.std()) or 1.0
        x = torch.tensor((X - self.center) / self.scale, dtype=torch.float32)
        z = torch.tensor((y - self.y_mean) / self.y_sd, dtype=torch.float32)
        i, j = (torch.from_numpy(v) for v in np.nonzero(y[:, None] - y[None, :] >= self.gap))      # i measured above j
        threads, rng = torch.get_num_threads(), torch.get_rng_state()
        torch.set_num_threads(1)                                                                   # same result on every run
        try:
            self.nets = [self._train(x, z, i, j, self.gap / self.y_sd, s) for s in range(self.members)]
        finally:
            torch.set_num_threads(threads)
            torch.set_rng_state(rng)
        return self

    def predict(self, X):
        x = torch.tensor((np.asarray(X, float) - self.center) / self.scale, dtype=torch.float32)
        with torch.no_grad():
            P = np.stack([net(x)[:, 0].numpy().astype(float) for net in self.nets])
        P = P * self.y_sd + self.y_mean
        return P.mean(0), P.std(0)


class Blend:
    """Fixed 50/50 average of two models; spread: the first model's, combined with half their disagreement."""
    def __init__(self, first, second):
        self.first, self.second = first, second

    def fit(self, X, y):
        self.first.fit(X, y)
        self.second.fit(X, y)
        return self

    def predict(self, X):
        (a, sa), (b, _) = self.first.predict(X), self.second.predict(X)
        return (a + b) / 2, np.sqrt(sa ** 2 + ((a - b) / 2) ** 2)


def cv_compare(factories, X, y, flops, ref, evaluate, repeats=5, seed=CV_SEED):
    """Repeated 5-fold CV of several candidates on the same folds. All rows may fit; only the held-out rows marked in
    ``evaluate`` are scored. Returns {name: {dominance_error, rho, mae, folds, dominance_by_fold}} (means over the folds)."""
    evaluate = np.asarray(evaluate, bool)
    runs = {n: [] for n in factories}
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X):
        te = te[evaluate[te]]
        for name, factory in factories.items():
            p = factory().fit(X[tr], y[tr]).predict(X[te])[0]
            dom, pairs = C.dominance_error(y[te], p, flops[te], min_gap=ref["min_gap"])
            if not pairs:
                raise ValueError("a fold without dominating pairs")
            runs[name].append((dom, C.spearman(y[te], p), float(np.mean(np.abs(y[te] - p)))))
    out = {}
    for name, r in runs.items():
        a = np.array(r)
        out[name] = {"dominance_error": float(a[:, 0].mean()), "rho": float(a[:, 1].mean()), "mae": float(a[:, 2].mean()),
                     "folds": len(r), "dominance_by_fold": a[:, 0].tolist()}
    return out


def choose(results, incumbent, mae_limit, min_gain=MIN_GAIN, max_rho_loss=MAX_RHO_LOSS):
    """The incumbent unless a candidate lowers the mean dominance error by ``min_gain`` or more, loses at most
    ``max_rho_loss`` of rho against it and keeps the MAE within ``mae_limit``; among those, the lowest dominance error."""
    base = results[incumbent]
    ok = [n for n, r in results.items() if n != incumbent and base["dominance_error"] - r["dominance_error"] >= min_gain
          and base["rho"] - r["rho"] <= max_rho_loss and r["mae"] <= mae_limit]
    return min(ok, key=lambda n: (results[n]["dominance_error"], results[n]["mae"], n)) if ok else incumbent
