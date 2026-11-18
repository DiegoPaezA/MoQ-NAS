"""Stage CL, synthetic validation CL-S (docs/stages/stageCL_design.md §5, pre-registered).

    python scripts/benchmarks/stageCL_synthetic.py

Ground-truth distributions over L = 6, F = 5 (the TSS shape) and one larger mixed-cardinality space; every model is
fitted to n samples (n in {5, 10, 20, 50, 200, 1000}) and scored on 2000 held-out samples of the truth by the mean
log-likelihood gain over the product fitted to the same data (nats per architecture), 100 repetitions. Also the KL
to the truth (exact, L = 6), the recovered dependency (pairwise MI of the fitted model on the planted pair) and the
concentration (effective number of architectures 1 / sum p^2) on neutral (uniform) data. Writes
data/benchmarks/analysis/stageCL/synthetic/results_CLS.json.
"""
import itertools
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from benchmarks import contextual as CX  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", "synthetic")
L, F = 6, 5
SP = CX.Space([F] * L)
G_ALL = np.array(list(itertools.product(range(F), repeat=L)), dtype=int)
NS = (5, 10, 20, 50, 200, 1000)
REPS = 100
MODELS = {"PROD": {"model": "product"},
          "CHAIN": {"model": "bayesnet", "graph": "chain", "beta": 2.0},
          "FOREST": {"model": "bayesnet", "graph": "series_forest", "beta": 2.0},
          "CL": {"model": "bayesnet", "graph": "chow_liu", "beta": 2.0},
          "CLS": {"model": "bayesnet", "graph": "chow_liu_struct", "beta": 2.0},
          "CHAIN-G": {"model": "bayesnet", "graph": "chain", "beta": 5.0, "gate": 0.01},
          "FOREST-G": {"model": "bayesnet", "graph": "series_forest", "beta": 5.0, "gate": 0.01},
          "CL-G": {"model": "bayesnet", "graph": "chow_liu", "beta": 5.0, "gate": 0.01},
          "CLS-G": {"model": "bayesnet", "graph": "chow_liu_struct", "beta": 5.0, "gate": 0.01},
          "MIX3": {"model": "mixture", "K": 3},
          "HMM2": {"model": "hmm", "chi": 2},
          "HMM5": {"model": "hmm", "chi": 5}}


def _cond(rng, conc=0.3):
    return rng.dirichlet(np.full(F, conc), size=F)              # (parent value, child value)


def truth(name, rng):
    """Exact joint over G_ALL (and, for the documentation, the planted pairs)."""
    marg = [rng.dirichlet(np.full(F, 2.0)) for _ in range(L)]
    if name == "S-IND":
        p = np.prod([marg[l][G_ALL[:, l]] for l in range(L)], 0)
        return p / p.sum(), []
    if name in ("S-CHAIN", "S-TOPO"):
        g = CX.chain(L) if name == "S-CHAIN" else CX.series_forest(CX.TSS_EDGES)
        tabs = {l: _cond(rng) for l in range(L) if g.parents[l]}
        p = np.ones(len(G_ALL))
        for l in range(L):
            p *= tabs[l][G_ALL[:, g.parents[l][0]], G_ALL[:, l]] if g.parents[l] else marg[l][G_ALL[:, l]]
        return p / p.sum(), [tuple(sorted((g.parents[l][0], l))) for l in range(L) if g.parents[l]]
    if name == "S-LATENT":                                      # 3 clusters of peaked products (multimodal)
        comps = [[rng.dirichlet(np.full(F, 0.2)) for _ in range(L)] for _ in range(3)]
        p = sum(np.prod([c[l][G_ALL[:, l]] for l in range(L)], 0) for c in comps) / 3
        return p / p.sum(), []
    if name == "S-PARITY":                                      # x5 = x0 + x2 + x4 mod F (+ noise): 4th order
        base = np.prod([marg[l][G_ALL[:, l]] for l in range(L - 1)], 0)
        hit = (G_ALL[:, 5] == (G_ALL[:, 0] + G_ALL[:, 2] + G_ALL[:, 4]) % F)
        p = base * np.where(hit, 0.9, 0.1 / (F - 1))
        return p / p.sum(), []
    if name == "S-NEUTRAL":
        return np.full(len(G_ALL), 1.0 / len(G_ALL)), []
    raise ValueError(name)


def draw(p, n, rng):
    return G_ALL[rng.choice(len(G_ALL), size=n, p=p)]


def spurious_sample(p, n, rng):
    """Independent truth, but the training set repeats a few members (as archives with neutral variants do)."""
    k = max(2, n // 4)
    X = draw(p, k, rng)
    return X[rng.randint(0, k, n)]


def one(job):
    name, n, rep = job
    rng = np.random.RandomState(zlib.crc32(f"{name}|{n}|{rep}".encode()))
    tr = "S-IND" if name == "S-SPURIOUS" else name
    p, planted = truth(tr, np.random.RandomState(1000 + rep))
    X = spurious_sample(p, n, rng) if name == "S-SPURIOUS" else draw(p, n, rng)
    test = draw(p, 2000, rng)
    out = {"truth": name, "n": n, "rep": rep}
    for m, spec in MODELS.items():
        t = time.time()
        mod = CX.make_model(spec, SP, X, None, {"edges": CX.TSS_EDGES}, np.random.RandomState(rep))
        q = np.exp(mod.logp(G_ALL))
        out[m] = {"heldout": float(np.mean(mod.logp(test))),
                  "kl": float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(q)))),
                  "neff": float(1.0 / np.sum(q ** 2)),
                  "seconds": time.time() - t}
        if planted:   # recovered dependency: MI of the model's pair marginals on the planted pairs
            mi = []
            for a, b in planted:
                J = np.zeros((F, F))
                np.add.at(J, (G_ALL[:, a], G_ALL[:, b]), q)
                pa, pb = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
                mi.append(float(np.sum(J * np.log(J / (pa @ pb)))))
            out[m]["planted_mi"] = float(np.mean(mi))
    if planted:
        J_true = []
        for a, b in planted:
            J = np.zeros((F, F))
            np.add.at(J, (G_ALL[:, a], G_ALL[:, b]), p)
            pa, pb = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
            J_true.append(float(np.sum(J * np.log(J / (pa @ pb)))))
        out["true_planted_mi"] = float(np.mean(J_true))
    out["true_neff"] = float(1.0 / np.sum(p ** 2))
    return out


def scaling():
    """Fit / sample time and parameters as L and F grow (mixed cardinalities), n = 200 observations."""
    res = []
    for Lx in (6, 20, 60, 150):
        rng = np.random.RandomState(Lx)
        card = list(rng.randint(2, 9, Lx))
        sp = CX.Space(card)
        X = np.stack([rng.randint(0, c, 200) for c in card], 1)
        edges = [(k, k + 1) for k in range(Lx)]          # a sequential DAG of Lx edges (native-like chain)
        for m, spec in {"PROD": {"model": "product"}, "CHAIN": {"model": "bayesnet", "graph": "chain"},
                        "FOREST": {"model": "bayesnet", "graph": "series_forest"},
                        "CL": {"model": "bayesnet", "graph": "chow_liu"},
                        "MIX3": {"model": "mixture", "K": 3}, "HMM2": {"model": "hmm", "chi": 2}}.items():
            t = time.time()
            mod = CX.make_model(spec, sp, X, None, {"edges": edges}, np.random.RandomState(0))
            tf = time.time() - t
            t = time.time()
            S = mod.sample(200, np.random.RandomState(1))
            ts = time.time() - t
            ok = all((S[:, l] < c).all() for l, c in enumerate(card))
            res.append({"L": Lx, "model": m, "n_params": mod.n_params(), "fit_s": tf, "sample_s": ts, "valid": ok})
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    names = ("S-IND", "S-CHAIN", "S-TOPO", "S-LATENT", "S-PARITY", "S-SPURIOUS", "S-NEUTRAL")
    jobs = [(nm, n, r) for nm in names for n in NS for r in range(REPS)]
    with Pool(14) as pool:
        rows = pool.map(one, jobs, chunksize=8)
    summ = {}
    for nm in names:
        for n in NS:
            R = [r for r in rows if r["truth"] == nm and r["n"] == n]
            d = {}
            for m in MODELS:
                gain = np.array([r[m]["heldout"] - r["PROD"]["heldout"] for r in R])
                rng = np.random.RandomState(0)
                bm = gain[rng.randint(0, len(gain), (5000, len(gain)))].mean(1)
                d[m] = {"gain_vs_PROD": float(gain.mean()), "ci95": [float(np.percentile(bm, 2.5)),
                                                                     float(np.percentile(bm, 97.5))],
                        "kl": float(np.mean([r[m]["kl"] for r in R])),
                        "neff": float(np.median([r[m]["neff"] for r in R])),
                        "seconds": float(np.mean([r[m]["seconds"] for r in R]))}
                if "planted_mi" in R[0][m]:
                    d[m]["planted_mi"] = float(np.mean([r[m]["planted_mi"] for r in R]))
            if "true_planted_mi" in R[0]:
                d["true_planted_mi"] = float(np.mean([r["true_planted_mi"] for r in R]))
            d["true_neff"] = float(np.median([r["true_neff"] for r in R]))
            summ[f"{nm}|{n}"] = d
    res = {"label": "CL-S (pre-registered, stageCL_design.md §5)", "summary": summ, "scaling": scaling()}
    with open(os.path.join(OUT, "results_CLS.json"), "w") as f:
        json.dump(res, f, indent=1)
    for k, d in summ.items():
        print(k, {m: (round(v["gain_vs_PROD"], 3), [round(x, 3) for x in v["ci95"]]) for m, v in d.items()
                  if isinstance(v, dict) and m != "PROD"})


if __name__ == "__main__":
    main()
