"""Stage 4D.1 (offline only): landscape interactions and dependence models over a full categorical factorial.

Nothing here is used by the search. Genotypes are integer arrays (n, L) with values in 0..F-1; a full factorial
is indexed by ``index(G, F) = sum_l G[:, l] F^(L-1-l)``.

- ``anova_shares``: exact functional ANOVA (variance share by interaction order and per gene pair).
- ``fit_product`` / ``fit_chow_liu`` / ``fit_mixture``: sampling models of a target set (MLE with Dirichlet
  smoothing ``alpha``), ``logp(model, X)`` for any genotypes.
- ``cv_heldout``: K-fold held-out log-likelihood and probability of every target point under each model.
- ``sign_epistasis``: double-mutant squares around base genotypes.
"""
import itertools

import numpy as np


def index(G, F):
    G = np.asarray(G, dtype=np.int64)
    return G @ (F ** np.arange(G.shape[1] - 1, -1, -1, dtype=np.int64))


def full_factorial(L, F):
    return np.array(list(itertools.product(range(F), repeat=L)), dtype=int)


def to_cube(y, G, F):
    """Values ``y`` of genotypes ``G`` (a complete factorial in any order) as an L-dimensional cube."""
    L = G.shape[1]
    Y = np.empty(F ** L)
    Y[index(G, F)] = np.asarray(y, float)
    return Y.reshape((F,) * L)


def anova_effects(Y):
    """Möbius decomposition of a full-factorial cube into orthogonal effects, one per subset of genes."""
    L = Y.ndim
    eff = {}
    for k in range(L + 1):
        for S in itertools.combinations(range(L), k):
            axes = tuple(i for i in range(L) if i not in S)
            f = Y.mean(axis=axes, keepdims=True) if axes else Y.copy()
            for T, e in eff.items():
                if set(T) < set(S):
                    f = f - e
            eff[S] = f
    return eff


def anova_shares(Y):
    """Variance share by interaction order (1..L) and per pair; additive approximation (mean + main effects)."""
    L = Y.ndim
    eff = anova_effects(Y)
    tot = Y.var()
    var = {S: float(np.broadcast_to(e, Y.shape).var()) for S, e in eff.items() if S}
    order = {k: (sum(v for S, v in var.items() if len(S) == k) / tot if tot > 0 else 0.0) for k in range(1, L + 1)}
    pair = np.zeros((L, L))
    for (a, b), v in ((S, v) for S, v in var.items() if len(S) == 2):
        pair[a, b] = pair[b, a] = v / tot if tot > 0 else 0.0
    additive = sum(np.broadcast_to(eff[S], Y.shape) for S in eff if len(S) <= 1)
    return {"order": order, "pair": pair, "additive": np.asarray(additive)}


def additive_values(y, G, F):
    """Exact main-effects approximation of ``y`` over the complete factorial ``G`` (same row order)."""
    A = anova_shares(to_cube(y, G, F))["additive"].reshape(-1)
    return A[index(G, F)]


# ---------------------------------------------------------------- models --

def fit_product(X, F, alpha=0.5):
    X = np.asarray(X, int)
    P = np.stack([np.bincount(X[:, l], minlength=F) for l in range(X.shape[1])]).astype(float) + alpha
    return {"kind": "product", "P": P / P.sum(1, keepdims=True)}


def capped_mode(X, F, max_prob=0.9):
    """Fixed point of the engine's winner-takes-all update for a stationary target: max_prob on each mode."""
    M = fit_product(X, F, alpha=0.0)["P"]
    P = np.full_like(M, (1 - max_prob) / (F - 1))
    P[np.arange(M.shape[0]), M.argmax(1)] = max_prob
    return {"kind": "product", "P": P}


def _mi_counts(x, y, F):
    J = np.zeros((F, F))
    np.add.at(J, (x, y), 1)
    J /= J.sum()
    px, py = J.sum(1), J.sum(0)
    nz = J > 0
    return float((J[nz] * np.log(J[nz] / np.outer(px, py)[nz])).sum())


def mi_matrix(X, F):
    X = np.asarray(X, int)
    L = X.shape[1]
    M = np.zeros((L, L))
    for a, b in itertools.combinations(range(L), 2):
        M[a, b] = M[b, a] = _mi_counts(X[:, a], X[:, b], F)
    return M


def max_spanning_tree(W):
    """Prim on a symmetric weight matrix; returns parent array (root 0 has parent -1)."""
    L = W.shape[0]
    parent, inside = -np.ones(L, int), {0}
    best = W[0].copy()
    src = np.zeros(L, int)
    while len(inside) < L:
        cand = [(best[j], -j) for j in range(L) if j not in inside]
        _, mj = max(cand)
        j = -mj
        inside.add(j)
        parent[j] = src[j]
        for k in range(L):
            if k not in inside and W[j, k] > best[k]:
                best[k], src[k] = W[j, k], j
    return parent


def fit_chow_liu(X, F, alpha=0.5):
    X = np.asarray(X, int)
    L = X.shape[1]
    parent = max_spanning_tree(mi_matrix(X, F))
    tables = []
    for c in range(L):
        if parent[c] < 0:
            t = np.bincount(X[:, c], minlength=F).astype(float) + alpha
            tables.append(t / t.sum())
        else:
            T = np.zeros((F, F)) + alpha
            np.add.at(T, (X[:, parent[c]], X[:, c]), 1)
            tables.append(T / T.sum(1, keepdims=True))
    return {"kind": "chow_liu", "parent": parent, "tables": tables}


def fit_mixture(X, F, K, alpha=0.5, n_init=10, iters=200, seed=0, tol=1e-8):
    """EM for a mixture of K products (MAP with Dirichlet(alpha + 1) per component)."""
    X = np.asarray(X, int)
    n, L = X.shape
    rng = np.random.default_rng(seed)
    onehot = np.zeros((n, L, F))
    onehot[np.arange(n)[:, None], np.arange(L)[None, :], X] = 1
    best = None
    for _ in range(n_init):
        R = rng.dirichlet(np.ones(K), size=n)
        prev = -np.inf
        for _ in range(iters):
            w = (R.sum(0) + 1e-12) / n
            P = np.einsum("nk,nlf->klf", R, onehot) + alpha
            P /= P.sum(-1, keepdims=True)
            lp = np.log(w)[None, :] + np.einsum("nlf,klf->nk", onehot, np.log(P))
            m = lp.max(1, keepdims=True)
            ll = float((m[:, 0] + np.log(np.exp(lp - m).sum(1))).sum())
            R = np.exp(lp - m)
            R /= R.sum(1, keepdims=True)
            if ll - prev < tol:
                break
            prev = ll
        if best is None or ll > best[0]:
            best = (ll, w, P)
    return {"kind": "mixture", "w": best[1], "P": best[2]}


def logp(model, X):
    X = np.asarray(X, int)
    L = X.shape[1]
    if model["kind"] == "product":
        return np.log(model["P"][np.arange(L)[None, :], X]).sum(1)
    if model["kind"] == "chow_liu":
        out = np.zeros(len(X))
        for c, (p, t) in enumerate(zip(model["parent"], model["tables"])):
            out += np.log(t[X[:, c]] if p < 0 else t[X[:, p], X[:, c]])
        return out
    if model["kind"] == "mixture":
        lp = np.log(model["w"])[None, :] + np.stack(
            [np.log(Pk[np.arange(L)[None, :], X]).sum(1) for Pk in model["P"]], axis=1)
        m = lp.max(1, keepdims=True)
        return m[:, 0] + np.log(np.exp(lp - m).sum(1))
    raise ValueError(model["kind"])


def cv_heldout(X, F, fitters, folds=10, reps=5, seed=0):
    """Held-out log p of every point of X under each model (mean over repeats of K-fold CV)."""
    X = np.asarray(X, int)
    n = len(X)
    k = min(folds, n)
    rng = np.random.default_rng(seed)
    out = {name: np.zeros(n) for name in fitters}
    for _ in range(reps):
        perm = rng.permutation(n)
        for f in range(k):
            test = perm[f::k]
            train = np.setdiff1d(perm, test)
            for name, fit in fitters.items():
                out[name][test] += logp(fit(X[train]), X[test]) / reps
    return out


def boot_ci_mean(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ci_ratio_of_means(a, b, n=5000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


# ------------------------------------------------------------ dependence --

def mi_permutation(X, F, n_perm=1000, seed=0):
    """Observed MI matrix, mean null and one-sided p-values (columns shuffled independently)."""
    X = np.asarray(X, int)
    rng = np.random.default_rng(seed)
    obs = mi_matrix(X, F)
    L = X.shape[1]
    ge, acc = np.zeros((L, L)), np.zeros((L, L))
    for _ in range(n_perm):
        m = mi_matrix(np.column_stack([rng.permutation(X[:, l]) for l in range(L)]), F)
        acc += m
        ge += m >= obs - 1e-12
    return obs, acc / n_perm, (ge + 1) / (n_perm + 1)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pointwise_share(X, a, b, F, cells):
    """Share of sum |pointwise MI| of pair (a, b) carried by the joint cells (i, j) with ``cells(i, j)`` true."""
    J = np.zeros((F, F))
    np.add.at(J, (np.asarray(X)[:, a], np.asarray(X)[:, b]), 1)
    J /= J.sum()
    px, py = J.sum(1), J.sum(0)
    tot = part = 0.0
    for i in range(F):
        for j in range(F):
            if J[i, j] > 0:
                c = abs(J[i, j] * np.log(J[i, j] / (px[i] * py[j])))
                tot += c
                part += c if cells(i, j) else 0.0
    return part / tot if tot > 0 else 0.0


def total_correlation(X, F):
    X = np.asarray(X, int)
    _, cnt = np.unique(X, axis=0, return_counts=True)
    p = cnt / cnt.sum()
    H = float(-(p * np.log(p)).sum())
    M = fit_product(X, F, alpha=0.0)["P"]
    Hm = float(-(np.where(M > 0, M * np.log(np.where(M > 0, M, 1)), 0)).sum())
    return Hm - H


# ------------------------------------------------------------- epistasis --

def sign_epistasis(cube, bases, tau, structural=None):
    """Double-mutant squares around each base genotype.

    For genes a < b and alternative ops o1 != x_a, o2 != x_b: f00, f10, f01, f11. Sign epistasis on a: the effect
    of a has opposite signs with b = x_b and b = o2, both |effects| > tau (and the same for b). ``structural(sq)``
    (optional) classifies a square from its 4 genotypes. Returns counts.
    """
    F, L = cube.shape[0], cube.ndim
    flat = cube.reshape(-1)
    w = F ** np.arange(L - 1, -1, -1)
    out = {"squares": 0, "sign": 0, "reciprocal": 0, "sign_structural": 0, "abs_eps": 0.0, "abs_single": 0.0}
    for x in np.asarray(bases, int):
        ix = int(x @ w)
        f00 = flat[ix]
        for a, b in itertools.combinations(range(L), 2):
            for o1 in range(F):
                if o1 == x[a]:
                    continue
                for o2 in range(F):
                    if o2 == x[b]:
                        continue
                    i10 = ix + (o1 - x[a]) * w[a]
                    i01 = ix + (o2 - x[b]) * w[b]
                    i11 = i10 + (o2 - x[b]) * w[b]
                    f10, f01, f11 = flat[i10], flat[i01], flat[i11]
                    da0, da1 = f10 - f00, f11 - f01
                    db0, db1 = f01 - f00, f11 - f10
                    sa = (da0 * da1 < 0) and min(abs(da0), abs(da1)) > tau
                    sb = (db0 * db1 < 0) and min(abs(db0), abs(db1)) > tau
                    out["squares"] += 1
                    out["abs_eps"] += abs(f11 - f10 - f01 + f00)
                    out["abs_single"] += (abs(da0) + abs(db0)) / 2
                    if sa or sb:
                        out["sign"] += 1
                        out["reciprocal"] += int(sa and sb)
                        if structural is not None:
                            g = [x.copy() for _ in range(4)]
                            g[1][a] = o1
                            g[2][b] = o2
                            g[3][a], g[3][b] = o1, o2
                            out["sign_structural"] += int(structural(g, (a, b), (o1, o2)))
    return out
