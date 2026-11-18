"""Contextual probabilistic models for MoQ-NAS (Stage CL, docs/stages/stageCL_design.md).

Search-space independent: a ``Space`` has L categorical variables with their own cardinalities ``card[l]`` and an
optional validity mask ``mask(l, partial) -> bool[card[l]]`` applied during (ancestral) sampling. Dependencies are
declared by a ``Graph`` (parents of every variable and a sampling order); graphs are built from the structure of the
space (``structural_relations`` / ``series_forest`` for cell DAGs whose variables are edges), from the encoding order
(``chain``) or learned from data (``chow_liu``, optionally restricted to structurally related pairs).

Models (common interface ``fit(X, w=None)``, ``logp(X)``, ``sample(n, rng)``, ``n_params()``, ``state()`` /
``from_state``):

- ``Product``      independent marginals, p(x) = prod_l p_l(x_l); Laplace pseudo-count ``laplace`` (the S5 rule).
- ``BayesNet``     p(x) = prod_l p_l(x_l | x_pa(l)); every conditional table is backed off to the smoothed marginal:
                   p_l(v | u) = (n_l(u, v) + beta * p_l(v)) / (n_l(u) + beta)  (hierarchical Dirichlet prior with
                   mean p_l and strength beta). Unobserved parent configurations fall back exactly to p_l, and the
                   model is the Product when beta -> inf. Chains and trees are BayesNets with one parent.
- ``Mixture``      latent class model (mixture of products), EM with Dirichlet prior; a single discrete latent.
- ``HMM``          positional hidden-state chain along ``order`` (= non-negative MPS / tensor train of bond chi,
                   Glasser et al. 2019), Baum-Welch with Dirichlet priors; emissions specific to every position.

Nothing here touches the optimizer; ``benchmarks/stageCL.py`` installs the models on the engine. All randomness is
taken from the ``rng`` argument (numpy RandomState / Generator-like with ``random``), never from global state, except
when the caller passes ``np.random`` explicitly.
"""
import itertools

import numpy as np


# --------------------------------------------------------------------------------------------------
# Space and graphs
# --------------------------------------------------------------------------------------------------

class Space:
    """``mask(l, partial)`` may read only variables with a smaller index than l (constraints are declared in the
    encoding order, e.g. the native 'no consecutive pooling' rule). Models whose sampling order is the encoding order
    (product, mixture, HMM, encoding chain) apply it during ancestral sampling (valid by construction, locally
    renormalised); other orders use exact rejection sampling of the unconstrained model (``valid``)."""

    def __init__(self, card, mask=None):
        self.card = [int(c) for c in card]
        self.L = len(self.card)
        self.mask = mask

    def valid(self, x):
        return self.mask is None or all(bool(np.asarray(self.mask(l, x))[x[l]]) for l in range(self.L))

    def allowed(self, l, partial):
        if self.mask is None:
            return None
        m = np.asarray(self.mask(l, partial), dtype=bool)
        return m if m.any() else None


class Graph:
    """parents[l]: tuple of parent variables; order: a topological order (parents before children)."""

    def __init__(self, parents, order=None, name=""):
        self.parents = [tuple(int(p) for p in ps) for ps in parents]
        L = len(self.parents)
        self.order = list(order) if order is not None else _topological(self.parents)
        pos = {v: k for k, v in enumerate(self.order)}
        for l, ps in enumerate(self.parents):
            for p in ps:
                if pos[p] >= pos[l]:
                    raise ValueError(f"order is not topological for edge {p}->{l}")
        if sorted(self.order) != list(range(L)):
            raise ValueError("order must be a permutation of the variables")
        self.name = name

    @property
    def edges(self):
        return [(p, l) for l, ps in enumerate(self.parents) for p in ps]


def _topological(parents):
    L, done, order = len(parents), set(), []
    while len(order) < L:
        progressed = False
        for l in range(L):
            if l not in done and all(p in done for p in parents[l]):
                order.append(l)
                done.add(l)
                progressed = True
        if not progressed:
            raise ValueError("graph has a cycle")
    return order


def independent(L):
    return Graph([()] * L, list(range(L)), "independent")


def chain(L, order=None):
    """First-order chain along ``order`` (default: the encoding order)."""
    order = list(range(L)) if order is None else [int(v) for v in order]
    parents = [()] * L
    for a, b in zip(order[:-1], order[1:]):
        parents[b] = (a,)
    return Graph(parents, order, "chain" if order == sorted(order) else "chain_perm")


def structural_relations(edges):
    """Relation of every pair of variables of a cell DAG whose variables are the edges (src, dst).

    'series' (dst of one = src of the other: consecutive on a computational path), 'source' (same src, parallel
    branches), 'target' (same dst, merged at a node) or 'disjoint' (no shared node)."""
    rel = {}
    for a, b in itertools.combinations(range(len(edges)), 2):
        (s1, t1), (s2, t2) = edges[a], edges[b]
        if t1 == s2 or t2 == s1:
            rel[(a, b)] = "series"
        elif s1 == s2:
            rel[(a, b)] = "source"
        elif t1 == t2:
            rel[(a, b)] = "target"
        else:
            rel[(a, b)] = "disjoint"
    return rel


def series_forest(edges):
    """Information-flow forest of a cell DAG: the parent of edge (s, t) is the incoming edge of s from the closest
    predecessor node (largest source < s). Edges leaving the input node are roots. Sampling order: by (src, dst)."""
    parents = []
    for (s, t) in edges:
        inc = [k for k, (s2, t2) in enumerate(edges) if t2 == s]
        parents.append((max(inc, key=lambda k: edges[k][0]),) if inc else ())
    order = sorted(range(len(edges)), key=lambda k: (edges[k][0], edges[k][1]))
    return Graph(parents, order, "series_forest")


def chow_liu(X, card, w=None, allowed=None, laplace=0.5):
    """Maximum-weight spanning tree on the (smoothed, weighted) pairwise mutual information (Chow & Liu 1968).

    ``allowed``: optional set of pairs (a, b), a < b, that may be linked (e.g. structurally related pairs); without
    an allowed pair the result can be a forest. Root: variable 0 of every component; order: breadth-first."""
    X = np.asarray(X, dtype=int)
    L = X.shape[1]
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    W = np.full((L, L), -np.inf)
    for a, b in itertools.combinations(range(L), 2):
        if allowed is not None and (a, b) not in allowed:
            continue
        W[a, b] = W[b, a] = mutual_information(X[:, a], X[:, b], card[a], card[b], w, laplace)
    # Prim on each component
    in_tree, parents = set(), [()] * L
    order = []
    for root in range(L):
        if root in in_tree:
            continue
        in_tree.add(root)
        order.append(root)
        comp = {root}
        while True:
            best, arg = -np.inf, None
            for u in comp:
                for v in range(L):
                    if v not in in_tree and W[u, v] > best:
                        best, arg = W[u, v], (u, v)
            if arg is None:
                break
            u, v = arg
            parents[v] = (u,)
            in_tree.add(v)
            comp.add(v)
            order.append(v)
    return Graph(parents, order, "chow_liu" if allowed is None else "chow_liu_struct")


def g_test_significant(x, y, fa, fb, w=None, alpha=0.01, n_tests=1):
    """G-test of independence of two categorical columns (G = 2 N MI, chi^2 with (fa-1)(fb-1) d.o.f.), at level
    alpha / n_tests (Bonferroni over the candidate edges). N is the (weighted) number of observations."""
    from scipy.stats import chi2
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    N = float(w.sum())
    if N < 2:
        return False
    G = 2.0 * N * mutual_information(x, y, fa, fb, w, 0.0)
    return bool(G > chi2.ppf(1.0 - alpha / n_tests, (fa - 1) * (fb - 1)))


def mutual_information(x, y, fa, fb, w=None, laplace=0.0):
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    J = np.full((fa, fb), float(laplace))
    np.add.at(J, (np.asarray(x, int), np.asarray(y, int)), w)
    J /= J.sum()
    pa, pb = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    nz = J > 0
    return float(np.sum(J[nz] * np.log(J[nz] / (pa @ pb)[nz])))


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------

def _weights(X, w):
    return np.ones(len(X)) if w is None else np.asarray(w, dtype=float)


def _marginals(X, w, card, laplace):
    out = []
    for l, F in enumerate(card):
        c = np.full(F, float(laplace))
        if len(X):
            np.add.at(c, X[:, l], w)
        out.append(c / c.sum())
    return out


def _with(L, p, u):
    row = np.zeros(L, dtype=int)
    row[p] = u
    return row


def _draw(p, rng, allowed):
    if allowed is not None:
        p = np.where(allowed, p, 0.0)
        if p.sum() <= 0:
            p = allowed.astype(float)
        p = p / p.sum()
    u = rng.random()
    return int(min(np.searchsorted(np.cumsum(p), u * p.sum(), side="right"), len(p) - 1))


def _vdraw(P, rng):
    """Vectorised inverse-CDF draw of one category per row of P (n, F) (rows need not be normalised)."""
    c = np.cumsum(P, axis=1)
    u = rng.random(len(P)) * c[:, -1]
    return np.minimum((c <= u[:, None]).sum(1), P.shape[1] - 1)


class Product:
    kind = "product"

    def __init__(self, space, laplace=1.0):
        self.space, self.laplace = space, float(laplace)
        self.p = [np.full(F, 1.0 / F) for F in space.card]

    def fit(self, X, w=None):
        X = np.asarray(X, dtype=int).reshape(-1, self.space.L)
        self.p = _marginals(X, _weights(X, w), self.space.card, self.laplace)
        return self

    def logp(self, X):
        X = np.asarray(X, dtype=int)
        return sum(np.log(self.p[l][X[:, l]]) for l in range(self.space.L))

    def sample(self, n, rng):
        out = np.zeros((n, self.space.L), dtype=int)
        if self.space.mask is None:
            for l in range(self.space.L):
                out[:, l] = _vdraw(np.tile(self.p[l], (n, 1)), rng)
            return out
        for k in range(n):
            for l in range(self.space.L):
                out[k, l] = _draw(self.p[l], rng, self.space.allowed(l, out[k]))
        return out

    def n_params(self):
        return int(sum(F - 1 for F in self.space.card))

    def state(self):
        return {"kind": self.kind, "laplace": self.laplace, "p": [x.tolist() for x in self.p]}


class BayesNet:
    """Discrete Bayesian network over ``graph`` with conditional tables backed off to the smoothed marginals."""
    kind = "bayesnet"

    def __init__(self, space, graph, laplace=1.0, beta=2.0, gate=None):
        self.space, self.graph = space, graph
        self.laplace, self.beta = float(laplace), float(beta)
        self.gate = None if gate is None else float(gate)     # significance level of the per-edge G-test
        self.active = [tuple(ps) for ps in graph.parents]       # parents kept after the gate
        self.marg = [np.full(F, 1.0 / F) for F in space.card]
        self.counts = [None] * space.L      # dict parent-config -> weighted counts

    def fit(self, X, w=None):
        X = np.asarray(X, dtype=int).reshape(-1, self.space.L)
        w = _weights(X, w)
        self.marg = _marginals(X, w, self.space.card, self.laplace)
        self.active = [tuple(ps) for ps in self.graph.parents]
        if self.gate is not None:
            self.active = [tuple(p for p in ps if g_test_significant(X[:, p], X[:, l], self.space.card[p],
                                                                     self.space.card[l], w, self.gate,
                                                                     n_tests=max(1, len(self.graph.edges))))
                           for l, ps in enumerate(self.graph.parents)]
        for l, ps in enumerate(self.active):
            tab = {}
            if ps:
                for x, wk in zip(X, w):
                    u = tuple(int(x[p]) for p in ps)
                    c = tab.setdefault(u, np.zeros(self.space.card[l]))
                    c[x[l]] += wk
            self.counts[l] = tab
        return self

    def cond(self, l, row):
        ps = self.active[l]
        if not ps:
            return self.marg[l]
        c = self.counts[l].get(tuple(int(row[p]) for p in ps))
        if c is None:
            return self.marg[l]
        return (c + self.beta * self.marg[l]) / (c.sum() + self.beta)

    def table(self, l):
        """Conditional table T[u, v] = p_l(v | parent = u) of a variable with exactly one active parent."""
        (p,) = self.active[l]
        return np.stack([self.cond(l, _with(self.space.L, p, u)) for u in range(self.space.card[p])])

    def logp(self, X):
        X = np.asarray(X, dtype=int)
        out = np.zeros(len(X))
        for l in range(self.space.L):
            ps = self.active[l]
            if not ps:
                out += np.log(self.marg[l][X[:, l]])
            elif len(ps) == 1:
                out += np.log(self.table(l)[X[:, ps[0]], X[:, l]])
            else:
                out += np.array([np.log(self.cond(l, x)[x[l]]) for x in X])
        return out

    def sample(self, n, rng):
        out = np.zeros((n, self.space.L), dtype=int)
        if self.space.mask is None or self.graph.order != list(range(self.space.L)):
            for l in self.graph.order:
                P = np.stack([self.cond(l, row) for row in out]) if self.active[l] else \
                    np.tile(self.marg[l], (n, 1))
                out[:, l] = _vdraw(P, rng)
            if self.space.mask is None:
                return out
            # exact rejection: the sampling order differs from the order in which constraints are declared
            for k in range(n):
                tries = 0
                while not self.space.valid(out[k]):
                    tries += 1
                    if tries > 10000:
                        raise RuntimeError("rejection sampling failed: constraints have negligible mass")
                    row = np.zeros(self.space.L, dtype=int)
                    for l in self.graph.order:
                        row[l] = _draw(self.cond(l, row), rng, None)
                    out[k] = row
            return out
        for k in range(n):
            for l in self.graph.order:
                out[k, l] = _draw(self.cond(l, out[k]), rng, self.space.allowed(l, out[k]))
        return out

    def n_params(self):
        """Nominal free parameters: marginals plus one conditional row per parent configuration."""
        n = 0
        for l, ps in enumerate(self.active):
            n += (self.space.card[l] - 1) * int(np.prod([self.space.card[p] for p in ps]) if ps else 1)
        return int(n)

    def n_observed_configs(self):
        return int(sum(len(t) for t in self.counts if t))

    def state(self):
        return {"kind": self.kind, "laplace": self.laplace, "beta": self.beta, "gate": self.gate,
                "parents": self.graph.parents, "active": self.active,
                "order": self.graph.order, "marg": [m.tolist() for m in self.marg],
                "counts": [{",".join(map(str, u)): c.tolist() for u, c in (t or {}).items()} for t in self.counts]}


class Mixture:
    """Latent class model p(x) = sum_k pi_k prod_l p_kl(x_l); EM with Dirichlet(laplace) priors (MAP)."""
    kind = "mixture"

    def __init__(self, space, K=2, laplace=1.0, n_init=5, iters=100, tol=1e-7, seed=0):
        self.space, self.K, self.laplace = space, int(K), float(laplace)
        self.n_init, self.iters, self.tol, self.seed = int(n_init), int(iters), float(tol), int(seed)
        self.pi = np.full(self.K, 1.0 / self.K)
        self.p = [np.full((self.K, F), 1.0 / F) for F in space.card]

    def _comp_logp(self, X):
        return np.stack([sum(np.log(self.p[l][k, X[:, l]]) for l in range(self.space.L))
                         for k in range(self.K)], 1)

    def fit(self, X, w=None):
        X = np.asarray(X, dtype=int).reshape(-1, self.space.L)
        w = _weights(X, w)
        rng = np.random.RandomState(self.seed)
        best = (-np.inf, None)
        for _ in range(self.n_init):
            R = rng.dirichlet(np.ones(self.K), size=len(X))
            ll_old = -np.inf
            for _ in range(self.iters):
                Nk = (R * w[:, None]).sum(0)
                self.pi = (Nk + 1.0) / (Nk.sum() + self.K)
                for l, F in enumerate(self.space.card):
                    c = np.full((self.K, F), self.laplace)
                    for v in range(F):
                        c[:, v] += (R[X[:, l] == v] * w[X[:, l] == v, None]).sum(0)
                    self.p[l] = c / c.sum(1, keepdims=True)
                A = self._comp_logp(X) + np.log(self.pi)
                m = A.max(1, keepdims=True)
                lse = m[:, 0] + np.log(np.exp(A - m).sum(1))
                R = np.exp(A - lse[:, None])
                ll = float((w * lse).sum())
                if ll - ll_old < self.tol:
                    break
                ll_old = ll
            if ll > best[0]:
                best = (ll, (self.pi.copy(), [x.copy() for x in self.p]))
        self.pi, self.p = best[1]
        return self

    def logp(self, X):
        X = np.asarray(X, dtype=int)
        A = self._comp_logp(X) + np.log(self.pi)
        m = A.max(1, keepdims=True)
        return m[:, 0] + np.log(np.exp(A - m).sum(1))

    def sample(self, n, rng):
        out = np.zeros((n, self.space.L), dtype=int)
        if self.space.mask is None:
            z = _vdraw(np.tile(self.pi, (n, 1)), rng)
            for l in range(self.space.L):
                out[:, l] = _vdraw(self.p[l][z], rng)
            return out
        for k in range(n):
            z = _draw(self.pi, rng, None)
            for l in range(self.space.L):
                out[k, l] = _draw(self.p[l][z], rng, self.space.allowed(l, out[k]))
        return out

    def n_params(self):
        return int(self.K - 1 + self.K * sum(F - 1 for F in self.space.card))

    def state(self):
        return {"kind": self.kind, "K": self.K, "pi": self.pi.tolist(), "p": [x.tolist() for x in self.p]}


class HMM:
    """Positional hidden-state chain along ``order`` (non-negative MPS of bond ``chi``).

    p(x) = sum_z  a_0(z_1) e_1(x_1|z_1) prod_{t>1} T_t(z_t|z_{t-1}) e_t(x_t|z_t), with position-specific transitions
    and emissions; Baum-Welch with Dirichlet(laplace) priors on emissions and Dirichlet(1) on transitions (MAP)."""
    kind = "hmm"

    def __init__(self, space, chi=2, order=None, laplace=1.0, n_init=5, iters=100, tol=1e-7, seed=0):
        self.space, self.chi, self.laplace = space, int(chi), float(laplace)
        self.order = list(range(space.L)) if order is None else list(order)
        self.n_init, self.iters, self.tol, self.seed = int(n_init), int(iters), float(tol), int(seed)
        L, c = space.L, self.chi
        self.a0 = np.full(c, 1.0 / c)
        self.T = [np.full((c, c), 1.0 / c) for _ in range(L)]          # T[t][i, j] = P(z_t = j | z_{t-1} = i)
        self.E = [np.full((c, space.card[self.order[t]]), 1.0 / space.card[self.order[t]]) for t in range(L)]

    def _emis(self, X):
        return [self.E[t][:, X[:, self.order[t]]].T for t in range(self.space.L)]     # (n, chi) each

    def _forward_backward(self, X):
        n, L, c = len(X), self.space.L, self.chi
        B = self._emis(X)
        al, sc = np.zeros((L, n, c)), np.zeros((L, n))
        a = self.a0[None, :] * B[0]
        sc[0] = a.sum(1)
        al[0] = a / sc[0][:, None]
        for t in range(1, L):
            a = np.einsum("ni,ij->nj", al[t - 1], self.T[t]) * B[t]
            sc[t] = a.sum(1)
            al[t] = a / sc[t][:, None]
        be = np.ones((L, n, c))
        for t in range(L - 2, -1, -1):
            be[t] = np.einsum("nj,ij->ni", B[t + 1] * be[t + 1], self.T[t + 1]) / sc[t + 1][:, None]
        return al, be, sc, B

    def fit(self, X, w=None):
        X = np.asarray(X, dtype=int).reshape(-1, self.space.L)
        w = _weights(X, w)
        rng = np.random.RandomState(self.seed)
        L, c = self.space.L, self.chi
        best = (-np.inf, None)
        for _ in range(self.n_init):
            self.a0 = rng.dirichlet(np.ones(c))
            self.T = [rng.dirichlet(np.ones(c), size=c) for _ in range(L)]
            self.E = [rng.dirichlet(np.ones(self.space.card[self.order[t]]), size=c) for t in range(L)]
            ll_old = -np.inf
            for _ in range(self.iters):
                al, be, sc, B = self._forward_backward(X)
                ll = float((w * np.log(sc).sum(0)).sum())
                gam = al * be
                self.a0 = ((w[:, None] * gam[0]).sum(0) + 1.0)
                self.a0 /= self.a0.sum()
                for t in range(L):
                    v = X[:, self.order[t]]
                    cnt = np.full((c, self.space.card[self.order[t]]), self.laplace)
                    for s in range(c):
                        np.add.at(cnt[s], v, w * gam[t][:, s])
                    self.E[t] = cnt / cnt.sum(1, keepdims=True)
                    if t > 0:
                        xi = (al[t - 1][:, :, None] * self.T[t][None] * (B[t] * be[t])[:, None, :]
                              / sc[t][:, None, None])
                        Tn = (w[:, None, None] * xi).sum(0) + 1.0
                        self.T[t] = Tn / Tn.sum(1, keepdims=True)
                if ll - ll_old < self.tol:
                    break
                ll_old = ll
            if ll > best[0]:
                best = (ll, (self.a0.copy(), [x.copy() for x in self.T], [x.copy() for x in self.E]))
        self.a0, self.T, self.E = best[1]
        return self

    def logp(self, X):
        X = np.asarray(X, dtype=int)
        _, _, sc, _ = self._forward_backward(X)
        return np.log(sc).sum(0)

    def sample(self, n, rng):
        out = np.zeros((n, self.space.L), dtype=int)
        if self.space.mask is None:
            z = _vdraw(np.tile(self.a0, (n, 1)), rng)
            for t in range(self.space.L):
                if t > 0:
                    z = _vdraw(self.T[t][z], rng)
                out[:, self.order[t]] = _vdraw(self.E[t][z], rng)
            return out
        for k in range(n):
            z = _draw(self.a0, rng, None)
            for t in range(self.space.L):
                if t > 0:
                    z = _draw(self.T[t][z], rng, None)
                l = self.order[t]
                out[k, l] = _draw(self.E[t][z], rng, self.space.allowed(l, out[k]))
        return out

    def n_params(self):
        c = self.chi
        return int((c - 1) + (self.space.L - 1) * c * (c - 1) + c * sum(F - 1 for F in self.space.card))

    def state(self):
        return {"kind": self.kind, "chi": self.chi, "order": self.order, "a0": self.a0.tolist(),
                "T": [x.tolist() for x in self.T], "E": [x.tolist() for x in self.E]}


# --------------------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------------------

def permute_columns(X, rng):
    """Destroys the dependence between variables while keeping every marginal (control)."""
    X = np.array(X, copy=True)
    for l in range(X.shape[1]):
        X[:, l] = X[rng.permutation(len(X)), l]
    return X


def exact_distribution(model, space):
    """Full joint table (small spaces only), for normalisation tests."""
    G = np.array(list(itertools.product(*[range(F) for F in space.card])), dtype=int)
    return G, np.exp(model.logp(G))


def make_model(spec, space, X=None, w=None, structure=None, rng=None):
    """Factory from a configuration dict {model: product|bayesnet|mixture|hmm, graph: ..., beta, laplace, K, chi}.

    ``structure``: {'edges': [(src, dst), ...]} of a cell DAG (variables = edges), needed by structural graphs."""
    kind = spec["model"]
    lap = float(spec.get("laplace", 1.0))
    if kind == "product":
        m = Product(space, lap)
    elif kind == "bayesnet":
        g = spec["graph"]
        if g == "chain":
            graph = chain(space.L, spec.get("order"))
        elif g == "chain_random":
            graph = chain(space.L, (rng or np.random).permutation(space.L))
        elif g == "series_forest":
            graph = series_forest(structure["edges"])
        elif g in ("chow_liu", "chow_liu_struct"):
            allowed = None
            if g == "chow_liu_struct":
                allowed = {p for p, r in structural_relations(structure["edges"]).items() if r != "disjoint"}
            graph = chow_liu(X, space.card, w, allowed, float(spec.get("mi_laplace", 0.5)))
        elif g == "independent":
            graph = independent(space.L)
        else:
            raise ValueError(f"unknown graph {g}")
        m = BayesNet(space, graph, lap, float(spec.get("beta", 2.0)), spec.get("gate"))
    elif kind == "mixture":
        m = Mixture(space, int(spec.get("K", 2)), lap, seed=int(spec.get("seed", 0)))
    elif kind == "hmm":
        m = HMM(space, int(spec.get("chi", 2)), spec.get("order"), lap, seed=int(spec.get("seed", 0)))
    else:
        raise ValueError(f"unknown model {kind}")
    if X is not None:
        m.fit(X, w)
    return m


def effective_size(model, space, max_configs=200000):
    """1 / sum_x p(x)^2 (effective number of architectures) by enumeration; None for spaces that are too large.
    Product: closed form prod_l 1 / sum_v p_l(v)^2."""
    if isinstance(model, Product):
        return float(np.prod([1.0 / np.sum(p ** 2) for p in model.p]))
    if np.prod(space.card, dtype=float) > max_configs:
        return None
    _, p = exact_distribution(model, space)
    return float(1.0 / np.sum(p ** 2))


# TSS / NAS-Bench-201 cell: genes in the order of the architecture string |op~0|+|op~0|op~1|+|op~0|op~1|op~2|
TSS_EDGES = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
