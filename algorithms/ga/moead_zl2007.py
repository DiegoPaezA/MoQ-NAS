"""MOEA/D as published by Zhang & Li (IEEE TEC 11(6):712-731, 2007), Tchebycheff variant.

Isolated re-implementation for the benchmark layer. The legacy engine
``algorithms/ga/moead.py`` is left untouched: it is used by the native runs
and its historical results stay reproducible. The defects of the legacy
engine, and why this module exists, are documented in
``docs/stages/moead_implementation_audit.md``.

Faithful to the paper (§III-A, steps verified on the published PDF):

- Step 1.2: weight vectors from the simplex lattice with ``H`` divisions,
  ``N = C(H+M-1, M-1)`` vectors summing to 1 (the whole lattice, no
  subsampling); ``B(i)`` = indices of the ``T`` closest weight vectors in
  Euclidean distance (``i`` itself included).
- Step 1.3/1.4: random initial population, ``z`` = best value of each
  objective in the initial population.
- Step 2, for ``i = 1..N`` in order: 2.1 two indexes ``k, l`` drawn at random
  from ``B(i)`` and ONE child from ``x^k, x^l`` by the genetic operators;
  2.3 update of ``z``; 2.4 for each ``j`` in ``B(i)``, ``x^j = y`` if
  ``g(y|lambda^j, z) <= g(x^j|lambda^j, z)``; 2.5 external population of
  non-dominated solutions.
- Steady state: each child is evaluated once, when it is created; the
  population is never re-evaluated. Total requests = N + G*N.

Options (all explicit; none of them is MOEA/D-DE):

- ``normalization``: ``"none"`` (§III, paper default) or ``"population"``
  (§V-G, Eq. 9: ``(f_i - z_i) / (z_i^max - z_i)`` with ``z^max`` the largest
  value of ``f_i`` in the current population);
- ``replacement``: ``"leq"`` (paper, Step 2.4) or ``"lt"`` (pymoo 0.6);
- ``eliminate_duplicates`` (not in the paper; same rule as the NSGA
  baselines in ``benchmarks/dedup.py``): a child whose genotype was already
  evaluated is generated again, at most ``duplicate_retry_limit`` times; the
  last one is then evaluated and counted as a forced duplicate.

There is no neighbour-mating probability delta and no replacement limit nr:
both belong to MOEA/D-DE (Li & Zhang 2009), not to this algorithm.

Everything is in minimisation form inside the core; the benchmark adapter
negates the maximised objectives.
"""
from math import comb

import numpy as np

from algorithms.pareto.reference_dirs import simplex_lattice, to_minimization

NORMALIZATIONS = ("none", "population")
REPLACEMENTS = ("leq", "lt")


def lattice_size(n_obj: int, divisions: int) -> int:
    return comb(int(divisions) + n_obj - 1, n_obj - 1)


def weight_vectors(n_obj: int, divisions: int) -> np.ndarray:
    """Whole simplex lattice (rows sum to 1), in a fixed order."""
    return simplex_lattice(n_obj, int(divisions))


def neighbourhoods(W: np.ndarray, T: int) -> np.ndarray:
    """Indices of the T closest weight vectors (Euclidean), the vector itself first.

    Ties are broken by index (stable sort), so the result is deterministic.
    """
    d = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :T]


def tchebycheff(F: np.ndarray, W: np.ndarray, z: np.ndarray, scale=None) -> np.ndarray:
    """g(x|lambda, z) = max_i lambda_i |f_i - z_i| (row-wise; F and W broadcast).

    ``scale`` (Eq. 9 of the paper) divides ``f - z`` objective-wise.
    """
    diff = np.abs(np.asarray(F, dtype=float) - z)
    if scale is not None:
        diff = diff / scale
    return np.max(W * diff, axis=-1)


def nondominated_mask(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for a in range(n):
        if not keep[a]:
            continue
        dom = np.all(F <= F[a], axis=1) & np.any(F < F[a], axis=1)
        if dom.any():
            keep[a] = False
    return keep


class MOEADCore:
    """Problem-agnostic MOEA/D (Zhang & Li 2007, Tchebycheff).

    ``ops`` provides ``sample(n, rng) -> list``, ``variation(xa, xb, rng) -> x``
    and ``key(x) -> hashable`` (genotype identity, used by duplicate
    elimination). ``evaluate(list_of_x, generation) -> (n, M) array`` returns
    objectives in minimisation form; it may raise to stop the run (budget).
    """

    def __init__(self, n_obj, divisions, T, ops, evaluate, rng, normalization="none",
                 replacement="leq", eliminate_duplicates=False, duplicate_retry_limit=None,
                 external_population=True):
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization={normalization!r}; expected one of {NORMALIZATIONS}")
        if replacement not in REPLACEMENTS:
            raise ValueError(f"replacement={replacement!r}; expected one of {REPLACEMENTS}")
        self.M = int(n_obj)
        self.divisions = int(divisions)
        self.W = weight_vectors(self.M, divisions)
        self.N = len(self.W)
        if not 2 <= int(T) <= self.N:
            raise ValueError(f"neighbourhood size T={T} must be in [2, N={self.N}]")
        self.T = int(T)
        self.B = neighbourhoods(self.W, self.T)
        self.ops, self.evaluate_fn, self.rng = ops, evaluate, rng
        self.normalization, self.replacement = normalization, replacement
        self.eliminate_duplicates = bool(eliminate_duplicates)
        if self.eliminate_duplicates and (duplicate_retry_limit is None or int(duplicate_retry_limit) < 1):
            raise ValueError("eliminate_duplicates needs duplicate_retry_limit >= 1")
        self.duplicate_retry_limit = None if duplicate_retry_limit is None else int(duplicate_retry_limit)
        self.X, self.FV, self.z = None, None, None
        self.generation = 0
        self.evaluations = 0
        self.evaluated = set()       # genotype keys already evaluated
        self.keep_ep = bool(external_population)
        self.EP = []                 # external population (Step 2.5): list of (x, f)
        self.stats = {"replacements": 0, "children": 0, "rejected_children": 0,
                      "forced_duplicates": 0, "initial_redraws": 0}

    # ---- helpers ----

    def _eval(self, xs):
        F = np.asarray(self.evaluate_fn(xs, self.generation), dtype=float).reshape(len(xs), self.M)
        self.evaluations += len(xs)
        for x, f in zip(xs, F):
            self.evaluated.add(self.ops.key(x))
            if self.keep_ep:
                self._update_ep(x, f)
        return F

    def _update_ep(self, x, f):
        """Step 2.5 (identity by genotype: an already archived genotype is not added twice)."""
        k = self.ops.key(x)
        for xe, fe in self.EP:
            if np.all(fe <= f) and (np.any(fe < f) or self.ops.key(xe) == k):
                return
        self.EP = [(xe, fe) for xe, fe in self.EP if not (np.all(f <= fe) and np.any(f < fe))]
        self.EP.append((x, f.copy()))

    def _scale(self):
        if self.normalization == "none":
            return None
        span = self.FV.max(axis=0) - self.z
        return np.where(span > 0, span, 1.0)

    # ---- algorithm ----

    def initialize(self):
        """Steps 1.1-1.4."""
        self.generation = 0
        X = self.ops.sample(self.N, self.rng)
        if self.eliminate_duplicates:
            seen = set()
            for i in range(self.N):
                redraws = 0
                while self.ops.key(X[i]) in seen:
                    if redraws >= self.duplicate_retry_limit * self.N:
                        raise RuntimeError("cannot draw a duplicate-free initial population")
                    X[i] = self.ops.sample(1, self.rng)[0]
                    redraws += 1
                self.stats["initial_redraws"] += redraws
                seen.add(self.ops.key(X[i]))
        self.X = list(X)
        self.FV = self._eval(self.X)
        self.z = self.FV.min(axis=0).copy()

    def _child(self, i):
        tries = 0
        while True:
            k, l = self.rng.choice(self.B[i], size=2, replace=False)
            y = self.ops.variation(self.X[k], self.X[l], self.rng)
            self.stats["children"] += 1
            if not self.eliminate_duplicates or self.ops.key(y) not in self.evaluated:
                return y
            tries += 1
            if tries >= self.duplicate_retry_limit:
                self.stats["forced_duplicates"] += 1
                return y
            self.stats["rejected_children"] += 1

    def step(self, i):
        """Step 2 for subproblem i: one child, one evaluation."""
        y = self._child(i)
        fy = self._eval([y])[0]
        self.z = np.minimum(self.z, fy)                       # Step 2.3
        nb = self.B[i]
        scale = self._scale()
        g_old = tchebycheff(self.FV[nb], self.W[nb], self.z, scale)
        g_new = tchebycheff(fy[None, :], self.W[nb], self.z, scale)
        better = g_new <= g_old if self.replacement == "leq" else g_new < g_old
        for j in nb[better]:                                  # Step 2.4
            self.X[j] = y
            self.FV[j] = fy
        self.stats["replacements"] += int(better.sum())

    def run_generation(self):
        self.generation += 1
        for i in range(self.N):
            self.step(i)

    def run(self, generations):
        if self.X is None:
            self.initialize()
        for _ in range(int(generations)):
            self.run_generation()


# --------------------------------------------------------------------------
# Categorical genotypes (benchmark spaces)
# --------------------------------------------------------------------------

class CategoricalOps:
    """Uniform crossover (one child) and per-gene random-reset mutation.

    The categorical counterparts of the paper's SBX + polynomial mutation: a
    child takes each gene from either parent with probability 1/2 (with
    probability ``crossover_rate``; otherwise it is a copy of ``x^k``), then
    each gene is replaced, with probability ``mutation_rate``, by a different
    symbol drawn uniformly.
    """

    def __init__(self, num_genes, num_symbols, crossover_rate, mutation_rate):
        self.L, self.F = int(num_genes), int(num_symbols)
        self.crossover_rate, self.mutation_rate = float(crossover_rate), float(mutation_rate)

    def sample(self, n, rng):
        return [rng.integers(0, self.F, size=self.L) for _ in range(n)]

    def variation(self, xa, xb, rng):
        if rng.random() < self.crossover_rate:
            y = np.where(rng.random(self.L) < 0.5, xa, xb)
        else:
            y = np.array(xa, copy=True)
        mut = rng.random(self.L) < self.mutation_rate
        if mut.any():
            shift = rng.integers(1, self.F, size=int(mut.sum()))
            y = y.copy()
            y[mut] = (y[mut] + shift) % self.F
        return y

    @staticmethod
    def key(x):
        return tuple(int(v) for v in x)


class MOEADZL2007:
    """Benchmark adapter: same ``eval_func`` contract as the other engines.

    The run issues exactly ``population_size * (num_generations + 1)``
    evaluation requests (initial population + one child per subproblem and
    generation), unless the evaluator stops it (B_dist).
    """

    def __init__(self, eval_func, num_genes, alphabet, objective_names, objective_senses,
                 divisions, neighbourhood_size, crossover_rate, mutation_rate, num_generations,
                 seed, normalization="none", replacement="leq",
                 eliminate_duplicates=False, duplicate_retry_limit=None):
        self.eval_func = eval_func
        self.alphabet = list(alphabet)
        self.objective_names = list(objective_names)
        self.objective_senses = list(objective_senses)
        self.num_generations = int(num_generations)
        self.seed = int(seed)
        self.ops = CategoricalOps(num_genes, len(self.alphabet), crossover_rate, mutation_rate)
        self.core = MOEADCore(len(self.objective_names), divisions, neighbourhood_size, self.ops,
                              self._evaluate, np.random.default_rng(self.seed),
                              normalization=normalization, replacement=replacement,
                              eliminate_duplicates=eliminate_duplicates,
                              duplicate_retry_limit=duplicate_retry_limit,
                              # the adapter keeps every evaluated genotype (_raw), so its
                              # archive is the EP with genotype identity; no second copy
                              external_population=False)
        self.population_size = self.core.N
        self.total_eval = 0
        self.current_gen = 0
        self._raw = {}                # genotype key -> raw objective vector
        self._next_id = {}

    def _evaluate(self, xs, generation):
        self.current_gen = generation
        start = self._next_id.get(generation, 0)
        ids = [f"{generation}_{start + n}" for n in range(len(xs))]
        self._next_id[generation] = start + len(xs)
        nets = [[self.alphabet[int(g)] for g in x] for x in xs]
        res = self.eval_func([{"candidate_id": c} for c in ids], nets, generation=generation)
        if len(res) != len(xs):
            raise RuntimeError("evaluator returned an incomplete batch")
        raw = np.array([[res[c][n] for n in self.objective_names] for c in ids], dtype=float)
        self.total_eval += len(xs)
        for x, r in zip(xs, raw):
            self._raw[self.ops.key(x)] = r
        return to_minimization(raw, self.objective_senses)

    def evolve(self):
        self.core.run(self.num_generations)

    # ---- read-only views used by the runner ----

    @property
    def dedup_stats(self):
        if not self.core.eliminate_duplicates:
            return None
        s = self.core.stats
        return {"candidate_children": s["children"], "rejected_children": s["rejected_children"],
                "forced_duplicates": s["forced_duplicates"], "initial_redraws": s["initial_redraws"]}

    def _archive(self):
        keys = list(self._raw)
        if not keys:
            return [], np.zeros((0, len(self.objective_names)))
        raw = np.array([self._raw[k] for k in keys])
        nd = nondominated_mask(to_minimization(raw, self.objective_senses))
        return [k for k, m in zip(keys, nd) if m], raw[nd]

    @property
    def pareto_global_population(self):
        return np.array(self._archive()[0], dtype=int)

    @property
    def pareto_global_fitnesses(self):
        return self._archive()[1]

    @property
    def pareto_global_ids(self):
        return ["".join(map(str, k)) for k in self._archive()[0]]
