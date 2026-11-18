# algorithms/ga/moead.py
"""MOEA/D (Zhang & Li, IEEE TEC 11(6):712-731, 2007) for the MoQ-NAS engines.

Same contract as MOQNAS and NSGA-II/III: ``eval_func(decoded_params,
decoded_nets, generation)``, the GA-family genotype (discrete genes plus
optional continuous genes), the external Pareto archive of NSGA2
(``archive_source`` survivors|evaluated, ``archive_identity`` id|genotype),
checkpoint/resume, and the benchmark layer (``benchmarks/variants.py``).

Algorithm (paper, section III-A; verified on the published PDF):

- Step 1: weight vectors = the whole simplex lattice with H divisions,
  N = C(H+M-1, M-1), rows summing to 1 (``population_size`` must be a lattice
  size; H is deduced from N when ``divisions`` is None); B(i) = indices of the
  T closest weight vectors (Euclidean, i itself first); random initial
  population, evaluated once; z = best value of each objective.
- Step 2, for i = 1..N: two parents drawn from B(i); ONE child (uniform
  crossover at ``crossover_rate``, then the GA family's ``mutation_strategy``;
  continuous genes: arithmetic blend + Gaussian mutation); the child is
  evaluated once; z is updated; every j in B(i) with
  g(child|lambda_j, z) <= g(x_j|lambda_j, z) is replaced by the child.
- The population is never re-evaluated: a run of G generations issues G*N
  evaluation requests (generation 0 = initial population), as NSGA-II/III.

Options (explicit; the paper's choice is the default):

- ``scalar_method``: ``tchebycheff`` (paper, Eq. 6) or ``weighted_sum``;
- ``normalization``: ``none`` (section III) or ``population`` (section V-G,
  Eq. 9: (f_i - z_i) / (z_i^max - z_i), z^max = largest f_i in the population);
- ``replacement``: ``leq`` (paper, Step 2.4) or ``lt`` (pymoo);
- ``evaluation``: ``steady`` (paper: one evaluation call per child) or
  ``batch`` (the N children of a generation are bred from the population at
  its start and evaluated in one call, so native training runs in parallel;
  z and the neighbours are then updated child by child in order);
- ``eliminate_duplicates`` / ``duplicate_retry_limit`` (not in the paper; the
  same rule as ``benchmarks/dedup.py`` for NSGA and MOQNAS): a child whose
  discrete genotype was already evaluated is bred again, at most
  ``duplicate_retry_limit`` times, then evaluated anyway and counted as a
  forced duplicate.

There is no neighbour-mating probability delta and no replacement limit nr:
both belong to MOEA/D-DE (Li & Zhang 2009). The implementation used before
2026-11-16 (re-evaluated the whole population every generation) is in the git
history; see docs/stages/moead_implementation_audit.md.
"""
import numpy as np

from .nsga2 import NSGA2
from algorithms.pareto import to_minimization
from algorithms.ga.moead_zl2007 import lattice_size, neighbourhoods, weight_vectors

SCALAR_METHODS = ("tchebycheff", "weighted_sum")
NORMALIZATIONS = ("none", "population")
REPLACEMENTS = ("leq", "lt")
EVALUATIONS = ("steady", "batch")


class MOEAD(NSGA2):
    """MOEA/D with the evaluation, logging, archive and checkpoint machinery of NSGA2."""

    def __init__(self,
                 eval_func,
                 experiment_path,
                 objectives,
                 log_file,
                 log_level,
                 data_file,
                 use_cache=False,
                 divisions=None,              # lattice divisions H (deduced from N if None)
                 T=20,                        # neighbourhood size
                 scalar_method="tchebycheff",
                 normalization="none",
                 replacement="leq",
                 evaluation="steady",
                 eliminate_duplicates=False,
                 duplicate_retry_limit=None):
        super().__init__(eval_func, experiment_path, objectives,
                         log_file, log_level, data_file, use_cache)
        for name, value, allowed in (("scalar_method", scalar_method, SCALAR_METHODS),
                                     ("normalization", normalization, NORMALIZATIONS),
                                     ("replacement", replacement, REPLACEMENTS),
                                     ("evaluation", evaluation, EVALUATIONS)):
            if value not in allowed:
                raise ValueError(f"MOEA/D {name}={value!r}; expected one of {allowed}")
        if eliminate_duplicates and (duplicate_retry_limit is None or int(duplicate_retry_limit) < 1):
            raise ValueError("eliminate_duplicates needs duplicate_retry_limit >= 1")
        if not eliminate_duplicates and duplicate_retry_limit is not None:
            raise ValueError("duplicate_retry_limit only applies with eliminate_duplicates")
        self.divisions = divisions
        self.T = int(T)
        self.scalar_method = scalar_method
        self.normalization = normalization
        self.replacement = replacement
        self.evaluation = evaluation
        self.eliminate_duplicates = bool(eliminate_duplicates)
        self.duplicate_retry_limit = None if duplicate_retry_limit is None else int(duplicate_retry_limit)

        self.weights = None     # (N, M), rows sum to 1
        self.neighbors = None   # (N, T)
        self.z = None           # ideal point (M,), minimisation form
        self.replacements = 0
        self._evaluated_keys = set()
        # Identity used by the duplicate elimination: the genotype (NSS-0 installs the canonical arch_id).
        self._dedup_key = tuple
        self.dedup_stats = ({"generations": 0, "candidate_children": 0, "rejected_children": 0,
                             "forced_duplicates": 0, "initial_redraws": 0}
                            if self.eliminate_duplicates else None)
        self._M = len(objectives) if objectives else None

    # ---------- weights and neighbourhoods (Step 1.1-1.2) ----------

    def _init_weights_and_neighbors(self):
        N, M = self.population_size, self._M
        if self.divisions is None:
            H = 1
            while lattice_size(M, H) < N:
                H += 1
        else:
            H = int(self.divisions)
        if lattice_size(M, H) != N:
            raise ValueError(f"MOEA/D uses the whole simplex lattice: population_size={N} must equal "
                             f"C(H+M-1, M-1) (H={H}, M={M} gives {lattice_size(M, H)})")
        if not 2 <= self.T <= N:
            raise ValueError(f"MOEA/D neighbourhood size T={self.T} must be in [2, population_size={N}]")
        self.divisions = H
        self.weights = weight_vectors(M, H)
        self.neighbors = neighbourhoods(self.weights, self.T)

    # ---------- scalarization ----------

    def _values(self, F_min, W):
        """g(x|lambda, z) of minimisation-form objectives ``F_min`` under weights ``W`` (row-wise)."""
        diff = F_min - self.z
        if self.normalization == "population":
            span = to_minimization(self.fitnesses, self.objective_senses).max(axis=0) - self.z
            diff = diff / np.where(span > 0, span, 1.0)
        if self.scalar_method == "weighted_sum":
            return np.sum(W * diff, axis=-1)
        return np.max(W * np.abs(diff), axis=-1)

    # ---------- lifecycle ----------

    def initialize_ga(self, *args, **kwargs):
        super().initialize_ga(*args, **kwargs)
        if self._M is None:
            self._M = len(self.objectives)
        self._init_weights_and_neighbors()
        if self.eliminate_duplicates:
            self._dedup_initial_population()
        # The initial population is evaluated once, in evolve(), so a resumed
        # run never evaluates it again.

    def _dedup_initial_population(self):
        seen = set()
        for i in range(len(self.population)):
            redraws = 0
            while self._dedup_key(self.population[i]) in seen:
                if redraws >= self.duplicate_retry_limit * len(self.population):
                    raise RuntimeError("cannot draw a duplicate-free initial population")
                self.population[i] = np.random.randint(0, len(self.fn_list), size=self.population.shape[1])
                redraws += 1
            self.dedup_stats["initial_redraws"] += redraws
            seen.add(self._dedup_key(self.population[i]))

    def generate_offspring(self):
        raise RuntimeError("MOEA/D breeds and evaluates child by child in _generation()")

    # ---------- Step 2 ----------

    def _breed_once(self, i):
        p1, p2 = np.random.choice(self.neighbors[i], size=2, replace=False)
        d1, d2 = self.population[p1], self.population[p2]
        c1, c2 = self.pop_params[p1], self.pop_params[p2]
        if np.random.rand() < self.crossover_rate:
            disc = np.where(np.random.rand(*d1.shape) < 0.5, d1, d2)
            alpha = np.random.rand()
            cont = alpha * c1 + (1 - alpha) * c2
        else:
            disc, cont = d1.copy(), c1.copy()
        return self.mutate(disc), self._mutate_cont(np.array(cont))

    def _breed(self, i, pending=()):
        """One child for subproblem i (with duplicate elimination when enabled)."""
        if not self.eliminate_duplicates:
            return self._breed_once(i)
        for attempt in range(self.duplicate_retry_limit):
            disc, cont = self._breed_once(i)
            self.dedup_stats["candidate_children"] += 1
            key = self._dedup_key(disc)
            if key not in self._evaluated_keys and key not in pending:
                return disc, cont
            if attempt < self.duplicate_retry_limit - 1:
                self.dedup_stats["rejected_children"] += 1
        self.dedup_stats["forced_duplicates"] += 1
        return disc, cont

    def _evaluate_children(self, discs, conts, owners):
        """Evaluate children once. Their candidate IDs are the subproblem indices,
        so model directories are ``{gen}_{i}`` as for the other engines; results
        keyed by position (native evaluator, cache) or by candidate_id
        (benchmark evaluator) are both accepted."""
        pop, params = self.population, self.pop_params
        self.population = np.array(discs)
        self.pop_params = np.array(conts).reshape(len(discs), -1)
        decoded_nets, decoded_params = self.decode_pop()
        for dp, i in zip(decoded_params, owners):
            dp['candidate_id'] = int(i)
        evaluate = self.eval_func

        def by_position(dps, dns, generation=None):
            res = evaluate(dps, dns, generation=generation)
            return {k: res[k] if k in res else res[dp['candidate_id']] for k, dp in enumerate(dps)
                    if k in res or dp['candidate_id'] in res}
        self.eval_func = by_position
        try:
            fits = self._evaluate_without_cache_with_registry(decoded_params, decoded_nets, self.population)
        finally:
            self.eval_func = evaluate
            children = self.population
            self.population, self.pop_params = pop, params
        ids = [f"{self.current_gen}_{i}" for i in owners]
        self._record_evaluated(children, fits, ids)
        self._evaluated_keys.update(self._dedup_key(c) for c in children)
        return fits, ids

    def _update(self, i, disc, cont, fit, cid):
        """Steps 2.3-2.4 for the child of subproblem i."""
        f_min = to_minimization(fit[None, :], self.objective_senses)[0]
        self.z = np.minimum(self.z, f_min)
        nb = self.neighbors[i]
        old = self._values(to_minimization(self.fitnesses[nb], self.objective_senses), self.weights[nb])
        new = self._values(f_min[None, :], self.weights[nb])
        better = new <= old if self.replacement == "leq" else new < old
        for j in nb[better]:
            self.population[j] = disc
            self.pop_params[j] = cont
            self.fitnesses[j, :] = fit
            self.population_ids[j] = cid
        self.replacements += int(better.sum())

    def _generation(self):
        N = self.population_size
        if self.dedup_stats is not None:
            self.dedup_stats["generations"] += 1
        if self.evaluation == "steady":
            for i in range(N):
                disc, cont = self._breed(i)
                fits, ids = self._evaluate_children([disc], [cont], [i])
                self._update(i, disc, cont, fits[0], ids[0])
        else:
            kids, pending = [], set()
            for i in range(N):
                disc, cont = self._breed(i, pending)
                pending.add(self._dedup_key(disc))
                kids.append((disc, cont))
            fits, ids = self._evaluate_children([k[0] for k in kids], [k[1] for k in kids], list(range(N)))
            for i, (disc, cont) in enumerate(kids):
                self._update(i, disc, cont, fits[i], ids[i])

    def evolve(self):
        self.logger.info("Starting MOEA/D: N=%d, T=%d, H=%d, %s, normalization=%s, replacement=%s, "
                         "evaluation=%s, eliminate_duplicates=%s", self.population_size, self.T,
                         self.divisions, self.scalar_method, self.normalization, self.replacement,
                         self.evaluation, self.eliminate_duplicates)
        if getattr(self, '_resumed', False):
            self.logger.info("Resuming MOEA/D after completed generation %d.", self.current_gen)
            self.population_ids = list(self.population_ids)
            self.current_gen += 1
        else:
            self.current_gen = 0
            self.fitnesses = self.evaluate_population()                    # Step 1.3, once
            self.population_ids = [f"0_{i}" for i in range(self.population_size)]
            self._record_evaluated(self.population, self.fitnesses, self.population_ids)
            self._evaluated_keys.update(self._dedup_key(x) for x in self.population)
            self.z = to_minimization(self.fitnesses, self.objective_senses).min(axis=0)   # Step 1.4
            self.best_so_far = np.max(self.fitnesses[:, 0])
            self.last_best_so_far = self.best_so_far
            self.current_gen = 1
        while self.current_gen < self.num_generations:
            self._generation()
            self.go_next_gen()          # archive, history, checkpoint; current_gen += 1
            if self.early_stopping and self.check_early_stopping():
                break
        return self.pareto_global_population, self.pareto_global_fitnesses

    # ---- Checkpoint hooks ----

    def _checkpoint_config_block(self) -> dict:
        b = super()._checkpoint_config_block()
        b.update({
            'moead_version': 'zl2007',          # checkpoints of the pre-2026-11-16 engine are refused
            'ref_divisions': self.divisions,
            'moead_T': self.T,
            'scalar_method': self.scalar_method,
            'moead_normalization': self.normalization,
            'moead_replacement': self.replacement,
            'moead_evaluation': self.evaluation,
            'eliminate_duplicates': self.eliminate_duplicates,
            'duplicate_retry_limit': self.duplicate_retry_limit,
        })
        return b

    def _checkpoint_state(self) -> dict:
        s = super()._checkpoint_state()
        s.update({'z': self.z, 'weights': self.weights, 'neighbors': self.neighbors,
                  'replacements': self.replacements, 'evaluated_keys': self._evaluated_keys,
                  'dedup_stats': self.dedup_stats})
        return s

    def _restore_state(self, s: dict) -> None:
        super()._restore_state(s)
        self.z = s['z']
        self.weights = s['weights']
        self.neighbors = s['neighbors']
        self.replacements = s['replacements']
        self._evaluated_keys = s['evaluated_keys']
        self.dedup_stats = s['dedup_stats']
