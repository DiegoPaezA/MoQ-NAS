"""Duplicate elimination for the NSGA-II/III baselines (stage X1) and for MOQNAS (symmetry test).

The historical baselines (``algorithms/ga/nsga2.py`` and ``nsga3.py``) generate
offspring without checking whether a child was already evaluated. With a
per-gene mutation rate of 0.05 over 6 genes, about 74 % of children of two
identical parents are clones, so the population fills with copies and most
requests repeat architectures.

``eliminate_duplicates: true`` (an explicit variant option; ``false`` keeps
the original classes untouched) makes every requested architecture new:

- the initial population is drawn again, row by row, until it has no
  repeated genotype;
- each generation the original mating procedure (tournament, crossover,
  mutation) is called repeatedly and only children that were never evaluated
  before (in any earlier generation) and are not repeated within the batch
  are kept;
- at most ``duplicate_retry_limit`` mating rounds are run per generation
  (``duplicate_retry_limit * population_size`` candidate children). If the
  batch is still incomplete it is filled with the last duplicate children
  generated, which are then counted as ``forced_duplicates``.

This is the strictest form ("against the whole history"). pymoo's default
only removes duplicates within the offspring and against the current
population.
"""
import numpy as np

DEFAULT_RETRY_LIMIT = 50


class DuplicateEliminationMixin:
    """Mix in before NSGA2/NSGA3: ``class X(DuplicateEliminationMixin, NSGA2)``."""

    eliminate_duplicates = True

    @staticmethod
    def _dedup_key(row):
        """Identity of a requested architecture (the genotype; NSS installs the canonical arch_id)."""
        return tuple(int(g) for g in row)

    def setup_duplicate_elimination(self, retry_limit: int) -> None:
        if int(retry_limit) < 1:
            raise ValueError("duplicate_retry_limit must be >= 1")
        self.duplicate_retry_limit = int(retry_limit)
        self._evaluated_genotypes = set()
        self.dedup_stats = {"generations": 0, "mating_rounds": 0, "candidate_children": 0,
                            "rejected_children": 0, "forced_duplicates": 0,
                            "initial_redraws": 0}
        self._dedup_initial_population()

    # ---- initial population ----

    def _dedup_initial_population(self) -> None:
        pop = self.population
        seen = set()
        n_alpha = len(self.fn_list)
        for i in range(len(pop)):
            redraws = 0
            while self._dedup_key(pop[i]) in seen:
                if redraws >= self.duplicate_retry_limit * len(pop):
                    raise RuntimeError("cannot draw a duplicate-free initial population")
                pop[i] = np.random.randint(0, n_alpha, size=pop.shape[1])
                redraws += 1
            self.dedup_stats["initial_redraws"] += redraws
            seen.add(self._dedup_key(pop[i]))

    # ---- offspring ----

    def evaluate_population(self):
        fits = super().evaluate_population()
        self._evaluated_genotypes.update(self._dedup_key(row) for row in self.population)
        return fits

    def generate_offspring(self):
        parents, parent_fits = self.population, self.fitnesses
        n = self.population_size
        kept, batch = [], set()
        last = None
        rounds = 0
        while len(kept) < n and rounds < self.duplicate_retry_limit:
            self.population, self.fitnesses = parents, parent_fits
            super().generate_offspring()          # original mating; writes self.population
            last = self.population
            rounds += 1
            for child in last:
                self.dedup_stats["candidate_children"] += 1
                key = self._dedup_key(child)
                if key in self._evaluated_genotypes or key in batch:
                    self.dedup_stats["rejected_children"] += 1
                    continue
                kept.append(child.copy())
                batch.add(key)
                if len(kept) == n:
                    break
        forced = n - len(kept)
        if forced:
            kept.extend(last[i].copy() for i in range(forced))
        self.dedup_stats["forced_duplicates"] += forced
        self.dedup_stats["mating_rounds"] += rounds
        self.dedup_stats["generations"] += 1
        self.population = np.array(kept, dtype=parents.dtype)
        self.fitnesses = parent_fits

    # ---- checkpoint ----

    def _checkpoint_config_block(self) -> dict:
        b = super()._checkpoint_config_block()
        b["eliminate_duplicates"] = True
        b["duplicate_retry_limit"] = self.duplicate_retry_limit
        return b

    def _checkpoint_state(self) -> dict:
        s = super()._checkpoint_state()
        s["evaluated_genotypes"] = sorted(self._evaluated_genotypes)
        s["dedup_stats"] = dict(self.dedup_stats)
        return s

    def _restore_state(self, s: dict) -> None:
        super()._restore_state(s)
        self._evaluated_genotypes = {g if isinstance(g, str) else tuple(g) for g in s["evaluated_genotypes"]}
        self.dedup_stats = dict(s["dedup_stats"])


class MOQNASDuplicateEliminationMixin:
    """The same elimination for MOQNAS (symmetry test after stage 4B): ``class X(Mixin, MOQNAS)``.

    The analogue of one NSGA mating round is one call of the engine's own sampler
    (``generate_classical``: Nq*R architectures drawn from the current PMFs). Samples already
    evaluated (whole history) or repeated in the batch are rejected; at most
    ``duplicate_retry_limit`` rounds per generation, generation 0 included; missing slots are
    filled with the first samples of the last round (``forced_duplicates``). The PMF update is
    untouched: the update intensity (``QNAS.random``) keeps the value drawn in the generation's
    first round, and ``qpop_net._parent_map`` records the quantum individual of each kept sample.
    """

    eliminate_duplicates = True

    @staticmethod
    def _dedup_key(row):
        """Identity of a requested architecture (the genotype; NSS installs the canonical arch_id)."""
        return tuple(int(g) for g in row)

    def setup_duplicate_elimination(self, retry_limit: int) -> None:
        if int(retry_limit) < 1:
            raise ValueError("duplicate_retry_limit must be >= 1")
        self.duplicate_retry_limit = int(retry_limit)
        self._evaluated_genotypes = set()
        self.dedup_stats = {"generations": 0, "sampling_rounds": 0, "candidate_samples": 0,
                            "rejected_samples": 0, "forced_duplicates": 0}

    def generate_classical(self):
        params, nets = super().generate_classical()
        intensity = self.random
        n = nets.shape[0]
        kept_p, kept_n, origin, batch = [], [], [], set()
        rounds = 1

        def scan(params, nets):
            parent = self.qpop_net._parent_map
            for i in range(n):
                self.dedup_stats["candidate_samples"] += 1
                key = self._dedup_key(nets[i])
                if key in self._evaluated_genotypes or key in batch:
                    self.dedup_stats["rejected_samples"] += 1
                    continue
                kept_p.append(params[i].copy())
                kept_n.append(nets[i].copy())
                origin.append(int(parent[i]))
                batch.add(key)
                if len(kept_n) == n:
                    return

        scan(params, nets)
        while len(kept_n) < n and rounds < self.duplicate_retry_limit:
            params, nets = super().generate_classical()
            rounds += 1
            scan(params, nets)
        self.random = intensity
        forced = n - len(kept_n)
        if forced:
            parent = self.qpop_net._parent_map
            for i in range(forced):
                kept_p.append(params[i].copy())
                kept_n.append(nets[i].copy())
                origin.append(int(parent[i]))
        self.dedup_stats["forced_duplicates"] += forced
        self.dedup_stats["sampling_rounds"] += rounds
        self.dedup_stats["generations"] += 1
        self.qpop_net._parent_map = np.asarray(origin, dtype=int)
        return (np.asarray(kept_p, dtype=params.dtype).reshape(n, params.shape[1]),
                np.asarray(kept_n, dtype=nets.dtype))

    def multiobjective_fitness(self):
        fits = super().multiobjective_fitness()
        self._evaluated_genotypes.update(self._dedup_key(row) for row in self.classical_nets)
        return fits

    def _checkpoint_config_block(self) -> dict:
        b = super()._checkpoint_config_block()
        b["eliminate_duplicates"] = True
        b["duplicate_retry_limit"] = self.duplicate_retry_limit
        return b

    def _checkpoint_state(self) -> dict:
        s = super()._checkpoint_state()
        s["evaluated_genotypes"] = sorted(self._evaluated_genotypes)
        s["dedup_stats"] = dict(self.dedup_stats)
        return s

    def _restore_state(self, s: dict) -> None:
        super()._restore_state(s)
        self._evaluated_genotypes = {g if isinstance(g, str) else tuple(g) for g in s["evaluated_genotypes"]}
        self.dedup_stats = dict(s["dedup_stats"])


def dedup_class(base):
    """Subclass of an engine class (NSGA2/NSGA3 or MOQNAS) with duplicate elimination."""
    mixin = MOQNASDuplicateEliminationMixin if base.__name__ == "MOQNAS" else DuplicateEliminationMixin
    return type(base.__name__, (mixin, base), {})
