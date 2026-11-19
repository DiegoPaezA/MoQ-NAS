"""NSS-0: the native search space NSS-v1a in the competitive engine (docs/stages/NSS0_design.md).

What this module adds, without touching the engines nor the Benchmark Factory decoder:

- ``NSSSpace``: the engine view of NSS-v1a (12 genes, common alphabet of 13 operations). Every genotype is
  valid; decoding, canonical spec, ``arch_id``, network and F0 metrics are delegated to
  ``benchmark_factory.search_space.nss_v1a``. Unlike the tabular spaces, genotype -> architecture is NOT a
  bijection: ``skip`` creates no layer, so genotypes that differ only in where the skips sit are synonyms.
- ``ArchRegistry``: canonical identity of a run. ``arch_id`` -> integer index in first-request order. The index
  plays the role of the table ``row`` of ``BenchmarkEvaluator`` (trace, distinct budget, cache), so every
  downstream tool that counts rows counts canonical architectures.
- objective backends: ``SyntheticBackend`` (explicit function of ``arch_id``; integration only, not an accuracy),
  ``NeutralBackend`` (i.i.d. U(0,1) per architecture; control), ``FactoryBackend`` (stored training results looked
  up by ``eval_id``) and ``SurrogateBackend`` (prediction + uncertainty + model version, always flagged
  ``predicted``). The search code never sees which backend is behind the evaluator.
- ``NSSEvaluator``: the ``eval_func`` contract of the engines with the B_dist budget counted in canonical
  architectures; a repeated or synonymous request is served by the cache and is free.
- ``install_canonical_identity``: the engines' archive collapse (``archive_identity: genotype``) and the duplicate
  elimination of the baselines keyed by ``arch_id`` instead of the raw genotype. U1-NR needs nothing: it already
  asks the evaluator for ``space.genotype_to_arch_str`` and ``table.arch_strs`` and gets canonical keys.

The tabular path (``BenchmarkEvaluator``, ``nats_tss``) is not modified.
"""
import hashlib
import json
import math
import os

import numpy as np

from settings import CFG_OBJ_PATH

from .evaluator import BudgetExhausted, objective_sense

SPACE_NAME = "nss_v1a"


# ==================================================================================================
# Space
# ==================================================================================================

class NSSSpace:
    """Engine descriptor of NSS-v1a: ``alphabet`` -> ``fn_list``, ``num_genes`` -> ``max_num_nodes``.

    ``subspace`` (optional, Gate NSS-0-OR): restricts the alphabet to a subset defined in
    ``benchmark_factory.search_space.nss_subspaces`` (``s_conv``, ``s_conv_res``, ``s_conv_se``, ``s_efficient``).
    The engines then see LOCAL gene indices 0..k-1; every method taking a genotype translates them to the original
    NSS-v1a indices (``to_global``) before delegating, so blocks, F0, canonical spec and ``arch_id`` are exactly
    those of NSS-v1a. ``None`` or ``full_nss_v1a`` is the full space and leaves every code path unchanged."""

    name = SPACE_NAME
    canonical_identity = True

    def __init__(self, input_shape=(3, 32, 32), num_classes=10, subspace=None):
        from benchmark_factory.search_space import nss_v1a as N
        self._N = N
        self._fs = N.NSSv1a()
        self.version = N.VERSION
        self.alphabet = tuple(N.OPS)
        self.num_genes = int(self._fs.num_genes)
        self.input_shape = tuple(int(x) for x in input_shape)
        self.num_classes = int(num_classes)
        self._static = {}
        self.subspace = None
        self._to_global = None
        if subspace is not None:
            from benchmark_factory.search_space import nss_subspaces as SS
            SS.families(subspace)                                   # unknown names are rejected
            if subspace != SS.FULL:
                self.subspace = str(subspace)
                self._to_global = SS.global_indices(subspace)
                self.alphabet = tuple(N.OPS[i] for i in self._to_global)

    def to_global(self, genotype) -> tuple:
        """Local gene indices of the view -> NSS-v1a indices (identity on the full space)."""
        if self._to_global is None:
            return genotype
        from benchmark_factory.search_space.base import check_genotype
        g = check_genotype(genotype, [len(self.alphabet)] * self.num_genes, f"{self.version}/{self.subspace}")
        return tuple(self._to_global[x] for x in g)

    # ---- sizes
    @property
    def size(self) -> int:
        return len(self.alphabet) ** self.num_genes

    @property
    def canonical_size(self) -> int:
        if self.subspace is not None:
            from benchmark_factory.search_space import nss_subspaces as SS
            return int(SS.cardinality(self.subspace)["canonical"])
        return int(self._N.cardinality()["canonical"])

    # ---- genotype <-> names <-> canonical identity
    def decode(self, genotype) -> list:
        """Gene indices -> operation names (what the engines' decode returns)."""
        from benchmark_factory.search_space.base import check_genotype
        if self._to_global is not None:
            return [self._N.OPS[x] for x in self.to_global(genotype)]
        g = check_genotype(genotype, self._fs.alphabet_sizes, self.version)
        return [self.alphabet[x] for x in g]

    def names_to_genotype(self, names) -> tuple:
        if len(names) != self.num_genes:
            raise ValueError(f"{self.name}: {len(names)} genes, expected {self.num_genes}")
        try:
            return tuple(self.alphabet.index(n) for n in names)
        except ValueError:
            raise ValueError(f"{self.name}: unknown operation in {list(names)}") from None

    def spec(self, genotype) -> dict:
        return self._fs.decode(self.to_global(genotype))

    def arch_id(self, genotype) -> str:
        return self._fs.arch_id(self._fs.decode(self.to_global(genotype)))

    def canonical_genotype(self, genotype) -> tuple:
        """Canonical genotype in NSS-v1a indices (the Factory identity), also for a subspace view."""
        return tuple(self._fs.canonical_genotype(self._fs.decode(self.to_global(genotype))))

    def genotype_to_arch_str(self, genotype) -> str:
        """Canonical key of a genotype (its ``arch_id``); the name the U1-NR novelty test compares."""
        return self.arch_id(genotype)

    def to_arch_str(self, names) -> str:
        return self.arch_id(self.names_to_genotype(names))

    # ---- network and F0
    def static_metrics(self, genotype) -> dict:
        aid = self.arch_id(genotype)
        m = self._static.get(aid)
        if m is None:
            m = self._fs.static_metrics(self._fs.decode(self.to_global(genotype)), self.input_shape, self.num_classes)
            self._static[aid] = m
        return m

    def build(self, genotype, seed: int):
        return self._fs.build(self._fs.decode(self.to_global(genotype)), self.input_shape, self.num_classes, seed)

    def validate(self, genotype) -> list:
        return self._fs.validate(self._fs.decode(self.to_global(genotype)), self.input_shape)

    def describe(self) -> dict:
        d = {"space": self.name, "version": self.version, "alphabet": list(self.alphabet),
             "num_genes": self.num_genes, "genotypes": self.size, "canonical": self.canonical_size,
             "input_shape": list(self.input_shape), "num_classes": self.num_classes}
        if self.subspace is not None:
            d.update(subspace=self.subspace, local_to_global=list(self._to_global))
        return d


# ==================================================================================================
# Canonical registry
# ==================================================================================================

class ArchRegistry:
    """``arch_id`` -> index in first-request order. ``arch_strs`` is the duck-typed table view used by U1-NR."""

    def __init__(self, space: NSSSpace):
        self.space = space
        self.arch_strs = []          # index -> arch_id
        self.genotypes = []          # index -> first genotype requested for it (a representative, not canonical)
        self.first_request = []      # index -> request number of its first evaluation
        self._index = {}

    def __len__(self):
        return len(self.arch_strs)

    def index_of(self, genotype, request_no=None) -> tuple:
        """(index, is_new). Registers the architecture on first sight."""
        aid = self.space.arch_id(genotype)
        i = self._index.get(aid)
        if i is not None:
            return i, False
        i = len(self.arch_strs)
        self._index[aid] = i
        self.arch_strs.append(aid)
        self.genotypes.append(tuple(int(x) for x in genotype))
        self.first_request.append(-1 if request_no is None else int(request_no))
        return i, True

    def lookup(self, arch_id):
        return self._index.get(arch_id)

    def records(self) -> list:
        out = []
        for i, aid in enumerate(self.arch_strs):
            g = self.genotypes[i]
            m = self.space.static_metrics(g)
            rec = {"index": i, "arch_id": aid, "first_request": self.first_request[i],
                   "genotype": list(g), "canonical_genotype": list(self.space.canonical_genotype(g)),
                   "spec": self.space.spec(g), "params": m["params"], "flops": m["flops"],
                   "depths": m["depths"]}
            if getattr(self.space, "subspace", None) is not None:
                rec["genotype_global"] = list(self.space.to_global(g))
            out.append(rec)
        return out

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"space": self.space.describe(), "architectures": self.records()}, f)
        os.replace(tmp, path)


# ==================================================================================================
# Objective backends
# ==================================================================================================
# Each backend maps (arch_id, genotype, F0) -> {"val_error": e, ...provenance}. The evaluator turns it into the
# objective columns. ``kind`` is written in every trace: measured | predicted | synthetic | neutral.

class MissingEvaluation(LookupError):
    """The backend has no value for this architecture under its contract (never replaced by a default)."""


def _unit_hash(*parts) -> float:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:13], 16) / float(16 ** 13)


class SyntheticBackend:
    """``synthetic-v1``: error = 0.08 + 0.55 (1 - x)^1.5 + 0.12 u, with x = clip(log(F/F_lo) / log(F_hi/F_lo), 0, 1)
    the log-FLOPs position of the architecture and u = U[0,1) hash of (salt, arch_id).

    An explicit, deterministic function of the canonical identity (FLOPs are a function of arch_id) whose only
    purpose is to give the integration test a trade-off with FLOPs and a rugged component. It is NOT an accuracy
    and carries no information about NSS-v1a; nothing computed on it is a NAS result.
    """

    kind = "synthetic"
    F_LO, F_HI = 2.0e7, 3.0e9

    def __init__(self, salt: str = "nss-syn-v1"):
        self.salt = str(salt)
        self.version = f"synthetic-v1:{self.salt}"

    def __call__(self, arch_id, genotype, static):
        x = math.log(max(static["flops"], 1) / self.F_LO) / math.log(self.F_HI / self.F_LO)
        x = min(1.0, max(0.0, x))
        u = _unit_hash(self.salt, arch_id)
        return {"val_error": 0.08 + 0.55 * (1.0 - x) ** 1.5 + 0.12 * u}

    def describe(self):
        return {"kind": self.kind, "version": self.version, "formula": "0.08 + 0.55 (1-x)^1.5 + 0.12 u",
                "F_lo": self.F_LO, "F_hi": self.F_HI}


class NeutralBackend:
    """Control: every objective column is replaced by i.i.d. U(0,1) drawn per (seed, arch_id, column).

    Values depend on the canonical architecture only, so a repeated or synonymous request returns the same value
    (consistent with the cache); the search receives no information."""

    kind = "neutral"

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.version = f"neutral:{self.seed}"

    def __call__(self, arch_id, genotype, static):
        return {}

    def column(self, arch_id, column):
        return _unit_hash("neutral", self.seed, arch_id, column)

    def describe(self):
        return {"kind": self.kind, "version": self.version}


class FactoryBackend:
    """Stored Benchmark Factory results, looked up by ``eval_id`` of the full contract.

    ``results``: {eval_id: result dict} as written by ``benchmark_factory.results.writer`` (validated there).
    ``contract``: dataset_id, split_id, input_resolution, fidelity_id, protocol_id, training_seed.
    A missing eval_id raises ``MissingEvaluation`` (the search stops; it is never silently skipped)."""

    kind = "measured"

    def __init__(self, results: dict, contract: dict):
        need = ("dataset_id", "split_id", "input_resolution", "fidelity_id", "protocol_id", "training_seed")
        miss = [k for k in need if k not in contract]
        if miss:
            raise ValueError(f"FactoryBackend contract is missing {miss}")
        if contract["fidelity_id"] == "F4":
            raise ValueError("F4 (test) results never enter a search")
        self.results, self.contract = results, dict(contract)
        self.version = "factory:" + hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode()).hexdigest()[:12]

    def eval_id(self, arch_id):
        from benchmark_factory import ids
        c = self.contract
        return ids.eval_id(arch_id, c["dataset_id"], c["split_id"], c["input_resolution"], c["fidelity_id"],
                           c["protocol_id"], c["training_seed"])

    def __call__(self, arch_id, genotype, static):
        eid = self.eval_id(arch_id)
        r = self.results.get(eid)
        if r is None:
            raise MissingEvaluation(f"no stored result for arch {arch_id} (eval_id {eid})")
        if r.get("status") != "completed" or r["contract"]["arch_id"] != arch_id:
            raise MissingEvaluation(f"result {eid} is not a completed evaluation of {arch_id}")
        return {"val_error": 1.0 - float(r["metrics"]["val_accuracy"]) / 100.0, "eval_id": eid}

    def describe(self):
        return {"kind": self.kind, "version": self.version, "contract": self.contract}


class SurrogateBackend:
    """Prediction of a trained, validated surrogate. ``model.predict(features) -> (mean_error, std)``;
    ``model.version`` identifies it. Values are always flagged ``predicted`` in the trace and the run metadata."""

    kind = "predicted"

    def __init__(self, model, featurize):
        if not getattr(model, "version", None):
            raise ValueError("a surrogate backend needs a model with a version string")
        self.model, self.featurize = model, featurize
        self.version = f"surrogate:{model.version}"

    def __call__(self, arch_id, genotype, static):
        mean, std = self.model.predict(self.featurize(arch_id, genotype, static))
        if not (np.isfinite(mean) and np.isfinite(std)):
            raise MissingEvaluation(f"surrogate returned a non-finite prediction for {arch_id}")
        return {"val_error": float(mean), "val_error_std": float(std)}

    def describe(self):
        return {"kind": self.kind, "version": self.version}


def make_backend(cfg: dict, seed: int = None):
    kind = cfg["kind"]
    if kind == "synthetic":
        return SyntheticBackend(cfg.get("salt", "nss-syn-v1"))
    if kind == "neutral":
        return NeutralBackend(int(cfg.get("seed_offset", 10_000)) + int(seed))
    raise ValueError(f"backend {kind!r} cannot be built from a protocol here (factory/surrogate need their data)")


# ==================================================================================================
# Evaluator
# ==================================================================================================

COLUMNS = ("val_accuracy", "val_error", "flops_m", "params_m")


class NSSEvaluator:
    """``eval_func`` of the engines on NSS-v1a, budget and cache by canonical architecture.

    ``objectives``: list of {"name", "column"}; columns: ``val_accuracy`` (= 1 - val_error, maximised),
    ``flops_m`` (MFLOPs of F0) and ``params_m`` (millions of parameters of F0). ``distinct_budget`` U and
    ``request_cap`` as in ``BenchmarkEvaluator`` (B_dist). The trace stores, per request, the registry index
    (``row``), the objective values and the requested genotype, so the registry and every indicator can be rebuilt
    from the trace alone."""

    def __init__(self, space: NSSSpace, backend, objectives, distinct_budget, request_cap, trace_path=None):
        if not objectives:
            raise ValueError("at least one objective is required")
        self.space, self.backend = space, backend
        self.objective_names = [o["name"] for o in objectives]
        self.objective_columns = [o["column"] for o in objectives]
        bad = [c for c in self.objective_columns if c not in ("val_accuracy", "flops_m", "params_m")]
        if bad:
            raise ValueError(f"unknown NSS objective columns {bad}")
        if len(set(self.objective_names)) != len(self.objective_names):
            raise ValueError(f"duplicated objective names: {self.objective_names}")
        with open(CFG_OBJ_PATH) as f:
            info = json.load(f)["objectives"]
        self.objective_senses = [objective_sense(n, info) for n in self.objective_names]
        expect = {"val_accuracy": "max", "flops_m": "min", "params_m": "min"}
        for n, c, s in zip(self.objective_names, self.objective_columns, self.objective_senses):
            if expect[c] != s:
                raise ValueError(f"objective {n!r} would be '{s}' in the engines; column {c!r} needs '{expect[c]}'")
        if distinct_budget is None or int(distinct_budget) <= 0 or request_cap is None \
                or int(request_cap) < int(distinct_budget):
            raise ValueError("NSS runs are B_dist: distinct_budget > 0 and request_cap >= distinct_budget")
        self.distinct_budget, self.request_cap = int(distinct_budget), int(request_cap)
        self.trace_path = trace_path
        self.registry = ArchRegistry(space)
        self.table = self.registry                   # duck-typed view (``arch_strs``) used by U1-NR
        self._trace = []                             # (eval_no, gen, pos, row, *values, *genotype)
        self._cache = {}                             # row -> (values tuple, provenance)
        self._provenance = {}                        # row -> backend extras (eval_id, std, ...)
        self.num_requests = 0
        self.cache_hits = 0
        self.synonym_hits = 0                        # cache hits whose genotype differs from the first one seen
        self.exhausted = None

    # ---- identity of the evaluation
    @property
    def _seen_rows(self):
        return set(range(len(self.registry)))

    @property
    def fingerprint(self) -> str:
        payload = json.dumps({"space": self.space.describe(), "backend": self.backend.describe(),
                              "objectives": list(zip(self.objective_names, self.objective_columns))},
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # ---- values
    def _values(self, row, genotype):
        hit = self._cache.get(row)
        if hit is not None:
            return hit, True
        aid = self.registry.arch_strs[row]
        static = self.space.static_metrics(genotype)
        out = self.backend(aid, genotype, static)
        vals = []
        for c in self.objective_columns:
            if self.backend.kind == "neutral":
                v = self.backend.column(aid, c)
            elif c == "val_accuracy":
                v = 1.0 - float(out["val_error"])
            elif c == "flops_m":
                v = static["flops"] / 1e6
            else:
                v = static["params"] / 1e6
            if not np.isfinite(v):
                raise ValueError(f"non-finite objective {c} for architecture {aid}")
            vals.append(float(v))
        vals = tuple(vals)
        self._cache[row] = vals
        extra = {k: v for k, v in out.items() if k != "val_error"}
        if extra:
            self._provenance[row] = extra
        return vals, False

    # ---- eval_func contract
    def __call__(self, decoded_params, decoded_nets, generation=None):
        if len(self.registry) >= self.distinct_budget:
            self.exhausted = "distinct_budget"
            raise BudgetExhausted(f"{len(self.registry)} distinct architectures evaluated "
                                  f"(budget {self.distinct_budget})")
        if self.num_requests + len(decoded_nets) > self.request_cap:
            self.exhausted = "request_cap"
            raise BudgetExhausted(f"request cap {self.request_cap} reached with {len(self.registry)} "
                                  f"distinct architectures")
        gen = -1 if generation is None else int(generation)
        results = {}
        for position, (params, names) in enumerate(zip(decoded_params, decoded_nets)):
            g = self.space.names_to_genotype(names)
            row, new = self.registry.index_of(g, self.num_requests)
            vals, hit = self._values(row, g)
            if hit:
                self.cache_hits += 1
                if g != self.registry.genotypes[row]:
                    self.synonym_hits += 1
            cid = params.get("candidate_id", position)
            results[cid] = {n: v for n, v in zip(self.objective_names, vals)}
            self._trace.append((self.num_requests, gen, position, row) + vals + g)
            self.num_requests += 1
        if self.trace_path:
            self.save_trace(self.trace_path)
        return results

    # ---- trace and counters
    def trace(self) -> dict:
        k = len(self.objective_names)
        L = self.space.num_genes
        arr = np.array(self._trace, dtype=float) if self._trace else np.zeros((0, 4 + k + L))
        return {"eval_no": arr[:, 0].astype(int), "generation": arr[:, 1].astype(int),
                "position": arr[:, 2].astype(int), "row": arr[:, 3].astype(int),
                "objectives": arr[:, 4:4 + k], "genotype": arr[:, 4 + k:].astype(int)}

    def counters(self) -> dict:
        rows = [t[3] for t in self._trace]
        genos = {t[4 + len(self.objective_names):] for t in self._trace}
        unique = len(set(rows))
        return {"evaluation_requests": self.num_requests, "unique_architectures": unique,
                "unique_genotypes": len(genos), "repeated_requests": self.num_requests - unique,
                "cache_hits": self.cache_hits, "synonym_requests": self.synonym_hits,
                "backend_calls": len(self._cache), "invalid_candidates": 0,
                "budget_currency": "distinct_canonical", "distinct_budget": self.distinct_budget,
                "request_cap": self.request_cap, "distinct_budget_reached": unique >= self.distinct_budget,
                "stopped_by": self.exhausted}

    def save_trace(self, path: str) -> None:
        t = self.trace()
        tmp = path + ".tmp.npz"
        np.savez(tmp, objective_names=np.array(self.objective_names),
                 objective_senses=np.array(self.objective_senses),
                 arch_ids=np.array(self.registry.arch_strs, dtype="U16"), **t)
        os.replace(tmp, path)

    def restore_trace(self, path: str, completed_generation: int) -> int:
        """Keep the requests of generations <= completed_generation and rebuild registry and cache from them.

        Registry indices are first-request order, so the rebuilt registry of a prefix is the prefix of the
        original registry; the cache is refilled from the stored values (the backend is not called again)."""
        with np.load(path, allow_pickle=False) as d:
            if list(d["objective_names"]) != self.objective_names:
                raise RuntimeError("trace objectives do not match the evaluator")
            keep = d["generation"] <= int(completed_generation)
            cols = [d["eval_no"][keep], d["generation"][keep], d["position"][keep], d["row"][keep]]
            objs, genos = d["objectives"][keep], d["genotype"][keep]
        self.registry = ArchRegistry(self.space)
        self.table = self.registry
        self._trace, self._cache, self.cache_hits, self.synonym_hits = [], {}, 0, 0
        for e, gnr, p, r, o, g in zip(*cols, objs, genos):
            g = tuple(int(x) for x in g)
            row, new = self.registry.index_of(g, int(e))
            if row != int(r):
                raise RuntimeError("trace rows are not first-request canonical indices")
            vals = tuple(float(v) for v in o)
            if new:
                self._cache[row] = vals
            else:
                self.cache_hits += 1
                self.synonym_hits += int(g != self.registry.genotypes[row])
                if self._cache[row] != vals:
                    raise RuntimeError("trace has two different values for one architecture")
            self._trace.append((int(e), int(gnr), int(p), int(r)) + vals + g)
        self.num_requests = len(self._trace)
        if self._trace and [t[0] for t in self._trace] != list(range(self.num_requests)):
            raise RuntimeError("trace is not contiguous after truncation")
        return self.num_requests


# ==================================================================================================
# Canonical identity in the engines (archive collapse and duplicate elimination)
# ==================================================================================================

def install_canonical_identity(engine, space: NSSSpace) -> dict:
    """Make the engine's identity-sensitive steps use ``arch_id``. Returns what was installed.

    - archive (``archive_identity: genotype``): the oldest-member collapse is keyed by ``arch_id``. Implemented by
      giving the engine's own ``update_global_pareto_front`` a canonical ``oldest_per_genotype`` for the duration
      of each call (the engine code is not modified). Synonyms have identical objective values, so this equals
      collapsing them before the non-dominated sort.
    - duplicate elimination (NSGA-II/III, MOEA/D, MOQNAS dedup mixins): keyed by ``arch_id``.
    Random search keeps no archive and has nothing to install."""
    from algorithms.pareto import archive as A
    key = space.arch_id
    done = []

    if hasattr(engine, "update_global_pareto_front"):
        if getattr(engine, "archive_identity", None) != "genotype":
            raise ValueError("canonical identity on NSS needs archive_identity: genotype in the variant")

        def canonical_oldest(ids, nets, params=None):
            best = {}
            for i, ind_id in enumerate(ids):
                k = key(nets[i])
                j = best.get(k)
                if j is None or A.id_age_key(ind_id) < A.id_age_key(ids[j]):
                    best[k] = i
            return np.array(sorted(best.values()), dtype=int)

        orig = engine.update_global_pareto_front
        g = orig.__func__.__globals__
        if "oldest_per_genotype" not in g:
            raise RuntimeError(f"{type(engine).__name__}.update_global_pareto_front does not use oldest_per_genotype")

        def update_global_pareto_front(*a, **k):
            saved = g["oldest_per_genotype"]
            g["oldest_per_genotype"] = canonical_oldest
            try:
                return orig(*a, **k)
            finally:
                g["oldest_per_genotype"] = saved

        engine.update_global_pareto_front = update_global_pareto_front
        done.append("archive")

    if getattr(engine, "eliminate_duplicates", False):
        engine._dedup_key = lambda row: key(row)
        done.append("dedup")
    return {"canonical_identity": done, "key": "arch_id"}


def canonical_archive_from_trace(trace: dict, senses) -> np.ndarray:
    """Rows (canonical indices) of the non-dominated set of every architecture evaluated in a trace."""
    from algorithms.pareto import fast_nondominated_sort
    rows = np.asarray(trace["row"])
    _, first = np.unique(rows, return_index=True)
    first = np.sort(first)
    fits = np.asarray(trace["objectives"])[first]
    front = fast_nondominated_sort(fits, list(senses))[0]
    return np.sort(rows[first][front])
