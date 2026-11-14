"""Tabular evaluator with the ``eval_func`` contract of the search engines.

``evaluator(decoded_params, decoded_nets, generation=g)`` returns
``{candidate_id: {objective_name: value}}``, exactly like the training
evaluator, but every value is read from a :class:`BenchmarkTable`.

- It never builds or trains a network and imports neither ``torch`` nor any
  ``core`` module.
- It does not touch the global random generators.
- A missing value is an explicit error, never a silent 0.0.
- Every request is counted and traced, repeated architectures included.
"""
import hashlib
import json
import os

import numpy as np

from settings import CFG_OBJ_PATH


def objective_sense(name: str, objectives_info: dict) -> str:
    """Sense ('max'/'min') the engines will assign to an objective name.

    The engines match objective names against the keys of ``cfg_obj.json`` by
    substring and take the first match, so a name must contain exactly one key.
    """
    matches = [k for k in objectives_info if k in name]
    if len(matches) != 1:
        raise ValueError(
            f"objective name {name!r} must contain exactly one key of cfg_obj.json "
            f"({sorted(objectives_info)}); it contains {matches}")
    return "max" if objectives_info[matches[0]]["goal"] == "maximize" else "min"


class BenchmarkEvaluator:
    """Looks architectures up in a table and returns their objective values.

    Args:
        table: the exported benchmark table.
        space: the search-space descriptor (names -> architecture string).
        objectives: list of ``{"name": ..., "column": ...}``; ``name`` is what
            the engine sees, ``column`` the table column it is read from.
        allow_test_in_search: columns whose metadata says ``split: test`` are
            rejected unless this is True (a protocol must ask for it).
        neutral_seed: if not None, objective values are replaced by i.i.d.
            U(0,1) draws that depend only on (neutral_seed, request number).
            Control for the diagnostics: what the search does when the
            objectives carry no information.
        trace_path: if given, the trace is rewritten there after every call.
    """

    def __init__(self, table, space, objectives, allow_test_in_search=False,
                 neutral_seed=None, trace_path=None):
        if not objectives:
            raise ValueError("at least one objective is required")
        self.table = table
        self.space = space
        self.objective_names = [o["name"] for o in objectives]
        self.objective_columns = [o["column"] for o in objectives]
        if len(set(self.objective_names)) != len(self.objective_names):
            raise ValueError(f"duplicated objective names: {self.objective_names}")
        with open(CFG_OBJ_PATH) as f:
            info = json.load(f)["objectives"]
        self.objective_senses = [objective_sense(n, info) for n in self.objective_names]

        self._values = []
        for name, column, sense in zip(self.objective_names, self.objective_columns,
                                       self.objective_senses):
            col = table.column(column)
            if col.ndim != 1:
                raise ValueError(f"column {column!r} is not a scalar column")
            cinfo = table.column_info(column)
            if cinfo.get("split") == "test" and not allow_test_in_search:
                raise ValueError(
                    f"column {column!r} is a test-split column; a search protocol must "
                    f"set allow_test_in_search to use it")
            declared = cinfo.get("sense")
            if declared and declared != sense:
                raise ValueError(
                    f"objective {name!r} is treated as '{sense}' by the engines but column "
                    f"{column!r} is declared '{declared}' in the table metadata")
            self._values.append(col)
        self._values = np.stack(self._values, axis=1)   # (rows, n_obj)

        self.neutral_seed = neutral_seed
        self.trace_path = trace_path
        self._trace = []        # (eval_no, generation, position, row, *values)
        self.num_requests = 0

    # ---- identity of the evaluation ----

    @property
    def fingerprint(self) -> str:
        """Hash of everything that defines what an evaluation returns."""
        payload = json.dumps({
            "table_sha256": self.table.sha256,
            "space": self.space.name,
            "objectives": list(zip(self.objective_names, self.objective_columns)),
            "neutral_seed": self.neutral_seed,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # ---- eval_func contract ----

    def __call__(self, decoded_params, decoded_nets, generation=None):
        results = {}
        gen = -1 if generation is None else int(generation)
        for position, (params, names) in enumerate(zip(decoded_params, decoded_nets)):
            arch_str = self.space.to_arch_str(names)
            row = self.table.row_of(arch_str)
            if self.neutral_seed is None:
                values = self._values[row]
                if not np.all(np.isfinite(values)):
                    missing = [c for c, v in zip(self.objective_columns, values)
                               if not np.isfinite(v)]
                    raise ValueError(
                        f"missing benchmark value(s) {missing} for architecture {arch_str}")
            else:
                rng = np.random.default_rng([int(self.neutral_seed), self.num_requests])
                values = rng.random(len(self.objective_names))
            candidate_id = params.get("candidate_id", position)
            results[candidate_id] = {n: float(v) for n, v in zip(self.objective_names, values)}
            self._trace.append((self.num_requests, gen, position, row) + tuple(float(v) for v in values))
            self.num_requests += 1
        if self.trace_path:
            self.save_trace(self.trace_path)
        return results

    # ---- trace and counters ----

    def trace(self) -> dict:
        """Trace as arrays: eval_no, generation, position, row, objectives (n, n_obj)."""
        if self._trace:
            arr = np.array(self._trace, dtype=float)
        else:
            arr = np.zeros((0, 4 + len(self.objective_names)))
        return {
            "eval_no": arr[:, 0].astype(int),
            "generation": arr[:, 1].astype(int),
            "position": arr[:, 2].astype(int),
            "row": arr[:, 3].astype(int),
            "objectives": arr[:, 4:],
        }

    def counters(self) -> dict:
        rows = [t[3] for t in self._trace]
        unique = len(set(rows))
        return {
            "evaluation_requests": self.num_requests,
            "unique_architectures": unique,
            "repeated_requests": self.num_requests - unique,
            "table_lookups": self.num_requests,
            "invalid_candidates": 0,
        }

    def save_trace(self, path: str) -> None:
        t = self.trace()
        tmp = path + ".tmp.npz"
        np.savez(tmp, objective_names=np.array(self.objective_names),
                 objective_senses=np.array(self.objective_senses), **t)
        os.replace(tmp, path)

    def restore_trace(self, path: str, completed_generation: int) -> int:
        """Reload a saved trace keeping only generations <= completed_generation.

        Used when resuming from a checkpoint: requests issued after the last
        completed generation are discarded and will be issued again.
        Returns the number of requests kept.
        """
        with np.load(path, allow_pickle=False) as d:
            if list(d["objective_names"]) != self.objective_names:
                raise RuntimeError("trace objectives do not match the evaluator")
            keep = d["generation"] <= int(completed_generation)
            cols = [d["eval_no"][keep], d["generation"][keep], d["position"][keep], d["row"][keep]]
            objs = d["objectives"][keep]
        self._trace = [
            (int(e), int(g), int(p), int(r)) + tuple(float(v) for v in o)
            for e, g, p, r, o in zip(*cols, objs)
        ]
        self.num_requests = len(self._trace)
        if self._trace and [t[0] for t in self._trace] != list(range(self.num_requests)):
            raise RuntimeError("trace is not contiguous after truncation")
        return self.num_requests
