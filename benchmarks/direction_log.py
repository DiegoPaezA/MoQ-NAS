"""Per-direction record of what the reference directions actually select (stage 3A.0/3A.2).

Attached to a built MOQNAS engine by the benchmark runner. At every PMF
update (``moead_topk``) it records, for **every** direction, the elites the
engine's own ``MOEADHelper.elite_indices`` selects from the update pool; at
every directional crossover event, the archive member each direction would
take as donor (the engine's own weighted-sum argmax). Both are pure
functions of data the engine already holds: no random draw is consumed and
the engine's results do not change (tested).

Output ``direction_log.json``: per update the pool size, the masked pool
size and the pairwise Jaccard index of the elite *genotype* sets between
directions; per crossover event the donor genotype index per direction.
A resumed run only logs the generations it executes (``partial: true``).
"""
import itertools
import json
import os

import numpy as np


def _key(row) -> str:
    return ",".join(str(int(v)) for v in row)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


class DirectionLog:
    def __init__(self, engine, partial: bool = False):
        self.engine, self.helper = engine, engine.qpop_net.moea_helper
        self.updates, self.crossovers, self.errors, self.partial = [], [], [], partial
        self._wrap_update()
        self._wrap_crossover()

    def _safe(self, fn, *args):
        # Never let the record interfere with the search: the engine swallows
        # crossover exceptions, so an error here would silently change the run.
        try:
            fn(*args)
        except Exception as exc:              # noqa: BLE001
            self.errors.append(f"{type(exc).__name__}: {exc}")

    def _dirs(self):
        return np.asarray(self.helper._ref_dirs, float)

    def _wrap_update(self):
        h, orig = self.helper, self.helper.build_q_moead_topk_rows

        def wrapped(pool_choices, pool_objs, rows, cols, F, K):
            out = orig(pool_choices, pool_objs, rows, cols, F, K)
            self._safe(record, pool_choices, pool_objs, rows, K)
            return out

        def record(pool_choices, pool_objs, rows, K):
            g = h._normalize_objectives_01(pool_objs)
            cons = h._quantile_thresholds(g)
            mask = h._mask_constraints(g, cons, hard=None)
            elites = [{_key(pool_choices[p]) for p in h.elite_indices(g, cons, lam, K)} for lam in self._dirs()]
            self.updates.append({
                "generation": int(self.engine.current_gen), "pool": int(len(pool_choices)),
                "masked_pool": int(mask.sum()), "rows_updated": int(np.unique(rows).size),
                "elite_sizes": [len(e) for e in elites],
                "jaccard": [jaccard(a, b) for a, b in itertools.combinations(elites, 2)],
            })

        h.build_q_moead_topk_rows = wrapped

    def _wrap_crossover(self):
        e, h, orig = self.engine, self.helper, self.engine._get_directional_parents

        def wrapped(replace_indices):
            out = orig(replace_indices)
            self._safe(record, replace_indices)
            return out

        def record(replace_indices):
            norm = h._normalize_objectives_01(e.pareto_global_fitnesses)
            donors = [int(np.argmax(h._score_weighted_sum(norm, lam))) for lam in self._dirs()]
            used = sorted({int(h._ind_to_dir[e.qpop_net._parent_map[c]]) for c in replace_indices})
            self.crossovers.append({
                "generation": int(e.current_gen), "archive": int(len(norm)),
                "donor_per_direction": donors, "distinct_donors": len(set(donors)),
                "directions_used": used,
            })

        e._get_directional_parents = wrapped

    def summary(self) -> dict:
        s = {"partial": self.partial, "errors": list(self.errors), "updates_logged": len(self.updates),
             "crossover_events_logged": len(self.crossovers)}
        if self.updates:
            J = np.array([u["jaccard"] for u in self.updates])
            s.update(elite_jaccard_mean=float(J.mean()),
                     elite_identical_pair_share=float(np.mean(J >= 1 - 1e-12)),
                     elite_jaccard_by_pair=J.mean(axis=0).round(4).tolist(),
                     masked_pool_share=float(np.mean([u["masked_pool"] / max(1, u["pool"]) for u in self.updates])),
                     pool_median=float(np.median([u["pool"] for u in self.updates])))
        if self.crossovers:
            D = len(self.crossovers[0]["donor_per_direction"])
            s.update(distinct_donor_share=float(np.mean([c["distinct_donors"] / D for c in self.crossovers])))
        return s

    def save(self, run_dir: str) -> str:
        path = os.path.join(run_dir, "direction_log.json")
        with open(path, "w") as f:
            json.dump({"summary": self.summary(), "updates": self.updates, "crossovers": self.crossovers}, f)
        return path
