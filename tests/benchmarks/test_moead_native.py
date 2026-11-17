"""algorithms/ga/moead.py: MOEA/D of Zhang & Li (2007) in the MOQNAS/NSGA engine family."""
import os
import shutil
import tempfile
import unittest
from math import comb

import numpy as np

from algorithms.checkpoint import load_checkpoint
from algorithms.ga.moead import MOEAD
from benchmarks.evaluator import BenchmarkEvaluator
from benchmarks.spaces import NATS_TSS
from benchmarks.synthetic import synthetic_table
from tests.benchmarks._helpers import Workspace
from utils.seeding import set_global_seeds

OBJ = [{"name": "val_accuracy", "column": "val_acc"}, {"name": "inference_ms", "column": "latency_ms"}]
_TABLE = {}


def table():
    if "t" not in _TABLE:
        _TABLE["t"] = synthetic_table(NATS_TSS)
    return _TABLE["t"]


class _Spy:
    """eval_func wrapper that records every call (generation and candidate ids)."""

    def __init__(self, ev):
        self.ev, self.calls = ev, []

    def __call__(self, decoded_params, decoded_nets, generation=None):
        self.calls.append((generation, [p["candidate_id"] for p in decoded_params]))
        return self.ev(decoded_params, decoded_nets, generation=generation)


class Engine(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="moead_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def engine(self, gens=5, pop=20, seed=1, path=None, archive_source="survivors", **kw):
        path = path or tempfile.mkdtemp(dir=self.dir)
        ev = BenchmarkEvaluator(table(), NATS_TSS, OBJ, allow_test_in_search=False)
        spy = _Spy(ev)
        set_global_seeds(seed)
        e = MOEAD(eval_func=spy, experiment_path=path, objectives=[o["name"] for o in OBJ],
                  log_file=os.path.join(path, "log"), log_level="NONE",
                  data_file=os.path.join(path, "d.pkl"), T=kw.pop("T", 4), **kw)
        e.archive_source = archive_source
        e.archive_identity = "genotype" if archive_source == "evaluated" else "id"
        e.initialize_ga(population_size=pop, num_generations=gens, max_num_nodes=NATS_TSS.num_genes,
                        fn_list=list(NATS_TSS.alphabet), params_ranges={}, crossover_rate=1.0,
                        mutation_rate=1 / 6, early_stopping=False, elitism=False, patience=10 ** 9,
                        mutation_strategy="standard")
        return e, ev, spy

    def test_each_evaluation_once_and_g_times_n_requests(self):
        e, ev, spy = self.engine(gens=6)
        e.evolve()
        self.assertEqual(ev.num_requests, 6 * 20)                # G*N, as NSGA-II/III
        self.assertEqual(e.total_eval, ev.num_requests)
        self.assertEqual(len(spy.calls[0][1]), 20)               # initial population, once
        self.assertTrue(all(len(c) == 1 for _, c in spy.calls[1:]))
        # candidate ids are the subproblem indices: {gen}_{i} model directories never collide
        for g in range(1, 6):
            self.assertEqual([c[0] for gen, c in spy.calls[1:] if gen == g], list(range(20)))

    def test_batch_mode_one_call_per_generation(self):
        e, ev, spy = self.engine(gens=6, evaluation="batch")
        e.evolve()
        self.assertEqual(ev.num_requests, 6 * 20)
        self.assertEqual([len(c) for _, c in spy.calls], [20] * 6)

    def test_weights_neighbourhoods_and_lattice_check(self):
        e, _, _ = self.engine()
        np.testing.assert_allclose(e.weights.sum(1), 1.0)
        self.assertEqual(len(e.weights), comb(19 + 1, 1))
        self.assertEqual(e.divisions, 19)
        self.assertTrue(all(e.neighbors[i, 0] == i for i in range(20)))
        with self.assertRaises(ValueError):                      # 13 lattice points != 20
            self.engine(divisions=12)
        with self.assertRaises(ValueError):                      # T > N
            self.engine(T=21)
        with self.assertRaises(ValueError):
            self.engine(normalization="nadir")
        with self.assertRaises(ValueError):
            self.engine(eliminate_duplicates=True)               # no retry limit

    def test_ideal_point_and_population_values(self):
        e, ev, _ = self.engine(gens=5, normalization="population")
        e.evolve()
        F = ev.trace()["objectives"]
        np.testing.assert_allclose(e.z, [-F[:, 0].max(), F[:, 1].min()])
        rows = [ev.table.row_of(NATS_TSS.to_arch_str([NATS_TSS.alphabet[g] for g in x])) for x in e.population]
        np.testing.assert_allclose(e.fitnesses, ev._values[rows])

    def test_population_ids_track_the_children_that_replace(self):
        e, _, _ = self.engine(gens=4)
        e.evolve()
        evaluated = {f"{g}_{i}" for g in range(4) for i in range(20)}
        self.assertTrue(set(e.population_ids) <= evaluated)
        self.assertTrue(any(not pid.startswith("0_") for pid in e.population_ids))
        self.assertGreater(e.replacements, 0)

    def test_evaluated_archive_is_the_nondominated_set_of_everything_evaluated(self):
        e, ev, _ = self.engine(gens=5, archive_source="evaluated")
        e.evolve()
        t = ev.trace()
        F = np.c_[-t["objectives"][:, 0], t["objectives"][:, 1]]
        nd = {tuple(a) for a in F if not np.any(np.all(F <= a, 1) & np.any(F < a, 1))}
        arch = np.asarray(e.pareto_global_fitnesses)
        self.assertEqual({tuple(x) for x in np.c_[-arch[:, 0], arch[:, 1]]}, nd)

    def test_duplicate_elimination(self):
        for mode in ("steady", "batch"):
            e, ev, _ = self.engine(gens=10, evaluation=mode, eliminate_duplicates=True, duplicate_retry_limit=50)
            e.evolve()
            c = ev.counters()
            self.assertEqual(c["repeated_requests"], e.dedup_stats["forced_duplicates"], mode)
            self.assertEqual(c["evaluation_requests"], 200)

    def test_same_seed_same_trace(self):
        runs = []
        for _ in range(2):
            e, ev, _ = self.engine(gens=5, seed=7)
            e.evolve()
            runs.append(ev.trace()["row"])
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_resume_continues_the_same_run(self):
        full, ev_full, _ = self.engine(gens=6, seed=3)
        full.evolve()
        path = tempfile.mkdtemp(dir=self.dir)
        part, ev_a, spy = self.engine(gens=6, seed=3, path=path)

        class Interrupted(Exception):
            pass
        inner = spy.ev

        def crash(decoded_params, decoded_nets, generation=None):
            if generation == 4:                  # checkpoint of generation 3 already written
                raise Interrupted()
            return inner(decoded_params, decoded_nets, generation=generation)
        spy.ev = crash
        with self.assertRaises(Interrupted):
            part.evolve()
        resumed, ev_b, _ = self.engine(gens=6, seed=99, path=path)
        self.assertEqual(load_checkpoint(resumed), 3)
        resumed.evolve()
        rows = np.r_[ev_a.trace()["row"], ev_b.trace()["row"]]
        np.testing.assert_array_equal(rows, ev_full.trace()["row"])   # nothing evaluated twice
        np.testing.assert_array_equal(resumed.population, full.population)
        self.assertEqual(resumed.population_ids, full.population_ids)


class BenchmarkLayer(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(budget=200)

    def tearDown(self):
        shutil.rmtree(self.ws.dir, ignore_errors=True)

    def test_b_sol_run(self):
        meta = self.ws.run("moead_n20_t4_norm_dedup", seed=3)
        self.assertEqual(meta["status"], "ok")
        c = meta["counters"]
        self.assertEqual((c["evaluation_requests"], c["engine_total_eval"]), (200, 200))
        self.assertEqual(meta["effective_parameters"]["num_generations"], 10)
        self.assertEqual(c["repeated_requests"], meta["dedup_stats"]["forced_duplicates"])

    def test_b_dist_run_stops_at_the_distinct_budget(self):
        p = dict(self.ws.protocol, budget=400, budget_currency="distinct", distinct_budget=150,
                 name="synthetic_bdist")
        from run_benchmark_search import run_one
        meta = run_one(self.ws.write("protocol_bdist.yaml", p),
                       self.ws.variant_path("moead_n20_t4_none_dedup"), 2, self.ws.out)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["counters"]["unique_architectures"], 150)

    def test_schema(self):
        from benchmarks import variants as V
        v = V.load_yaml(os.path.join(self.ws.dir, os.path.basename(self.ws.variant_path("moead_n20_t4_norm_dedup"))))
        for bad in ({"evaluation": "async"}, {"neighbourhood_size": 21}, {"scalarization": "pbi"}):
            with self.assertRaises(ValueError):
                V.validate_variant(dict(v, **bad))


if __name__ == "__main__":
    unittest.main()
