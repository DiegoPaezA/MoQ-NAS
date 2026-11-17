"""Stage X1: budget currencies (B_sol / B_dist) and duplicate elimination for NSGA-II/III."""
import os
import unittest

import numpy as np

from benchmarks import variants as V
from benchmarks.budget import distinct_curve, first_distinct, requests_to_reach
from benchmarks.evaluator import BenchmarkEvaluator, BudgetExhausted
from benchmarks.spaces import NATS_TSS
from tests.benchmarks._helpers import Workspace, load_trace


def _names(rows_ops):
    return [[NATS_TSS.alphabet[g] for g in r] for r in rows_ops]


class EvaluatorDistinctBudget(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace()
        self.objs = self.ws.protocol["objectives"]

    def tearDown(self):
        self.ws.cleanup()

    def _call(self, ev, genos):
        return ev([{"candidate_id": i} for i in range(len(genos))], _names(genos), generation=0)

    def test_requests_mode_is_unchanged(self):
        ev = BenchmarkEvaluator(self.ws.table, NATS_TSS, self.objs)
        a = [0, 1, 2, 3, 4, 0]
        for _ in range(5):
            self._call(ev, [a, a])
        c = ev.counters()
        self.assertEqual(set(c), {"evaluation_requests", "unique_architectures", "repeated_requests",
                                  "table_lookups", "invalid_candidates"})
        self.assertEqual((c["evaluation_requests"], c["unique_architectures"]), (10, 1))

    def test_repeats_are_free_and_budget_stops_the_next_batch(self):
        ev = BenchmarkEvaluator(self.ws.table, NATS_TSS, self.objs, distinct_budget=3, request_cap=50)
        a, b, c, d = [0] * 6, [1] * 6, [2] * 6, [3] * 6
        r1 = self._call(ev, [a, a, a])           # 3 requests, 1 distinct
        r2 = self._call(ev, [a, b])              # repeats: same values (cache), 2 distinct
        self.assertEqual(r1[0], r2[0])
        self._call(ev, [c, d])                   # crosses U=3 inside the batch: completed
        self.assertEqual(ev.counters()["unique_architectures"], 4)
        with self.assertRaises(BudgetExhausted):
            self._call(ev, [a])
        c = ev.counters()
        self.assertEqual(c["evaluation_requests"], 7)
        self.assertTrue(c["distinct_budget_reached"])
        self.assertEqual(c["stopped_by"], "distinct_budget")

    def test_request_cap_bounds_a_duplicate_heavy_search(self):
        ev = BenchmarkEvaluator(self.ws.table, NATS_TSS, self.objs, distinct_budget=5, request_cap=6)
        self._call(ev, [[0] * 6] * 4)
        with self.assertRaises(BudgetExhausted):
            self._call(ev, [[0] * 6] * 4)        # 8 > 6: refused before any lookup
        c = ev.counters()
        self.assertEqual((c["evaluation_requests"], c["stopped_by"]), (4, "request_cap"))
        self.assertFalse(c["distinct_budget_reached"])

    def test_invalid_settings(self):
        T, S = self.ws.table, NATS_TSS
        with self.assertRaises(ValueError):
            BenchmarkEvaluator(T, S, self.objs, request_cap=10)
        with self.assertRaises(ValueError):
            BenchmarkEvaluator(T, S, self.objs, distinct_budget=10, request_cap=5)
        with self.assertRaises(ValueError):
            BenchmarkEvaluator(T, S, self.objs, distinct_budget=10, request_cap=20, neutral_seed=1)


class TraceBudgetAnalysis(unittest.TestCase):
    def test_prefixes(self):
        rows = np.array([5, 5, 7, 5, 9, 9, 11])
        objs = np.arange(14, dtype=float).reshape(7, 2)
        self.assertEqual(requests_to_reach(rows, 3), 5)
        self.assertIsNone(requests_to_reach(rows, 5))
        self.assertEqual(distinct_curve(rows).tolist(), [1, 1, 2, 2, 3, 3, 4])
        r, o, ok = first_distinct(rows, objs, n_distinct=3)
        self.assertEqual((r.tolist(), ok), ([5, 7, 9], True))
        self.assertEqual(o[:, 0].tolist(), [0.0, 4.0, 8.0])
        r, _, ok = first_distinct(rows, objs, n_requests=4)
        self.assertEqual((r.tolist(), ok), ([5, 7], True))
        r, _, ok = first_distinct(rows, objs, n_distinct=10)
        self.assertEqual((len(r), ok), (4, False))
        with self.assertRaises(ValueError):
            first_distinct(rows, objs)


class ProtocolAndVariantSchema(unittest.TestCase):
    def setUp(self):
        self.p = {"name": "p", "space": "nats_tss", "table": "t", "budget": 200,
                  "allow_test_in_search": False, "objectives": [{"name": "a", "column": "b"}]}

    def test_protocol_currency(self):
        V.validate_protocol(self.p)
        self.assertEqual(V.budget_spec(self.p), {"currency": "requests", "requests": 200, "distinct": None})
        for bad in ({"distinct_budget": 50}, {"budget_currency": "distinct"},
                    {"budget_currency": "distinct", "distinct_budget": 300},
                    {"budget_currency": "money"}):
            with self.assertRaises(ValueError):
                V.validate_protocol({**self.p, **bad})
        ok = {**self.p, "budget_currency": "distinct", "distinct_budget": 100}
        V.validate_protocol(ok)
        self.assertEqual(V.budget_spec(ok)["distinct"], 100)

    def test_dedup_options(self):
        base = V.load_yaml(os.path.join(os.path.dirname(V.__file__), "..", "benchmark_configs",
                                        "variants", "nsga2.yaml"))
        V.validate_variant(base)
        V.validate_variant({**base, "eliminate_duplicates": True, "duplicate_retry_limit": 10})
        for bad in ({"eliminate_duplicates": True}, {"duplicate_retry_limit": 5},
                    {"eliminate_duplicates": "yes", "duplicate_retry_limit": 5},
                    {"eliminate_duplicates": True, "duplicate_retry_limit": 0}):
            with self.assertRaises(ValueError):
                V.validate_variant({**base, **bad})


class DuplicateElimination(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(budget=400)

    def tearDown(self):
        self.ws.cleanup()

    def _trace(self, variant, seed=1, **kw):
        m = self.ws.run(variant, seed=seed, **kw)
        return m, load_trace(self.ws.run_dir(m))

    def test_disabled_option_is_the_historical_engine(self):
        for v in ("nsga2", "nsga3_finite"):
            m0, t0 = self._trace(v)
            m1, t1 = self._trace(v, eliminate_duplicates=False)
            np.testing.assert_array_equal(t0["row"], t1["row"])
            np.testing.assert_array_equal(t0["objectives"], t1["objectives"])
            self.assertNotIn("eliminate_duplicates", m0["effective_parameters"])
            self.assertNotIn("dedup_stats", m0)
            self.assertLess(m0["counters"]["unique_architectures"], 400)

    def test_every_request_is_a_new_architecture_and_runs_are_reproducible(self):
        for v in ("nsga2", "nsga3_finite"):
            m, t = self._trace(v, eliminate_duplicates=True, duplicate_retry_limit=50)
            self.assertEqual(m["status"], "ok")
            self.assertEqual(m["counters"]["unique_architectures"], 400)
            self.assertEqual(m["dedup_stats"]["forced_duplicates"], 0)
            self.assertEqual(len(np.unique(t["row"])), len(t["row"]))
            self.assertTrue(m["effective_parameters"]["eliminate_duplicates"])
            _, t2 = self._trace(v, eliminate_duplicates=True, duplicate_retry_limit=50)
            np.testing.assert_array_equal(t["row"], t2["row"])

    def test_retry_limit_bounds_the_work(self):
        # No variation at all: every child is a clone of a parent and is rejected.
        m, t = self._trace("nsga2", eliminate_duplicates=True, duplicate_retry_limit=3,
                           crossover_rate=0.0, mutation_rate=0.0)
        s = m["dedup_stats"]
        gens = m["effective_parameters"]["num_generations"] - 1
        self.assertEqual(s["generations"], gens)
        self.assertEqual(s["mating_rounds"], 3 * gens)
        self.assertEqual(s["forced_duplicates"], 20 * gens)
        self.assertEqual(m["counters"]["evaluation_requests"], 400)

    def test_dedup_with_three_objectives_uses_nsga3_niching(self):
        self.ws.protocol["objectives"].append({"name": "params_m", "column": "params"})
        self.ws.protocol_path = self.ws.write("protocol3.yaml", self.ws.protocol)
        m, t = self._trace("nsga3_finite", eliminate_duplicates=True, duplicate_retry_limit=50)
        self.assertEqual(len(np.unique(t["row"])), 400)


class DistinctBudgetRuns(unittest.TestCase):
    """A B_dist run equals the prefix of the B_sol run with the same horizon."""

    def setUp(self):
        self.ws = Workspace(budget=400)
        sol = dict(self.ws.protocol)
        self.ws.protocol.update(name="synthetic_dist", budget_currency="distinct", distinct_budget=150)
        self.dist_path = self.ws.write("protocol_dist.yaml", self.ws.protocol)
        self.sol_path = self.ws.write("protocol_sol.yaml", sol)

    def tearDown(self):
        self.ws.cleanup()

    def _run(self, path, variant, **kw):
        self.ws.protocol_path = path
        m = self.ws.run(variant, **kw)
        return m, load_trace(self.ws.run_dir(m))

    def test_prefix_equivalence(self):
        for v, kw in (("random_search", {}), ("nsga2", {}),
                      ("nsga2", {"eliminate_duplicates": True, "duplicate_retry_limit": 50}),
                      ("moqnas_topk_directed_xover", {}), ("moqnas_frozen_noxover", {})):
            ms, ts = self._run(self.sol_path, v, **kw)
            md, td = self._run(self.dist_path, v, **kw)
            need = requests_to_reach(ts["row"], 150)
            with self.subTest(variant=v, **kw):
                if need is None:
                    self.assertEqual(md["status"], "distinct_budget_not_reached")
                    np.testing.assert_array_equal(td["row"], ts["row"])
                    continue
                self.assertEqual(md["status"], "ok")
                self.assertEqual(md["counters"]["stopped_by"], "distinct_budget")
                n = md["counters"]["evaluation_requests"]
                self.assertGreaterEqual(n, need)
                self.assertLess(n - need, 20)                     # < one batch of overshoot
                np.testing.assert_array_equal(td["row"], ts["row"][:n])
                np.testing.assert_array_equal(td["objectives"], ts["objectives"][:n])
                self.assertEqual(md["counters"]["engine_total_eval"], n)

    def test_b_dist_is_not_resumable_and_has_no_neutral_control(self):
        from run_benchmark_search import run_one
        vp = self.ws.variant_path("random_search")
        with self.assertRaises(ValueError):
            run_one(self.dist_path, vp, 1, self.ws.out, resume=True)
        with self.assertRaises(ValueError):
            run_one(self.dist_path, vp, 1, self.ws.out, neutral_objectives=True)


if __name__ == "__main__":
    unittest.main()
