"""MOEA/D of Zhang & Li (2007): algorithms/ga/moead_zl2007.py and its benchmark integration."""
import os
import shutil
import sys
import unittest
from math import comb

import numpy as np

from algorithms.ga.moead_zl2007 import (CategoricalOps, MOEADCore, neighbourhoods, tchebycheff,
                                        weight_vectors)
from tests.benchmarks._helpers import Workspace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _RecordingOps(CategoricalOps):
    """Categorical operators that record the parents of every child."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.parents = []

    def variation(self, xa, xb, rng):
        self.parents.append((self.key(xa), self.key(xb)))
        return super().variation(xa, xb, rng)


def _toy_evaluate(xs, gen):
    """Two conflicting objectives on 6 genes with 5 symbols (minimisation)."""
    X = np.array(xs, dtype=float)
    return np.c_[X.sum(1), (4 - X).sum(1) + 0.1 * X[:, 0]]


def _core(seed=1, H=9, T=3, dedup=False, replacement="leq", normalization="none", ops=None,
          evaluate=_toy_evaluate):
    ops = ops or CategoricalOps(6, 5, 1.0, 1 / 6)
    return MOEADCore(2, H, T, ops, evaluate, np.random.default_rng(seed), normalization=normalization,
                     replacement=replacement, eliminate_duplicates=dedup,
                     duplicate_retry_limit=50 if dedup else None)


class WeightsAndNeighbourhoods(unittest.TestCase):
    def test_whole_lattice_summing_to_one(self):
        for M, H in ((2, 19), (2, 99), (3, 5), (3, 23)):
            W = weight_vectors(M, H)
            self.assertEqual(len(W), comb(H + M - 1, M - 1))
            np.testing.assert_allclose(W.sum(1), 1.0)
            self.assertEqual(len(np.unique(W.round(12), axis=0)), len(W))
            for e in np.eye(M):           # the extreme weights are always present
                self.assertTrue(np.any(np.all(np.isclose(W, e), axis=1)))

    def test_neighbourhood_is_the_t_closest_with_itself_first(self):
        W = weight_vectors(3, 5)
        B = neighbourhoods(W, 6)
        D = np.linalg.norm(W[:, None] - W[None], axis=2)
        for i in range(len(W)):
            self.assertEqual(B[i, 0], i)
            self.assertEqual(len(set(B[i])), 6)
            outside = np.setdiff1d(np.arange(len(W)), B[i])
            self.assertLessEqual(D[i, B[i]].max(), D[i, outside].min() + 1e-12)

    def test_two_objective_neighbourhoods_are_contiguous(self):
        B = neighbourhoods(weight_vectors(2, 19), 4)
        for i, b in enumerate(B):
            self.assertEqual(max(b) - min(b), 3, (i, b))

    def test_tchebycheff_and_normalisation(self):
        F = np.array([[3.0, 10.0]])
        z = np.array([1.0, 0.0])
        self.assertAlmostEqual(tchebycheff(F, np.array([0.5, 0.5]), z)[0], 5.0)
        self.assertAlmostEqual(tchebycheff(F, np.array([0.5, 0.5]), z, scale=np.array([2.0, 20.0]))[0], 0.5)

    def test_invalid_options_are_rejected(self):
        ops = CategoricalOps(6, 5, 1.0, 0.1)
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            MOEADCore(2, 9, 1, ops, _toy_evaluate, rng)
        with self.assertRaises(ValueError):
            MOEADCore(2, 9, 3, ops, _toy_evaluate, rng, normalization="nadir")
        with self.assertRaises(ValueError):
            MOEADCore(2, 9, 3, ops, _toy_evaluate, rng, eliminate_duplicates=True)


class Algorithm(unittest.TestCase):
    def test_exactly_one_evaluation_per_child_and_no_reevaluation(self):
        calls = []

        def ev(xs, gen):
            calls.append((gen, len(xs)))
            return _toy_evaluate(xs, gen)
        c = _core(evaluate=ev)
        c.run(7)
        self.assertEqual(c.evaluations, 10 * 8)
        self.assertEqual(calls[0], (0, 10))                       # initial population, once
        self.assertTrue(all(n == 1 for _, n in calls[1:]))        # then one child per call
        self.assertEqual(len(calls), 1 + 7 * 10)

    def test_parents_come_from_the_neighbourhood(self):
        ops = _RecordingOps(6, 5, 1.0, 1 / 6)
        c = _core(ops=ops)
        c.initialize()
        for i in range(c.N):
            before = {ops.key(c.X[j]) for j in c.B[i]}
            c.step(i)
            self.assertTrue(set(ops.parents[-1]) <= before)

    def test_ideal_point_is_the_best_value_seen(self):
        seen = []

        def ev(xs, gen):
            F = _toy_evaluate(xs, gen)
            seen.append(F)
            return F
        c = _core(evaluate=ev)
        c.run(5)
        np.testing.assert_allclose(c.z, np.vstack(seen).min(0))

    def test_replacement_rule_on_ties(self):
        """With <= a child equal in g replaces the neighbour (paper); with < it does not."""
        const = lambda xs, gen: np.ones((len(xs), 2))   # noqa: E731  every solution ties
        for rule, expected in (("leq", True), ("lt", False)):
            c = _core(evaluate=const, replacement=rule, seed=3)
            c.initialize()
            before = [ops_key for ops_key in map(c.ops.key, c.X)]
            c.step(0)
            changed = any(c.ops.key(c.X[j]) != before[j] for j in c.B[0])
            self.assertEqual(c.stats["replacements"] > 0, expected, rule)
            self.assertTrue(changed or not expected)

    def test_population_stores_the_values_of_its_members(self):
        c = _core()
        c.run(5)
        np.testing.assert_allclose(c.FV, _toy_evaluate(c.X, None))

    def test_normalisation_uses_population_maximum(self):
        c = _core(normalization="population")
        c.initialize()
        np.testing.assert_allclose(c._scale(), np.maximum(c.FV.max(0) - c.z, 0) + (c.FV.max(0) - c.z <= 0))

    def test_duplicate_elimination_against_the_whole_history(self):
        c = _core(dedup=True, H=19, T=4)
        keys = []
        orig = c._eval

        def spy(xs):
            keys.extend(map(c.ops.key, xs))
            return orig(xs)
        c._eval = spy
        c.run(20)
        repeats = len(keys) - len(set(keys))
        self.assertEqual(repeats, c.stats["forced_duplicates"])
        self.assertEqual(len(set(keys[:c.N])), c.N)

    def test_same_seed_same_run_and_different_seed_differs(self):
        a, b, d = _core(seed=5), _core(seed=5), _core(seed=6)
        for c in (a, b, d):
            c.run(6)
        self.assertTrue(np.array_equal(np.array(a.X), np.array(b.X)))
        np.testing.assert_array_equal(a.FV, b.FV)
        self.assertFalse(np.array_equal(np.array(a.X), np.array(d.X)))

    def test_converges_on_zdt1(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))
        import moead_validation as V
        core, _ = V.run_ours("ZDT1", 1, generations=60)
        self.assertLess(V.d_metric(core.FV, V.true_front("ZDT1")), 0.05)


class BenchmarkIntegration(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(budget=200)

    def tearDown(self):
        shutil.rmtree(self.ws.dir, ignore_errors=True)

    def test_b_sol_run_counts_every_request_once(self):
        meta = self.ws.run("moead_zl2007_n20_t4_norm_dedup", seed=3)
        self.assertEqual(meta["status"], "ok")
        c = meta["counters"]
        self.assertEqual(c["evaluation_requests"], 200)
        self.assertEqual(c["engine_total_eval"], 200)
        eff = meta["effective_parameters"]
        self.assertEqual(eff["num_generations"], 9)
        self.assertTrue(eff["weights_sum_to_one"])
        # duplicate elimination: repeated requests are exactly the forced duplicates
        self.assertEqual(c["repeated_requests"], meta["dedup_stats"]["forced_duplicates"])
        # final archive: non-dominated set of the evaluated architectures
        arch = np.array(meta["final_archive"]["objectives"])
        F = np.c_[-arch[:, 0], arch[:, 1]]
        for a in F:
            self.assertFalse(np.any(np.all(F <= a, 1) & np.any(F < a, 1)))

    def test_same_seed_gives_identical_trace(self):
        m1 = self.ws.run("moead_zl2007_n20_t4_norm_dedup", seed=4, out=os.path.join(self.ws.dir, "a"))
        m2 = self.ws.run("moead_zl2007_n20_t4_norm_dedup", seed=4, out=os.path.join(self.ws.dir, "b"))
        t = [np.load(os.path.join(self.ws.dir, d, "synthetic_test", "moead_zl2007_n20_t4_norm_dedup",
                                  "seed_004", "eval_trace.npz"))["row"] for d in ("a", "b")]
        np.testing.assert_array_equal(t[0], t[1])
        self.assertEqual(m1["final_archive"], m2["final_archive"])

    def test_b_dist_stops_at_the_distinct_budget(self):
        p = dict(self.ws.protocol, budget=400, budget_currency="distinct", distinct_budget=150,
                 name="synthetic_bdist")
        path = self.ws.write("protocol_bdist.yaml", p)
        from run_benchmark_search import run_one
        meta = run_one(path, self.ws.variant_path("moead_zl2007_n20_t4_none_dedup"), 2, self.ws.out)
        c = meta["counters"]
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(c["unique_architectures"], 150)
        self.assertEqual(c["engine_total_eval"], c["evaluation_requests"])

    def test_schema_rejects_inconsistent_lattice_and_archive(self):
        from benchmarks import variants as V
        v = V.load_yaml(os.path.join(ROOT, "benchmark_configs", "variants", "moead_zl2007_n20_t4_norm_dedup.yaml"))
        with self.assertRaises(ValueError):
            V.validate_variant(dict(v, archive_source="survivors"))
        with self.assertRaises(ValueError):
            V.validate_variant(dict(v, scalarization="pbi"))
        from benchmarks.evaluator import BenchmarkEvaluator
        from benchmarks.spaces import NATS_TSS
        ev = BenchmarkEvaluator(self.ws.table, NATS_TSS, self.ws.protocol["objectives"], allow_test_in_search=False)
        with self.assertRaises(ValueError):
            V.build_engine(dict(v, weight_divisions=18), NATS_TSS, ev, os.path.join(self.ws.dir, "x"), 200, seed=1)

    def test_resume_is_refused(self):
        from run_benchmark_search import run_one
        with self.assertRaises(ValueError):
            run_one(self.ws.protocol_path, self.ws.variant_path("moead_zl2007_n20_t4_norm_dedup"), 1,
                    self.ws.out, resume=True)


if __name__ == "__main__":
    unittest.main()
