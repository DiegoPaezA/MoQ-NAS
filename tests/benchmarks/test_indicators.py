"""Indicators with a common per-instance reference: HV/HV*, IGD+, anytime HV, HV-AUC
and their edge cases (empty sets, dominance, reference point, missing data, M = 2..4)."""
import os
import tempfile
import unittest

import numpy as np

from benchmarks import indicators as I
from benchmarks.pareto_tools import nondominated_mask, to_min
from benchmarks.spaces import NATS_TSS
from benchmarks.synthetic import synthetic_table
from benchmarks.table import BenchmarkTable

PROBLEMS = {
    2: (["val_acc", "latency_ms"], ["max", "min"]),
    3: (["val_acc", "latency_ms", "params"], ["max", "min", "min"]),
    4: (["val_acc", "latency_ms", "params", "test_acc"], ["max", "min", "min", "max"]),
}


class Indicators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_table(NATS_TSS)
        cls.refs = {M: I.build_reference(cls.table, c, s) for M, (c, s) in PROBLEMS.items()}

    def F(self, M):
        cols, senses = PROBLEMS[M]
        return to_min(np.column_stack([self.table.column(c) for c in cols]), senses)

    def test_exact_front_scores_one_and_zero(self):
        for M, ref in self.refs.items():
            front = np.asarray(ref["front"])
            self.assertAlmostEqual(I.hv_ratio(front, ref), 1.0, places=12, msg=M)
            self.assertAlmostEqual(I.igd_plus_to_front(front, ref), 0.0, places=12, msg=M)
            self.assertEqual(I.exact_front_found(ref["rows"], front, ref), len(ref["rows"]))
            self.assertGreater(ref["hv_star"], 0)

    def test_whole_table_equals_exact_front(self):
        for M, ref in self.refs.items():
            self.assertAlmostEqual(I.hv_ratio(self.F(M), ref), 1.0, places=12, msg=M)

    def test_empty_set(self):
        for M, ref in self.refs.items():
            empty = np.empty((0, M))
            self.assertEqual(I.hv_ratio(empty, ref), 0.0)
            self.assertEqual(I.igd_plus_to_front(empty, ref), float("inf"))
            self.assertEqual(I.exact_front_found([], empty, ref), 0)

    def test_dominated_points_do_not_change_indicators(self):
        rng = np.random.default_rng(0)
        for M, ref in self.refs.items():
            F = self.F(M)
            sub = F[rng.choice(len(F), 300, replace=False)]
            nd = sub[nondominated_mask(sub)]
            worse = nd + np.abs(rng.normal(0.1, 0.05, nd.shape))      # dominated copies
            both = np.vstack([nd, worse])
            self.assertAlmostEqual(I.hv_ratio(both, ref), I.hv_ratio(nd, ref), places=12)
            self.assertAlmostEqual(I.igd_plus_to_front(both, ref), I.igd_plus_to_front(nd, ref), places=12)
            self.assertLess(I.hv_ratio(sub, ref), 1.0)

    def test_points_beyond_the_reference_point_contribute_nothing(self):
        for M, ref in self.refs.items():
            ideal, nadir = np.asarray(ref["ideal"]), np.asarray(ref["nadir"])
            far = (nadir + 0.2 * (nadir - ideal + 1.0))[None, :]           # normalised > 1.1 everywhere
            self.assertEqual(I.hv_ratio(far, ref), 0.0)
            single = (ideal + 1.2 * (nadir - ideal))[None, :]
            single[0, 0] = ideal[0]                                           # beyond 1.1 in the others
            self.assertEqual(I.hv_ratio(single, ref), 0.0)

    def test_missing_values_are_errors(self):
        ref = self.refs[2]
        with self.assertRaises(ValueError):
            I.hv_ratio(np.array([[0.0, np.nan]]), ref)
        with self.assertRaises(ValueError):
            I.anytime_hv(np.array([[0.0, np.inf]]), ref)
        cols = dict(self.table.columns)
        bad = cols["latency_ms"].copy()
        bad[7] = np.nan
        cols["latency_ms"] = bad
        t = BenchmarkTable(self.table.arch_strs, cols, self.table.metadata)
        with self.assertRaises(ValueError):
            I.build_reference(t, *PROBLEMS[2])

    def test_dimension_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            I.hv_ratio(np.zeros((3, 3)), self.refs[2])

    def test_anytime_curve(self):
        rng = np.random.default_rng(1)
        for M, ref in self.refs.items():
            F = self.F(M)[rng.choice(len(self.F(M)), 400, replace=False)]
            t, hv = I.anytime_hv(F, ref, budget=400, points=20)
            self.assertEqual(list(t), list(range(20, 401, 20)))
            self.assertTrue(np.all(np.diff(hv) >= -1e-12), "anytime HV must be non-decreasing")
            for k in (0, 7, 19):        # incremental ND == ND of the prefix
                self.assertAlmostEqual(hv[k], I.hv_ratio(F[:t[k]], ref), places=12)
            auc = I.hv_auc(F, ref, budget=400, points=20)
            self.assertAlmostEqual(auc, hv.mean(), places=12)
            self.assertTrue(0.0 <= auc <= hv[-1] <= 1.0 + 1e-12)
            with self.assertRaises(ValueError):
                I.anytime_hv(F, ref, budget=401)

    def test_reference_round_trip_and_table_check(self):
        ref = self.refs[3]
        d = tempfile.mkdtemp()
        path = os.path.join(d, "r.json")
        I.save_reference(ref, path)
        self.table.sha256 = "x" * 64
        try:
            loaded = I.load_reference(path)
            self.assertEqual(loaded["rows"], ref["rows"])
            self.assertAlmostEqual(I.hv_ratio(np.asarray(loaded["front"]), loaded), 1.0, places=12)
            other = BenchmarkTable(self.table.arch_strs, self.table.columns, self.table.metadata, sha256="y" * 64)
            with self.assertRaises(ValueError):
                I.load_reference(path, other)
        finally:
            self.table.sha256 = ""


if __name__ == "__main__":
    unittest.main()
