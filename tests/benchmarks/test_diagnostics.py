"""Indicators and diagnostics used by the Stage-2 analysis."""
import unittest

import numpy as np

from benchmarks.diagnostics import (a12, extreme_direction_gap, front_quality, holm, mean_pairwise_jsd,
                                    normalized_entropy, reference_front)
from benchmarks.pareto_tools import nondominated_mask, to_min
from benchmarks.spaces import NATS_TSS
from benchmarks.synthetic import synthetic_table


class Indicators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_table(NATS_TSS)
        cls.ref = reference_front(cls.table, ["val_acc", "latency_ms"], ["max", "min"])
        cls.F = to_min(np.column_stack([cls.table.column("val_acc"), cls.table.column("latency_ms")]),
                       ["max", "min"])

    def test_nondominated_mask_matches_brute_force(self):
        rng = np.random.default_rng(1)
        F = rng.integers(0, 6, size=(80, 3)).astype(float)
        brute = [not any(np.all(F[k] <= F[i]) and np.any(F[k] < F[i]) for k in range(80)) for i in range(80)]
        self.assertEqual(list(nondominated_mask(F)), brute)

    def test_exact_front_scores_perfectly(self):
        q = front_quality(self.F[self.ref["rows"]], self.ref["rows"], self.ref)
        self.assertAlmostEqual(q["hv_ratio"], 1.0)
        self.assertAlmostEqual(q["igd_plus"], 0.0)
        self.assertEqual(q["exact_front_found"], len(self.ref["rows"]))

    def test_whole_table_contains_the_front_and_subsets_score_lower(self):
        rows = np.arange(len(self.table))
        self.assertAlmostEqual(front_quality(self.F, rows, self.ref)["hv_ratio"], 1.0)
        sub = rows[::50]
        self.assertLess(front_quality(self.F[sub], sub, self.ref)["hv_ratio"], 1.0)

    def test_pmf_statistics(self):
        P = np.full((5, 6, 5), 0.2)
        self.assertAlmostEqual(normalized_entropy(P), 1.0)
        self.assertAlmostEqual(mean_pairwise_jsd(P), 0.0)
        P[0, :, :] = [0.6, 0.1, 0.1, 0.1, 0.1]
        dirs = [[0, 1], [1, 0], [.25, .75], [.75, .25], [.5, .5]]
        self.assertGreater(extreme_direction_gap(P, dirs, [0, 1, 2, 3, 4]), 0)
        self.assertGreater(mean_pairwise_jsd(P), 0)

    def test_extreme_direction_gap_for_three_and_four_objectives(self):
        u = [0.6, 0.1, 0.1, 0.1, 0.1]
        P = np.full((5, 6, 5), 0.2)
        P[0] = u                                               # only the first axis differs
        tv = 0.5 * np.abs(np.array(u) - 0.2).sum()             # 0.4
        dirs3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [.5, 0, .5]]
        self.assertAlmostEqual(extreme_direction_gap(P, dirs3, [0, 1, 2, 3, 4]), 2 * tv / 3)
        dirs4 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [.5, .5, 0, 0]]
        self.assertAlmostEqual(extreme_direction_gap(P, dirs4, [0, 1, 2, 3, 4]), 3 * tv / 6)
        # an objective without an axis direction: undefined
        self.assertTrue(np.isnan(extreme_direction_gap(P, [[1, 0, 0], [0, 1, 0], [.5, 0, .5]], [0, 1, 2])))

    def test_statistics_helpers(self):
        self.assertEqual(a12([2, 3], [0, 1]), 1.0)
        self.assertEqual(a12([1], [1]), 0.5)
        self.assertTrue(np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))


if __name__ == "__main__":
    unittest.main()


class RequestCheckpoints(unittest.TestCase):
    """HV/HV* and IGD+ at fixed request counts are those of the trace prefix."""

    def test_checkpoints_are_prefix_indicators(self):
        from benchmarks import indicators as I
        from benchmarks.diagnostics import diagnose_run
        from tests.benchmarks._helpers import Workspace, load_trace
        ws = Workspace(budget=500)
        try:
            meta = ws.run("moqnas_topk_directed_xover")
            d = diagnose_run(ws.run_dir(meta), ws.table)
            tr = load_trace(ws.run_dir(meta))
            ref = reference_front(ws.table, ["val_acc", "latency_ms"], ["max", "min"])
            order = np.lexsort((tr["position"], tr["generation"]))
            F = to_min(np.column_stack([ws.table.column(c)[tr["row"][order]] for c in ("val_acc", "latency_ms")]),
                       ["max", "min"])
            for c in (100, 250, 500):
                self.assertAlmostEqual(d[f"hv_at_{c}"], I.hv_ratio(F[:c], ref))
                self.assertAlmostEqual(d[f"igdp_at_{c}"], I.igd_plus_to_front(F[:c], ref))
            self.assertLessEqual(d["hv_at_100"], d["hv_at_250"])
            self.assertLessEqual(d["hv_at_250"], d["hv_at_500"])
            self.assertAlmostEqual(d["hv_at_500"], d["trace_hv_ratio"])
            self.assertNotIn("hv_at_1000", d)        # beyond the budget: not reported
        finally:
            ws.cleanup()
