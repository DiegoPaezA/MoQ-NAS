"""Offline 4E.1 elite selectors (analysis only; MoQ-NAS does not use them)."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stage4e1_elite_selection as S  # noqa: E402
from algorithms.qnas.helpers.moea_helper import MOEADHelper, MOEAConfig  # noqa: E402


def _pool(n=30, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.random((n, 2))
    G = rng.integers(0, 5, size=(n, 6))
    return g, G


class TestSelectors(unittest.TestCase):
    def test_ws_matches_engine_without_ties(self):
        g, G = _pool()
        h = MOEADHelper(2, ["max", "min"], 5, MOEAConfig(moead_q_low=0.0, moead_q_high=0.9, topP_mult=1))
        cons = h._quantile_thresholds(g)
        for lam in ([1, 0], [0, 1], [0.3, 0.7]):
            lam = np.asarray(lam, float)
            self.assertEqual(set(h.elite_indices(g, cons, lam, 5)), set(S.select("WS", g, lam, G)))

    def test_tchebycheff_best_is_nondominated(self):
        g, G = _pool(seed=1)
        for lam in ([1, 0], [0.5, 0.5], [0.2, 0.8]):
            best = S.select("TCH", g, np.asarray(lam, float), G, k=1)[0]
            self.assertFalse(np.any(np.all(g >= g[best], axis=1) & np.any(g > g[best], axis=1)))

    def test_tchebycheff_reaches_nonconvex_point(self):
        # (0.5, 0.5) is on the front but not on its convex hull: WS never picks it, TCH at [.5,.5] does.
        g = np.array([[1.0, 0.0], [0.0, 1.0], [0.45, 0.45]] + [[0.1, 0.1]] * 5)
        G = np.arange(len(g) * 6).reshape(len(g), 6) % 5
        lam = np.array([0.5, 0.5])
        self.assertNotEqual(S.select("WS", g, lam, G, k=1)[0], 2)
        self.assertEqual(S.select("TCH", g, lam, G, k=1)[0], 2)

    def test_accuracy_floor(self):
        g, G = _pool(seed=2)
        sel = S.select("WS_F", g, np.array([0.0, 1.0]), G)
        self.assertTrue(np.all(g[sel, 0] >= np.median(g[:, 0])))

    def test_distinct_functions(self):
        g = np.array([[0.9, 0.9], [0.8, 0.8], [0.7, 0.7], [0.6, 0.6], [0.5, 0.5], [0.4, 0.4]])
        empty = [0, 0, 0, 0, 0, 0]          # no input->output path
        dead = [0, 0, 2, 0, 0, 0]           # 2<-1 alone is dead: same function as empty
        G = np.array([empty, dead, [0, 0, 0, 3, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 2, 0, 0], [3, 0, 0, 0, 3, 0]])
        sel = S.select("WS_FD", g, np.array([0.5, 0.5]), G)
        self.assertNotIn(1, sel)
        self.assertEqual(len({S.A.tss_canonical(G[i]) for i in sel}), 5)


if __name__ == "__main__":
    unittest.main()
