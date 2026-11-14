"""NSGA-III normalization: an infinite intercept must fall back to the nadir.

If the extreme-point system gives a_j == 0, the intercept 1/a_j is infinite and,
without the fallback, objective j is normalized to 0 for every point and stops
counting in the niching. Run from the repository root:
    python -m unittest discover -s tests/benchmarks -t .
"""
import unittest
import warnings

import numpy as np

from algorithms.ga.nsga3 import NSGA3

# Population (minimization, M = 3) whose extreme points give a_3 == 0.
DEGENERATE = np.array([[1, 3, 1], [2, 1, 3], [2, 3, 2], [2, 1, 0], [0, 2, 2], [2, 0, 3]], dtype=float)


class NSGA3Normalization(unittest.TestCase):
    def setUp(self):
        self.nsga3 = NSGA3.__new__(NSGA3)     # _normalize uses no instance state

    def test_infinite_intercept_falls_back_to_nadir(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")    # no division-by-zero warnings either
            Fn = self.nsga3._normalize(DEGENERATE)
        self.assertTrue(np.all(np.isfinite(Fn)))
        Ft = DEGENERATE - DEGENERATE.min(axis=0)
        np.testing.assert_allclose(Fn, Ft / Ft.max(axis=0))
        self.assertTrue(np.all(Fn.max(axis=0) > 0))

    def test_regular_case_uses_the_intercepts(self):
        # Points on the plane x + y + z = 1: intercepts are 1, normalization is the identity.
        F = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.3, 0.5]], dtype=float)
        np.testing.assert_allclose(self.nsga3._normalize(F), F)


if __name__ == "__main__":
    unittest.main()
