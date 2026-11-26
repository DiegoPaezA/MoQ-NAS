"""Improvement round of the F2 surrogate (pairwise network, blend, CV comparison and selection rule). Synthetic data only."""
import pickle
import unittest

import numpy as np

from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import pairwise as R


def data(n=160, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    X[:, 5] = 1.0                                          # a constant feature must not break the standardization
    y = 90 + X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + rng.normal(0, 0.05, n)
    return X, y


class Fixed:
    def __init__(self, column, spread=0.1):
        self.column, self.spread = column, spread

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, self.column], np.full(len(X), self.spread)


class Network(unittest.TestCase):
    def setUp(self):
        self.X, self.y = data()
        self.make = lambda: R.PairwiseNet(0.5, epochs=80, members=2)

    def test_learns_the_order_in_accuracy_points(self):
        mu, sd = self.make().fit(self.X[:120], self.y[:120]).predict(self.X[120:])
        self.assertGreater(C.spearman(self.y[120:], mu), 0.85)
        self.assertLess(abs(mu.mean() - self.y[120:].mean()), 0.4)
        self.assertTrue(np.all(sd >= 0))

    def test_same_result_twice_picklable_and_leaves_the_torch_state(self):
        import torch
        torch.manual_seed(5)
        state, threads = torch.get_rng_state(), torch.get_num_threads()
        m = self.make().fit(self.X, self.y)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())
        again = self.make().fit(self.X, self.y).predict(self.X)[0]
        np.testing.assert_array_equal(m.predict(self.X)[0], again)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(self.X)[0], again)

    def test_no_gap_stops(self):
        with self.assertRaises(ValueError):
            R.PairwiseNet(0.0)


class Average(unittest.TestCase):
    def test_half_and_half_with_the_disagreement_in_the_spread(self):
        X = np.array([[1.0, 3.0]])
        mu, sd = R.Blend(Fixed(0, 0.3), Fixed(1)).fit(X, None).predict(X)
        self.assertEqual(mu.tolist(), [2.0])
        self.assertAlmostEqual(float(sd[0]), np.sqrt(0.09 + 1.0))


class Comparison(unittest.TestCase):
    def test_only_the_marked_rows_are_scored_and_folds_are_shared(self):
        y = np.random.default_rng(1).normal(90, 2, 100)
        flops = np.arange(100.0)
        mark = np.arange(100) < 60
        X = np.column_stack([np.where(mark, y, -y), -y])      # right on the marked rows only / always inverted
        got = R.cv_compare({"good": lambda: Fixed(0), "bad": lambda: Fixed(1)}, X, y, flops, {"min_gap": 0.5}, mark, repeats=2)
        self.assertEqual(got["good"]["dominance_error"], 0.0)
        self.assertEqual(got["good"]["mae"], 0.0)
        self.assertEqual(got["bad"]["dominance_error"], 1.0)
        self.assertEqual(got["good"]["folds"], 10)

    def test_the_selection_rule(self):
        def r(dom, rho=0.91, mae=0.35):
            return {"dominance_error": dom, "rho": rho, "mae": mae}
        base = r(0.14)
        self.assertEqual(R.choose({"base": base, "a": r(0.135)}, "base", 0.38), "base")               # gain too small
        self.assertEqual(R.choose({"base": base, "a": r(0.10, rho=0.90)}, "base", 0.38), "base")      # loses rank
        self.assertEqual(R.choose({"base": base, "a": r(0.10, mae=0.40)}, "base", 0.38), "base")      # error above the limit
        self.assertEqual(R.choose({"base": base, "a": r(0.12), "b": r(0.11, rho=0.907)}, "base", 0.38), "b")


if __name__ == "__main__":
    unittest.main()
