"""F2 surrogate modeling (plan v2 §5-§6) on synthetic data: selection rule, F1 feature without leakage, learning curve, and the
guards that keep the sealed test and the F3 architectures out of the fitting data."""
import json
import os
import pickle
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

from benchmark_factory.surrogate import f2 as F  # noqa: E402
import nss_n5_surrogate_f2 as R  # noqa: E402


class Recorder:
    """Predicts the mean of what it saw; a row it was fitted with is recognisable."""
    def fit(self, X, y):
        self.seen, self.mean = set(X[:, 0]), float(np.mean(y))
        return self

    def predict(self, X):
        return np.array([1000.0 if v in self.seen else self.mean for v in X[:, 0]]), np.zeros(len(X))


class Rules(unittest.TestCase):
    def test_selection_by_rho_with_ties_decided_by_mae(self):
        v = {"a": {"rho": 0.900, "mae": 0.50}, "b": {"rho": 0.896, "mae": 0.40}, "c": {"rho": 0.894, "mae": 0.10}}
        self.assertEqual(F.select(v), "b")
        v["a"]["rho"] = 0.902
        self.assertEqual(F.select(v), "a")

    def test_f1_feature_is_out_of_fold_for_its_own_rows(self):
        Xf = np.arange(20, dtype=float).reshape(-1, 1)
        got = F.f1_feature(Xf, np.arange(20.0), [f"a{i}" for i in range(20)], np.array([[3.0], [99.0]]), ["a3", "new"], Recorder)
        self.assertNotEqual(got[0], 1000.0)          # never predicted by a fit that saw that row
        self.assertAlmostEqual(got[1], 9.5)

    def test_learning_curve(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 3))
        y = X @ [2.0, 1.0, 0.5] + rng.normal(0, 0.1, 120)
        c = F.learning_curve(lambda: F.make("ridge", {}), X, y, repeats=3)
        self.assertEqual([p["n"] for p in c["points"]], [24, 48, 96])
        self.assertLess(c["delta"], 0.01)
        with self.assertRaises(ValueError):
            F.learning_curve(lambda: F.make("ridge", {}), X, y, fractions=(1.0,))

    def test_every_family_fits_and_predicts(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 4))
        y = X[:, 0] + rng.normal(0, 0.1, 60)
        hgb = {"max_iter": 30, "min_samples_leaf": 5}
        for family in F.FAMILIES:
            mu, sd = F.make(family, hgb).fit(X, y).predict(X[:5])
            self.assertEqual((len(mu), len(sd)), (5, 5), family)
            self.assertTrue(np.all(sd >= 0))

    def test_every_fitted_family_survives_pickling(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 3))
        y = X[:, 0] + rng.normal(0, 0.1, 40)
        for family in F.FAMILIES:
            m = F.make(family, {"max_iter": 20, "min_samples_leaf": 5}).fit(X, y)
            np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(X[:4])[0], m.predict(X[:4])[0], err_msg=family)


class Guards(unittest.TestCase):
    def test_f1_rows_keep_only_the_train_role(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "l.json")
            json.dump({"rows": [{"arch_id": "a", "role": "train", "acc": 80.0}, {"arch_id": "b", "role": "test"},
                                {"arch_id": "c", "role": "val"}]}, open(path, "w"))     # no acc: it must not be touched
            self.assertEqual(R.f1_train_rows([path]), {"a": 80.0})

    def test_a_test_result_in_the_directory_stops_the_run(self):
        matrices = [{"jobs": [{"job_id": "j1", "arch_id": "a", "role": "train"}, {"job_id": "j2", "arch_id": "b", "role": "test"}]}]

        def put(d, job, arch):
            path = os.path.join(d, "results", job, "1")
            os.makedirs(path)
            json.dump({"status": "completed", "contract": {"arch_id": arch}, "metrics": {"val_accuracy": 0.9}, "env": {"instance_id": "1"}},
                      open(os.path.join(path, "result.json"), "w"))

        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                R.s2_rows(matrices, d)                    # missing train result
            put(d, "j1", "a")
            self.assertEqual([r[:2] for r in R.s2_rows(matrices, d)], [("a", "train")])
            put(d, "j2", "b")
            with self.assertRaises(SystemExit):
                R.s2_rows(matrices, d)

    def test_calibration_rows_exclude_f3_and_the_f1_test_role(self):
        rows = [{"arch_id": "a", "role": "train", "f2": 90}, {"arch_id": "b", "role": "test", "f2": 91},
                {"arch_id": "c", "role": "val", "f2": 92}]
        self.assertEqual([r[0] for r in R.calibration_rows(rows, {"c"})], ["a"])


if __name__ == "__main__":
    unittest.main()
