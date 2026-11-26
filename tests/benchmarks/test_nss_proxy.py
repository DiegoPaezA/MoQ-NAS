"""Proxy pilot on NSS-v1a: the predictor adapter, the hypervolume, the finalist rules and a short search through the
existing runner with a small stored predictor. Synthetic values only."""
import json
import os
import pickle
import shutil
import tempfile
import unittest

import numpy as np
import yaml

from benchmark_factory import ids
from benchmark_factory.surrogate import f2 as F
from benchmark_factory.surrogate.features import featurize
from benchmarks import native_surrogate as N
from benchmarks.nss import NSSSpace
from benchmarks.nss_run import run_nss, validate_protocol

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(ROOT, "benchmark_configs")


def stored_model(directory):
    """A tiny predictor stored like the real one, fitted on invented accuracies (more FLOPs, higher accuracy)."""
    space = NSSSpace()
    rng = np.random.default_rng(0)
    genos = [tuple(rng.integers(0, 13, 12)) for _ in range(60)]
    X = np.stack([featurize(space.spec(g), space.static_metrics(g)["flops"], space.static_metrics(g)["params"]) for g in genos])
    y = 80 + np.log([space.static_metrics(g)["flops"] for g in genos])
    f1 = F.Constant(F._ridge).fit(X, y)
    model = F.Constant(F._ridge).fit(np.column_stack([X, f1.predict(X)[0]]), y)
    path = os.path.join(directory, "m.pkl")
    pickle.dump({"model": model, "selected": {"name": "toy|v1+f1", "features": "v1+f1"}, "f1_model": f1}, open(path, "wb"))
    return path, space, X


class Adapter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path, self.space, self.X = stored_model(self.dir)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_error_as_a_fraction_and_the_hash_as_version(self):
        m = N.ProxyModel(self.path, ids.file_sha256(self.path))
        acc, spread = m.accuracy(self.X[:3])
        err, s = m.predict(self.X[0])
        self.assertAlmostEqual(err, 1 - acc[0] / 100)
        self.assertAlmostEqual(s, spread[0] / 100)
        self.assertIn(ids.file_sha256(self.path)[:16], m.version)

    def test_another_file_than_declared_stops(self):
        with self.assertRaises(ValueError):
            N.ProxyModel(self.path, "0" * 64)

    def test_a_short_search_is_flagged_predicted_and_repeats(self):
        p = yaml.safe_load(open(os.path.join(CFG, "protocols", "nss_v1a_proxy_flops__dist1000_cap3000.yaml")))
        validate_protocol(p)
        p.update(name="proxy_test", budget=200, distinct_budget=60)
        proto = os.path.join(self.dir, "p.yaml")
        yaml.safe_dump(p, open(proto, "w"))
        variant = os.path.join(CFG, "variants", "sb_reest10_u1nr.yaml")
        traces = []
        for out in ("a", "b"):
            meta = run_nss(proto, variant, 1, os.path.join(self.dir, out), backend=N.backend(self.path, self.space))
            self.assertEqual((meta["status"], meta["values_are"]), ("ok", "surrogate_prediction"))
            traces.append(np.load(os.path.join(self.dir, out, "proxy_test", "sb_reest10_u1nr", "seed_0001", "eval_trace.npz")))
        np.testing.assert_array_equal(traces[0]["objectives"], traces[1]["objectives"])


class Hypervolume(unittest.TestCase):
    REF = {"ideal": [0.0, 0.0], "nadir": [1.0, 1.0], "ref_point": 1.1}

    def test_two_points_and_one_outside(self):
        self.assertAlmostEqual(N.hv([0.1], [0.1], self.REF), 1.0)
        self.assertAlmostEqual(N.hv([0.1, 0.6, 2.0], [0.6, 0.1, 0.0], self.REF), 0.5 * 1.0 + 0.5 * 0.5)
        self.assertEqual(N.hv([2.0], [2.0], self.REF), 0.0)


class Finalists(unittest.TestCase):
    def points(self):
        front = {f"f{i:02d}": (0.30 - i * 0.01, 100.0 + i) for i in range(20)}
        near = {f"n{i:02d}": (0.30 - i * 0.01 + 0.005, 100.5 + i) for i in range(20)}
        far = {f"x{i:02d}": (0.30 - i * 0.01 + 0.05, 100.5 + i) for i in range(20)}
        return {**front, **near, **far}

    def test_front_groups_pick_the_lowest_error(self):
        got = N.finalists(self.points(), 4)
        self.assertEqual(got, [("f04", 0), ("f09", 1), ("f14", 2), ("f19", 3)])
        self.assertEqual([a for a, _ in N.finalists({"a": (0.2, 1.0), "b": (0.1, 2.0), "c": (0.3, 3.0)}, 8)], ["a", "b"])

    def test_discarded_come_from_near_the_front_and_not_from_the_finalists(self):
        pts = self.points()
        chosen = [a for a, _ in N.finalists(pts, 4)]
        got = N.discarded(pts, chosen, n=8, bins=4, epsilon=0.01, seed=1)
        names = [a for a, _, _ in got]
        self.assertEqual(len(set(names)), 8)
        self.assertFalse(set(names) & set(chosen))
        self.assertFalse([a for a in names if a.startswith("x")])
        self.assertEqual(sorted((b, i) for _, b, i in got), [(b, i) for b in range(4) for i in range(2)])
        self.assertEqual(got, N.discarded(pts, chosen, n=8, bins=4, epsilon=0.01, seed=1))

    def test_noise_subset_is_stable(self):
        names = [f"a{i}" for i in range(20)]
        self.assertEqual(N.noise_subset(names, 5, 2), N.noise_subset(list(reversed(names)), 5, 2))


class Matrix(unittest.TestCase):
    def test_arms_exist_and_the_control_only_freezes_the_pmf(self):
        m = yaml.safe_load(open(os.path.join(CFG, "matrices", "nss_proxy_pilot.yaml")))
        v = {k: yaml.safe_load(open(os.path.join(CFG, "variants", s["variant"] + ".yaml"))) for k, s in m["arms"].items()}
        diff = {k for k in set(v["C5"]) | set(v["C5_frozen"]) if v["C5"].get(k) != v["C5_frozen"].get(k)}
        self.assertEqual(diff - {"description"}, {"name", "freeze_pmf"})


if __name__ == "__main__":
    unittest.main()
