"""Criteria of the surrogate plan version 2, and regression of dominance_error at its default."""
import json
import os
import tempfile
import unittest

import numpy as np

from benchmark_factory.surrogate import criteria as C

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "factory")


def reference_dominance_error(acc, pred, flops):
    """Frozen copy of dominance_error as it was before the min_gap option."""
    err, perr = 100.0 - np.asarray(acc), 100.0 - np.asarray(pred)
    f = np.asarray(flops, dtype=float)
    pairs = bad = 0
    for a in range(len(err)):
        for b in range(len(err)):
            if a != b and err[a] <= err[b] and f[a] <= f[b] and (err[a] < err[b] or f[a] < f[b]):
                pairs += 1
                bad += int(perr[a] > perr[b])
    return (bad / pairs) if pairs else 0.0, pairs


def noisy_rows(n=40, sigma=0.4, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(85, 94, n)
    flops = rng.uniform(1e7, 1e9, n)
    return [{"flops": float(flops[i]), "acc": [float(truth[i] + rng.normal(0, sigma)) for _ in range(3)]} for i in range(n)]


class TestDominanceGap(unittest.TestCase):
    def test_default_is_the_previous_behaviour_with_ties(self):
        rng = np.random.default_rng(1)
        for _ in range(5):
            y, p = rng.integers(80, 90, 60).astype(float), rng.integers(80, 90, 60).astype(float)   # many ties
            f = rng.integers(1, 12, 60)
            self.assertEqual(C.dominance_error(y, p, f), reference_dominance_error(y, p, f))
            self.assertEqual(C.dominance_error(y, p, f, min_gap=0.0), reference_dominance_error(y, p, f))

    def test_gap_keeps_only_clear_pairs(self):
        y, f = [90.0, 89.5, 87.0], [1, 2, 3]
        p = [89.0, 90.0, 88.0]                                       # inverts only the 0.5-point pair
        self.assertEqual(C.dominance_error(y, p, f), (1 / 3, 3))
        self.assertEqual(C.dominance_error(y, p, f, min_gap=1.0), (0.0, 2))
        self.assertEqual(C.dominance_error(y, p, f, min_gap=0.5), (1 / 3, 3))          # a gap equal to the minimum counts
        self.assertEqual(C.dominance_error(y, p, f, min_gap=10.0), (0.0, 0))

    @unittest.skipUnless(os.path.exists(os.path.join(DATA, "analysis", "n5_c003_f1_c10.json")), "labels are local data")
    def test_default_on_the_existing_train_and_validation_labels(self):
        rows = [r for f in ("n4_catalog_c10.json", "n5_c003_f1_c10.json")
                for r in json.load(open(os.path.join(DATA, "analysis", f)))["rows"] if r["role"] != "test"][::4]
        y = np.array([r["acc"] for r in rows])
        f = np.array([r["flops"] for r in rows])
        p = y + np.random.default_rng(0).normal(0, 0.6, len(y))
        self.assertEqual(C.dominance_error(y, p, f), reference_dominance_error(y, p, f))


class TestNoiseReference(unittest.TestCase):
    def test_sigma_and_references(self):
        rows = [{"flops": 1, "acc": [90.0, 92.0]}, {"flops": 2, "acc": [85.0, 85.0]}, {"flops": 3, "acc": [80.0, 80.0]}]
        r = C.noise_reference(rows)
        self.assertAlmostEqual(r["sigma"], (2.0 / 3) ** 0.5)          # variances 2, 0, 0
        self.assertAlmostEqual(r["rho"], 1.0)
        self.assertAlmostEqual(r["mae"], 2.0 / 3)
        self.assertEqual((r["n_arch"], r["n_seeds"], r["dominance_error"]), (3, 2, 0.0))
        self.assertAlmostEqual(r["min_gap"], 2 * r["sigma"])

    def test_read_from_file_not_from_code(self):
        with tempfile.TemporaryDirectory() as d:
            sig = []
            for s in (0.2, 0.8):
                path = os.path.join(d, f"{s}.json")
                json.dump({"rows": noisy_rows(sigma=s)}, open(path, "w"))
                sig.append(C.load_noise_reference(path)["sigma"])
        self.assertLess(sig[0], sig[1])
        self.assertAlmostEqual(sig[0], 0.2, delta=0.05)

    def test_undefined_reference_is_an_error(self):
        with self.assertRaises(ValueError):
            C.noise_reference([{"flops": i, "acc": [90.0 + 0.001 * i, 91.0]} for i in range(5)])
        with self.assertRaises(ValueError):
            C.noise_reference([{"flops": 1, "acc": [90.0]}] * 5)


REF = {"sigma": 0.5, "rho": 0.9, "min_gap": 1.0, "dominance_error": 0.02}


class TestCriteriaV2(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.y = rng.uniform(85, 94, 200)
        self.f = rng.uniform(1e7, 1e9, 200)

    def test_perfect_predictor_passes(self):
        r = C.evaluate_v2(self.y, self.y, self.y - 1, self.y + 1, self.f, REF)
        self.assertTrue(all(r[k]["pass"] for k in ("A1", "A2", "A3", "A4", "A6")))
        self.assertEqual(r["A5"]["coverage"], 1.0)
        self.assertFalse(r["A5"]["pass"])                               # intervals that always cover are too wide

    def test_limits_follow_the_noise_reference(self):
        self.assertAlmostEqual(C.a1_v2(self.y, self.y, REF)["limit"], 0.95 * 0.9)
        self.assertAlmostEqual(C.a1_v2(self.y, self.y, {**REF, "rho": 0.5})["limit"], 0.80)      # absolute floor
        self.assertAlmostEqual(C.a4_v2(self.y, self.y, self.f, REF)["limit"], 0.05)             # 1.5 x 0.02 is below 5 %
        self.assertAlmostEqual(C.a4_v2(self.y, self.y, self.f, {**REF, "dominance_error": 0.1})["limit"], 0.15)
        a6 = C.a6_v2(self.y, self.y + 0.7, REF)
        self.assertAlmostEqual(a6["limit"], 0.75)
        self.assertTrue(a6["pass"])
        self.assertFalse(C.a6_v2(self.y, self.y + 0.8, REF)["pass"])

    def test_bad_predictor_fails(self):
        r = C.evaluate_v2(self.y, -self.y, -self.y - 1, -self.y + 1, self.f, REF)
        self.assertFalse(any(r[k]["pass"] for k in r if k != "n"))

    def test_a8(self):
        f3 = self.y[:30]
        self.assertTrue(C.a8_validity(f3, f3, f3)["pass"])
        shuffled = np.random.default_rng(0).permutation(f3)
        self.assertFalse(C.a8_validity(shuffled, f3, f3)["pass"])
        r = C.a8_validity(f3, f3, f3)
        self.assertAlmostEqual(r["limit"], 0.9)                          # 0.9 x rho(F2, F3) = 0.9 > 0.70

    def test_a9_on_synthetic_rankings(self):
        a = {k: [v, v + 0.001] for k, v in zip("ABCDEF", (0.9, 0.8, 0.7, 0.6, 0.5, 0.4))}
        self.assertAlmostEqual(C.a9_ranking_robustness(a, a)["tau"], 1.0)
        one_swap = {**a, "A": a["B"], "B": a["A"]}
        self.assertTrue(C.a9_ranking_robustness(a, one_swap)["pass"])    # 1 of 15 pairs discordant: tau 0.867
        two = {**one_swap, "E": a["F"], "F": a["E"]}
        self.assertFalse(C.a9_ranking_robustness(a, two)["pass"])
        with self.assertRaises(ValueError):
            C.a9_ranking_robustness(a, {"A": [1.0]})

    def test_floors_grow_with_noise(self):
        low = C.perfect_predictor_floors(self.y, self.f, 0.2, 0.4, n_rep=20)
        high = C.perfect_predictor_floors(self.y, self.f, 1.0, 2.0, n_rep=20)
        self.assertLess(low["mae"], high["mae"])
        self.assertLess(low["dominance_error_all_pairs"], high["dominance_error_all_pairs"])
        self.assertLess(high["dominance_error"], high["dominance_error_all_pairs"])

    def test_version_1_thresholds_unchanged(self):
        self.assertEqual((C.THRESHOLDS["A4_dominance_error"], C.THRESHOLDS["A6_mae_over_seed_sd"], C.THRESHOLDS["A1_rho"]), (0.15, 1.5, 0.70))


if __name__ == "__main__":
    unittest.main()
