"""S3 selection rules (predicted front region and its draw; the pool of new architectures). Synthetic values; no labels."""
import unittest
from collections import Counter

import numpy as np

from benchmark_factory import ids
from benchmark_factory.catalog import s3_selection as S


class FrontRegion(unittest.TestCase):
    def test_within_epsilon_of_the_best_not_more_expensive(self):
        flops = [1, 2, 3, 4, 5]
        acc = [80.0, 85.0, 84.2, 83.0, 90.0]
        self.assertEqual(S.front_region(acc, flops, 1.0).tolist(), [True, True, True, False, True])

    def test_equal_flops_compete_with_each_other(self):
        self.assertEqual(S.front_region([80.0, 90.0], [1, 1], 1.0).tolist(), [False, True])

    def test_matches_the_direct_definition(self):
        rng = np.random.default_rng(0)
        acc, flops = rng.normal(90, 2, 300), rng.integers(0, 40, 300)
        want = [acc[i] >= acc[flops <= flops[i]].max() - 0.5 for i in range(300)]
        self.assertEqual(S.front_region(acc, flops, 0.5).tolist(), want)


class Draw(unittest.TestCase):
    def test_same_number_per_bin_with_the_test_share_and_only_from_the_region(self):
        flops = np.random.default_rng(1).permutation(1000)
        mask = flops % 2 == 0
        got = S.draw_active(flops, mask, n=40, bins=4, test_per_bin=3)
        self.assertEqual(len({i for i, _, _ in got}), 40)
        self.assertTrue(all(mask[i] for i, _, _ in got))
        self.assertEqual(Counter((b, r) for _, r, b in got), Counter({(b, r): n for b in range(4) for r, n in
                                                                      (("front_test", 3), ("train", 7))}))
        for b in range(4):                                  # bin b lies below bin b + 1 in FLOPs
            if b:
                self.assertGreater(min(flops[i] for i, _, c in got if c == b), max(flops[i] for i, _, c in got if c == b - 1))
        self.assertEqual(got, S.draw_active(flops, mask, n=40, bins=4, test_per_bin=3))

    def test_a_region_too_small_stops(self):
        with self.assertRaises(ValueError):
            S.draw_active(np.arange(100), np.arange(100) < 10, n=40, bins=4, test_per_bin=3)


class Pool(unittest.TestCase):
    def test_new_canonical_architectures_of_partition_s(self):
        first, _ = S.build_pool(set(), n=30)
        known = {r["arch_id"] for r in first[:10]}
        again, info = S.build_pool(known, n=30)
        got = [r["arch_id"] for r in again]
        self.assertEqual(len(set(got)), 30)
        self.assertFalse(set(got) & known)
        self.assertTrue(all(ids.partition_role(a) == "S" for a in got))
        self.assertEqual(info["pool"], 30)


if __name__ == "__main__":
    unittest.main()
