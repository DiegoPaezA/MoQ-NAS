import unittest

from benchmark_factory.catalog.calibration import select_by_role_quantiles


class TestCalibrationSelection(unittest.TestCase):
    def rows(self):
        return [{"arch_id": f"a{i:03d}", "role": ("train" if i < 80 else "val" if i < 90 else "test"), "acc": 60 + 0.25 * i} for i in range(100)]

    def test_counts_roles_and_determinism(self):
        c = select_by_role_quantiles(self.rows(), {"train": 8, "val": 4, "test": 4})
        self.assertEqual([sum(r["role"] == k for r in c) for k in ("train", "val", "test")], [8, 4, 4])
        self.assertEqual(len({r["arch_id"] for r in c}), 16)
        self.assertEqual(c, select_by_role_quantiles(list(reversed(self.rows())), {"train": 8, "val": 4, "test": 4}))   # input order is irrelevant

    def test_covers_the_range_of_each_role(self):
        c = [r for r in select_by_role_quantiles(self.rows(), {"train": 8, "val": 4, "test": 4}) if r["role"] == "train"]
        accs = [r["acc"] for r in c]
        self.assertLess(min(accs), 60 + 0.25 * 80 * 0.15)           # reaches the lowest decile
        self.assertGreater(max(accs), 60 + 0.25 * 80 * 0.85)        # and the highest

    def test_too_many_requested_is_an_error(self):
        with self.assertRaises(ValueError):
            select_by_role_quantiles(self.rows(), {"val": 11})


if __name__ == "__main__":
    unittest.main()
