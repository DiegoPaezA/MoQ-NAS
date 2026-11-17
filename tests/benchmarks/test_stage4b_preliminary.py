"""Stage 4B preliminary (offline): the extended simulator keeps the validated 4A path for the original target."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stage4a_preliminary as S4A  # noqa: E402
import stage4b_preliminary as S4B  # noqa: E402

PROTO = S4A.PROTOS["T-2b"]


@unittest.skipUnless(os.path.exists(os.path.join(ROOT, "data", "benchmarks", "references", f"{PROTO}.json")),
                     "benchmark table/reference not available")
class OriginalTargetPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = S4A.Simulator(PROTO, neutral=True)
        cls.b = S4B.Simulator4B(PROTO, neutral=True)

    def test_f0_reproduces_the_4a_simulator(self):
        for c in (1, 4):
            ra = self.a.run("mode", c, 7, T=20)
            rb = self.b.run("mode", c, 7, T=20)
            for k in ("entropy_last", "share_maxp_gt_0p8", "distinct_total", "duplicate_fraction"):
                self.assertEqual(ra[k], rb[k], (c, k))

    def test_options_change_the_trajectory_and_keep_the_simplex(self):
        base = self.b.run("mode", 4, 7, T=20)
        for kw in ({"source": "window", "W": 1}, {"K": 20}, {"beta": 0.8}):
            r = self.b.run("mode", 4, 7, T=20, **kw)
            self.assertNotEqual(r["entropy_last"], base["entropy_last"], kw)
            self.assertTrue(0.0 <= r["entropy_last"] <= 1.0)

    def test_window_pool_is_recent(self):
        r1 = self.b.run("mode", 1, 3, T=20, source="window", W=1)
        ra = self.b.run("mode", 1, 3, T=20)
        self.assertLess(r1["elite_jaccard_consecutive"], ra["elite_jaccard_consecutive"])


if __name__ == "__main__":
    unittest.main()
