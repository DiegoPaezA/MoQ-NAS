"""(1) Native mode is unchanged under the default options.

The fixture was produced by ``native_harness.py`` on the original code
(commit 2f265be, before the benchmark integration) with the same seed and
configuration. The current code must reproduce it exactly: archive per
generation, PMF and continuous intervals per generation, registry of unique
networks, evaluation count and the IDs kept in ``archive/``.

Run from the repository root:  python -m unittest discover -s tests/benchmarks -t . -v
"""
import json
import os
import unittest

from tests.benchmarks import native_harness

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "native_regression_2f265be.json")


class NativeRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE) as f:
            cls.expected = json.load(f)

    def _check(self, name):
        got = native_harness.run_case(name)
        self.assertEqual(got, self.expected[name])

    def test_moqnas_global_k(self):
        self._check("moqnas_globalk_native")

    def test_moqnas_moead_topk_with_crossover(self):
        self._check("moqnas_topk_xover_native")

    def test_nsga2(self):
        self._check("nsga2_native")

    def test_default_archive_options_are_the_original(self):
        from algorithms.ga.nsga2 import NSGA2
        from algorithms.ga.nsga3 import NSGA3
        from algorithms.qnas.moqnas import MOQNAS
        for cls in (MOQNAS, NSGA2, NSGA3):
            self.assertEqual((cls.archive_source, cls.archive_identity), ("survivors", "id"))


if __name__ == "__main__":
    unittest.main()
