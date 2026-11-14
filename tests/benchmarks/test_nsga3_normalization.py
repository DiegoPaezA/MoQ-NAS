"""NSGA-III normalization policy (``intercept_fallback``).

If the extreme-point system gives a_j == 0, the intercept 1/a_j is infinite.
"legacy" (default, the original code) lets it through and objective j is
normalized to 0 for every point; "finite" falls back to the population nadir.
Run from the repository root:
    python -m unittest discover -s tests/benchmarks -t .
"""
import os
import unittest
import warnings

import numpy as np

from algorithms.ga.nsga3 import NSGA3
from benchmarks.variants import effective_parameters, load_yaml, validate_variant, verify_effective
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Population (minimization, M = 3) whose extreme points give a_3 == 0.
DEGENERATE = np.array([[1, 3, 1], [2, 1, 3], [2, 3, 2], [2, 1, 0], [0, 2, 2], [2, 0, 3]], dtype=float)
VARIANTS = os.path.join(PROJECT_ROOT, "benchmark_configs", "variants")


def engine(policy=None):
    e = NSGA3.__new__(NSGA3)                 # _normalize uses no other instance state
    if policy is not None:
        e.intercept_fallback = policy
    return e


class NSGA3Normalization(unittest.TestCase):
    def test_default_is_the_original_policy(self):
        self.assertEqual(NSGA3.intercept_fallback, "legacy")

    def test_legacy_reproduces_the_original_zeroed_objective(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Fn = engine()._normalize(DEGENERATE)
        np.testing.assert_array_equal(Fn[:, 2], 0.0)
        np.testing.assert_allclose(Fn[:, :2], [[.4, .6], [.8, .2], [.8, .6], [.8, .2], [0, .4], [.8, 0]])

    def test_finite_falls_back_to_nadir(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")    # no division-by-zero warnings either
            Fn = engine("finite")._normalize(DEGENERATE)
        Ft = DEGENERATE - DEGENERATE.min(axis=0)
        np.testing.assert_allclose(Fn, Ft / Ft.max(axis=0))

    def test_regular_case_is_the_same_under_both_policies(self):
        # Points on the plane x + y + z = 1: intercepts are 1, normalization is the identity.
        F = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.3, 0.5]], dtype=float)
        for policy in ("legacy", "finite"):
            np.testing.assert_allclose(engine(policy)._normalize(F), F)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            engine("other")._normalize(DEGENERATE)


class NSGA3VariantWiring(unittest.TestCase):
    def test_variants_record_their_policy(self):
        from benchmarks.spaces import NATS_TSS
        from benchmarks.variants import build_engine
        import tempfile
        expected = {"nsga3": "legacy", "nsga3_finite": "finite"}
        for name, policy in expected.items():
            v = load_yaml(os.path.join(VARIANTS, name + ".yaml"))
            with tempfile.TemporaryDirectory() as d:
                e = build_engine(v, NATS_TSS, _Eval(), d, budget=200)
                eff = effective_parameters(e)
                self.assertEqual(eff["intercept_fallback"], policy)
                self.assertEqual(verify_effective(v, eff, 200), [])
                block = e._checkpoint_config_block()
                self.assertEqual(block.get("intercept_fallback", "legacy"), policy)
                self.assertEqual("intercept_fallback" in block, policy != "legacy")

    def test_invalid_policy_in_a_variant_is_rejected(self):
        v = load_yaml(os.path.join(VARIANTS, "nsga3_finite.yaml"))
        v["intercept_fallback"] = "other"
        with self.assertRaises(ValueError):
            validate_variant(v)


class _Eval:
    objective_names = ["val_accuracy", "params_m"]

    def __call__(self, params, nets, generation=None):
        raise AssertionError("not evaluated in this test")


if __name__ == "__main__":
    unittest.main()
