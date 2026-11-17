"""Stage X2: configuration-only step/frequency variants of E3 and numerical stability of the update."""
import os
import unittest

import numpy as np

from benchmarks import pmf_audit as A
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_qnas_data

X2 = {"moqnas_topk_directed_noxover_c4": (4.0, 0.25), "moqnas_topk_directed_noxover_c8": (8.0, 0.25),
      "moqnas_topk_directed_noxover_c16": (16.0, 0.25), "moqnas_topk_directed_noxover_eta1": (1.0, 1.0)}
MIN_PROB = 0.01 / 5


class StepVariantsAreConfigurationOnly(unittest.TestCase):
    def test_only_the_declared_keys_differ_from_e3(self):
        base = V.load_yaml(os.path.join(VARIANTS_DIR, "moqnas_topk_directed_noxover.yaml"))
        for name in X2:
            v = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(v)
            diff = {k for k in base if k != "name" and base[k] != v[k]}
            self.assertEqual(diff, {"quantum_update"}, name)
            qd = {k for k in base["quantum_update"] if base["quantum_update"][k] != v["quantum_update"][k]}
            self.assertTrue(qd <= {"max_update_schedule_params", "quantum_rate_schedule_params"}, name)
            self.assertEqual(len(qd), 1, name)


class UpdateIsNumericallyStable(unittest.TestCase):
    def test_huge_bumps_keep_rows_on_the_simplex(self):
        rng = np.random.default_rng(0)
        for bump in (0.0, 0.02, 0.3, 1.12, 5.0):
            P = rng.dirichlet(np.ones(5), size=4000)
            P = P[P.max(1) <= 0.85]                  # valid start: inside [min_prob, max_prob]
            P = np.clip(P, MIN_PROB, None)
            P /= P.sum(1, keepdims=True)
            for _ in range(50):                      # repeated saturation of the same winners
                w = rng.integers(0, 5, size=len(P))
                P = A.engine_update(P, w, np.full(len(P), bump), 0.9, MIN_PROB)
                self.assertTrue(np.all(np.isfinite(P)))
                np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-12)
                self.assertGreaterEqual(P.min(), MIN_PROB / 1.01)
                self.assertLessEqual(P.max(), 0.9 + 1e-12)

    def test_step_saturates_at_the_cap(self):
        P = np.full((1, 5), 0.2)
        out = A.engine_update(P, np.array([0]), np.array([1.12]), 0.9, MIN_PROB)
        self.assertAlmostEqual(out[0, 0], 0.9, places=12)   # one update reaches the cap


class RunsWithTheVariants(unittest.TestCase):
    def test_effective_values_and_pmf_invariants(self):
        ws = Workspace(budget=400)
        try:
            for name, (c, eta) in X2.items():
                m = ws.run(name)
                eq = m["effective_parameters"]["quantum_update"]
                self.assertEqual(eq["max_update_schedule_params"], {"start": c, "end": 0.8 * c})
                self.assertAlmostEqual(eq["max_update_base"] * eq["max_update_schedule_params"]["start"], 0.07 * c)
                data = load_qnas_data(ws.run_dir(m))
                for g, rec in data.items():
                    P = np.asarray(rec["net_probs"], float)
                    self.assertTrue(np.all(np.isfinite(P)), (name, g))
                    np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-9)
                    self.assertGreaterEqual(P.min(), MIN_PROB / 1.01)
                    self.assertLessEqual(P.max(), 0.9 + 1e-9)
                if eta == 1.0:                       # every gene of every individual changes each update
                    gens = sorted(data)
                    for a, b in zip(gens[1:], gens[2:]):
                        Pa = np.asarray(data[a]["net_probs"]); Pb = np.asarray(data[b]["net_probs"])
                        changed = np.abs(Pa - Pb).max(-1) > 0
                        self.assertGreater(changed.mean(), 0.9)
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
