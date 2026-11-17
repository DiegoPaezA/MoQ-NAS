"""Stage 4A preliminary (offline): calibration of the full-histogram rule against the engine's mode rule."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stage4a_preliminary as S  # noqa: E402


class DistributionStepCalibration(unittest.TestCase):
    def test_moves_min_of_delta_and_tv_without_clamps(self):
        rng = np.random.default_rng(0)
        P = rng.dirichlet(np.full(5, 5.0), size=2000)
        Q = rng.dirichlet(np.full(5, 5.0), size=2000)
        keep = (P.min(1) > 0.05) & (Q.min(1) > 0.05) & (P.max(1) < 0.8) & (Q.max(1) < 0.8)
        P, Q = P[keep], Q[keep]
        delta = rng.uniform(0, 0.6, size=len(P))
        out = S.dist_step(P, Q, delta)
        np.testing.assert_allclose(S.tv(out, P), np.minimum(delta, S.tv(Q, P)), atol=1e-12)
        np.testing.assert_allclose(out.sum(1), 1.0, atol=1e-12)

    def test_same_nominal_displacement_as_the_mode_rule(self):
        P = np.full((1, 5), 0.2)
        Q = np.array([[0.6, 0.4, 0.0, 0.0, 0.0]])
        iota_mu = 0.05
        mode = S.apply_rule("mode", P.copy(), Q, iota_mu, np.random.default_rng(0))
        dist = S.apply_rule("dist", P.copy(), Q, iota_mu, np.random.default_rng(0))
        self.assertAlmostEqual(S.tv(mode, P)[0], iota_mu * 0.6, places=12)   # bump = iota mu q_max
        self.assertAlmostEqual(S.tv(dist, P)[0], iota_mu * 0.6, places=12)
        self.assertGreater(dist[0, 1], 0.2)                                    # mass also goes to q's 2nd op
        self.assertLess(mode[0, 1], 0.2)                                       # mode rule takes it away

    def test_neutral_target_is_unbiased_for_dist_and_sharpening_for_mode(self):
        m = S.part_math(np.random.default_rng(1), n=100_000)
        self.assertGreater(m["mode_gain_dpi_dp"], 1.3)
        self.assertAlmostEqual(m["hist_gain_dEq_dp"], 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
