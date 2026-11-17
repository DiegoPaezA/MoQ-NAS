"""Stage 4D.1: offline dependence models and landscape diagnostics recover known truth on synthetic problems."""
import unittest

import numpy as np

from benchmarks import dependency_models as D

L, F = 4, 3


def additive(G, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(G.shape[1], F))
    return W[np.arange(G.shape[1])[None, :], G].sum(1)


class Anova(unittest.TestCase):
    def setUp(self):
        self.G = D.full_factorial(L, F)
        self.G = self.G[np.random.default_rng(1).permutation(len(self.G))]      # any row order

    def test_additive_function_has_only_main_effects(self):
        y = additive(self.G)
        s = D.anova_shares(D.to_cube(y, self.G, F))
        self.assertAlmostEqual(s["order"][1], 1.0, places=10)
        np.testing.assert_allclose(D.additive_values(y, self.G, F), y, atol=1e-10)

    def test_planted_pair_shows_in_that_pair_only(self):
        y = additive(self.G) + 3.0 * ((self.G[:, 0] == self.G[:, 2]) & (self.G[:, 0] > 0))
        s = D.anova_shares(D.to_cube(y, self.G, F))
        P = s["pair"]
        self.assertGreater(P[0, 2], 0.05)
        others = [P[a, b] for a in range(L) for b in range(a + 1, L) if (a, b) != (0, 2)]
        self.assertLess(max(others), 1e-10)
        self.assertLess(s["order"][3] + s["order"][4], 1e-10)

    def test_sign_epistasis_zero_for_additive_positive_for_planted(self):
        bases = self.G[:10]
        cube = D.to_cube(additive(self.G), self.G, F)
        self.assertEqual(D.sign_epistasis(cube, bases, tau=0.0)["sign"], 0)
        y = additive(self.G, 2) * 0.01 + 1.0 * ((self.G[:, 0] == self.G[:, 1]) & (self.G[:, 0] > 0))
        out = D.sign_epistasis(D.to_cube(y, self.G, F), self.G, tau=0.1)
        self.assertGreater(out["sign"], 0)


class Models(unittest.TestCase):
    def test_models_are_normalised_over_the_factorial(self):
        G = D.full_factorial(L, F)
        X = np.random.default_rng(0).integers(0, F, size=(40, L))
        for m in (D.fit_product(X, F), D.capped_mode(X, F), D.fit_chow_liu(X, F), D.fit_mixture(X, F, 3, n_init=2)):
            self.assertAlmostEqual(float(np.exp(D.logp(m, G)).sum()), 1.0, places=9)

    def test_chow_liu_recovers_a_planted_chain_and_beats_the_product_held_out(self):
        rng = np.random.default_rng(3)
        n = 600
        x0 = rng.integers(0, F, n)
        x1 = np.where(rng.random(n) < 0.9, x0, rng.integers(0, F, n))
        x2 = np.where(rng.random(n) < 0.9, x1, rng.integers(0, F, n))
        x3 = rng.integers(0, F, n)
        X = np.column_stack([x0, x1, x2, x3])
        par = D.fit_chow_liu(X, F)["parent"]
        edges = {frozenset((c, p)) for c, p in enumerate(par) if p >= 0}
        self.assertIn(frozenset((0, 1)), edges)
        self.assertIn(frozenset((1, 2)), edges)
        ho = D.cv_heldout(X, F, {"P": lambda T: D.fit_product(T, F), "CL": lambda T: D.fit_chow_liu(T, F)}, reps=1)
        self.assertGreater(D.boot_ci_mean(ho["CL"] - ho["P"])[0], 0.0)

    def test_independent_data_gives_no_held_out_gain_and_no_significant_mi(self):
        rng = np.random.default_rng(4)
        P = rng.dirichlet(np.ones(F), size=L)
        X = np.column_stack([rng.choice(F, 200, p=P[l]) for l in range(L)])
        ho = D.cv_heldout(X, F, {"P": lambda T: D.fit_product(T, F), "CL": lambda T: D.fit_chow_liu(T, F)}, reps=1)
        self.assertLessEqual(D.boot_ci_mean(ho["CL"] - ho["P"])[0], 0.0)
        _, _, p = D.mi_permutation(X, F, n_perm=200)
        iu = np.triu_indices(L, 1)
        self.assertGreater(D.holm(p[iu]).min(), 0.05)

    def test_mixture_beats_product_on_two_separated_modes(self):
        rng = np.random.default_rng(5)
        a = np.zeros((100, L), int)
        b = np.full((100, L), 2)
        X = np.vstack([a, b])
        flip = rng.random(X.shape) < 0.1
        X = np.where(flip, rng.integers(0, F, X.shape), X)
        ho = D.cv_heldout(X, F, {"P": lambda T: D.fit_product(T, F),
                                 "MIX2": lambda T: D.fit_mixture(T, F, 2, n_init=3)}, reps=1)
        self.assertGreater(D.boot_ci_mean(ho["MIX2"] - ho["P"])[0], 0.0)

    def test_pointwise_share_and_holm(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1], [2, 2], [2, 2]])
        self.assertAlmostEqual(D.pointwise_share(X, 0, 1, F, lambda i, j: True), 1.0)
        s = D.pointwise_share(X, 0, 1, F, lambda i, j: i == 0 or j == 0)
        self.assertAlmostEqual(s, 1 / 3, places=6)
        np.testing.assert_allclose(D.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
