"""Tests of the read-only PMF audit utilities (benchmarks/pmf_audit.py)."""
import os
import unittest
from itertools import product

import numpy as np

from benchmarks import pmf_audit as A
from algorithms.qnas.population import QPopulationNetwork

QU = {"quantum_rate_schedule": "cosine", "max_update_schedule": "cosine",
      "quantum_rate_schedule_params": {"start": 0.25, "end": 0.1},
      "max_update_schedule_params": {"start": 1.0, "end": 0.8}}
RUN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                   "data", "benchmarks", "runs", "stage2", "tss_c10_acc_flops_edgegpu",
                   "moqnas_topk_directed_xover", "seed_001")


class UpdateRules(unittest.TestCase):
    def test_engine_update_is_convex_step_towards_one_hot(self):
        p = np.array([[0.3, 0.25, 0.2, 0.15, 0.1]])
        d = 0.04
        out = A.engine_update(p, [2], [d])
        expect = p + d / (1 - p[0, 2]) * (np.eye(5)[[2]] - p)
        np.testing.assert_allclose(out, expect, atol=1e-12)

    def test_engine_update_does_not_modify_input(self):
        p = np.full((1, 5), 0.2)
        A.engine_update(p, [0], [0.05])
        np.testing.assert_array_equal(p, np.full((1, 5), 0.2))

    def test_engine_step_winner_and_consensus(self):
        rng = np.random.default_rng(0)
        P = np.full((2, 5), 0.2)
        Q = np.array([[0.6, 0.4, 0, 0, 0], [0.2, 0.2, 0.2, 0.2, 0.2]])
        out, w = A.engine_step(P, Q, 0.1, rng)
        self.assertEqual(w[0], 0)
        self.assertAlmostEqual(out[0, 0], 0.2 + 0.1 * 0.6)
        self.assertAlmostEqual(out[1, w[1]], 0.2 + 0.1 * 0.2)

    def test_winner_takes_all_discards_minority_convex_keeps_it(self):
        rng = np.random.default_rng(1)
        Q = np.array([[0.6, 0.4, 0.0, 0.0, 0.0]])
        Pw, Pc = np.full((1, 5), 0.2), np.full((1, 5), 0.2)
        for _ in range(400):
            Pw, _ = A.engine_step(Pw, Q, 0.05, rng)
            Pc = A.convex_step(Pc, Q, 0.05 * 0.6)
        self.assertLess(Pw[0, 1], 0.05)            # minority operation erased
        self.assertGreater(Pw[0, 0], 0.85)
        self.assertAlmostEqual(Pc[0, 1], 0.4, delta=0.02)   # convex rule converges to q (within bounds)
        self.assertAlmostEqual(Pc[0, 0], 0.6, delta=0.02)

    def test_convex_step_on_simplex_and_bounds(self):
        P = A.convex_step(np.full((3, 5), 0.2), np.eye(5)[:3], 1.0, max_prob=0.9, min_prob=0.002)
        np.testing.assert_allclose(P.sum(1), 1.0)
        self.assertTrue(np.all(P >= 0.002 - 1e-12))

    def test_schedule_uses_engine_functions(self):
        eta, mu = A.schedule(0, 99, 5, QU)
        self.assertAlmostEqual(eta, 0.25)
        self.assertAlmostEqual(mu, 0.07)
        eta, mu = A.schedule(49, 99, 5, QU)
        self.assertAlmostEqual(eta, QPopulationNetwork._cosine_schedule_cyclic(None, 49, 99, 0.25, 0.1))


class Probabilities(unittest.TestCase):
    def test_genotype_prob_sums_to_one(self):
        rng = np.random.default_rng(2)
        P = rng.dirichlet(np.ones(3), size=4)
        G = np.array(list(product(range(3), repeat=4)))
        self.assertAlmostEqual(A.genotype_prob(P, G).sum(), 1.0)
        self.assertAlmostEqual(A.set_mass(P, np.vstack([G, G])), 1.0)   # duplicates counted once

    def test_mutual_information(self):
        G = np.array(list(product(range(3), repeat=3)))
        self.assertTrue(np.allclose(A.mutual_information(G, 3), 0.0))
        D = np.column_stack([G[:, 0], G[:, 0], G[:, 1]])
        self.assertAlmostEqual(A.mutual_information(D, 3)[0, 1], np.log(3))
        obs, null, p = A.mi_null(D, 3, n_perm=200, seed=0)
        self.assertLess(p[0, 1], 0.01)

    def test_mode_pmf(self):
        P = A.mode_pmf(np.array([[1, 2], [1, 3], [0, 2]]), 5, max_prob=0.9)
        self.assertEqual(P[0].argmax(), 1)
        self.assertAlmostEqual(P[0, 1], 0.9)
        np.testing.assert_allclose(P.sum(1), 1.0)


class Representation(unittest.TestCase):
    def test_tss_live_edges(self):
        self.assertEqual(A.tss_live_edges((0, 0, 0, 3, 0, 0)), (0, 0, 0, 1, 0, 0))
        self.assertEqual(A.tss_live_edges((2, 0, 0, 0, 0, 3)), (0,) * 6)        # no input->output path
        self.assertEqual(A.tss_live_edges((2, 0, 3, 0, 0, 3)), (1, 0, 1, 0, 0, 1))
        self.assertEqual(A.tss_canonical((2, 0, 0, 3, 0, 0)), (0, 0, 0, 3, 0, 0))

    def test_strip_noop(self):
        self.assertEqual(A.strip_noop([3, 10, 4, 10, 10], 10), (3, 4))


class Synthetic(unittest.TestCase):
    def test_replay_reproducible_and_frozen(self):
        fn = A.elite_gen_modes([[1, 2, 3], [3, 1, 2]])
        a, _ = A.replay(fn, 3, 5, 20, "wta", np.random.default_rng(3), QU)
        b, _ = A.replay(fn, 3, 5, 20, "wta", np.random.default_rng(3), QU)
        np.testing.assert_array_equal(a, b)
        f, _ = A.replay(fn, 3, 5, 20, "frozen", np.random.default_rng(3), QU)
        np.testing.assert_array_equal(f, np.full((3, 5), 0.2))

    def test_toy_fitness_optima(self):
        f = A.toy_fitness([[1, 1, 3, 3, 3, 3], [2, 2, 3, 3, 3, 3], [1, 2, 3, 3, 3, 3], [0, 0, 3, 3, 3, 3]])
        np.testing.assert_array_equal(f, [14, 14, 6, 8])

    def test_toy_closed_loop_reproducible(self):
        a = A.toy_closed_loop("wta", 5, T=5)
        b = A.toy_closed_loop("wta", 5, T=5)
        self.assertEqual(a, b)


@unittest.skipUnless(os.path.exists(os.path.join(RUN, "data_QNAS.pkl")), "stage 2 runs not present")
class RealRunReplay(unittest.TestCase):
    def test_bumped_operator_is_argmax_of_recomputed_target(self):
        run = A.load_run(RUN)
        h = A.helper_for(run)
        checked = 0
        for g in run.gens[:20]:
            el = A.direction_elites(run, h, g)
            before, after = A.previous_pmf(run, g), run.P[g]
            for k in range(run.eff["num_quantum_ind"]):
                Q = A.histogram_rows(el[k], range(6), 5)
                for l in range(6):
                    d = after[k, l] - before[k, l]
                    top = np.flatnonzero(Q[l] == Q[l].max())
                    if np.abs(d).max() > 1e-12 and len(top) == 1:
                        self.assertEqual(int(np.argmax(d)), int(top[0]))
                        checked += 1
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
