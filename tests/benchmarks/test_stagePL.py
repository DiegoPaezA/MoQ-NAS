"""Stage PL (docs/stages/stagePL_design.md): observation channel of the independent PMFs.

Pure pieces with arbitrary L and F (normalisation, positivity, support, recovery of known marginals, duplicates,
neutral stability, small samples) and the engine invariants (C5 untouched; data: elites, M = K is bit-identical to
C5; PL-1 variants differ from C5 in one field; the frozen arm never moves its PMFs).
"""
import json
import os
import tempfile
import unittest

import numpy as np

from benchmarks import stagePL as PL
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO = os.path.join(ROOT, "benchmark_configs", "protocols", "tss_c10_err_flops__dist1000_cap2000.yaml")


def _sample(p, n, rng):
    """n draws from independent marginals p (list of 1-d arrays, heterogeneous cardinalities)."""
    return np.stack([rng.choice(len(q), n, p=q) for q in p], 1)


class Pure(unittest.TestCase):
    def test_normalised_positive_full_support(self):
        rng = np.random.RandomState(0)
        for L, F in ((6, 5), (20, 7), (3, 2), (60, 9)):
            X = rng.randint(0, F, (rng.randint(1, 40), L))
            for lam in (0.1, 1.0, 10.0):
                P = PL.estimate(X, PL.weights(X, {}), F, lam, 0.01 / F)
                self.assertEqual(P.shape, (L, F))
                np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-12)
                self.assertTrue(np.all(P >= 0.01 / F - 1e-15))

    def test_recovers_known_marginals(self):
        rng = np.random.RandomState(1)
        L, F = 12, 6
        truth = rng.dirichlet(np.ones(F) * 0.5, L)
        X = rng.choice(F, (4000, L))
        for l in range(L):
            X[:, l] = rng.choice(F, 4000, p=truth[l])
        P = PL.estimate(X, PL.weights(X, {}), F, 1.0, 1e-6)
        self.assertLess(np.abs(P - truth).max(), 0.04)

    def test_heterogeneous_cardinalities_by_padding(self):
        """Genes with fewer operations are handled by the caller's mask; estimate never invents mass beyond F."""
        rng = np.random.RandomState(2)
        p = [np.array([0.7, 0.3]), np.array([0.1, 0.1, 0.8]), np.array([0.25] * 4)]
        X = _sample(p, 3000, rng)
        P = PL.estimate(X, PL.weights(X, {}), 4, 0.01, 1e-9)
        np.testing.assert_allclose(P[0, :2], p[0], atol=0.03)
        np.testing.assert_allclose(P[1, :3], p[1], atol=0.03)
        self.assertLess(P[0, 2:].sum(), 0.01)

    def test_genotype_dedup_is_not_dominated_by_duplicates(self):
        X = np.array([[0, 0, 0]] * 30 + [[1, 1, 1], [2, 2, 2]])
        sel = PL.select(X, {"M": 50, "dedup": "genotype"})
        self.assertEqual(len(sel), 3)
        P = PL.estimate(sel, PL.weights(sel, {}), 3, 1e-9, 1e-12)
        np.testing.assert_allclose(P, 1.0 / 3, atol=1e-6)

    def test_min_hamming_selection_keeps_ranking_and_spacing(self):
        X = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1], [1, 1, 1, 0], [2, 2, 2, 2]])
        sel = PL.select(X, {"M": 3, "min_hamming": 2})
        np.testing.assert_array_equal(sel, X[[0, 2, 4]])
        D = (sel[:, None] != sel[None]).sum(-1)
        self.assertTrue(np.all(D[np.triu_indices(3, 1)] >= 2))
        np.testing.assert_array_equal(PL.select(X, {"M": 2}), X[:2])          # no filter: plain top-M

    def test_neutral_stability_scales_with_sample_and_pseudocount(self):
        """Uniform observations: the expected excess concentration falls with M and with lambda (structural floor)."""
        rng = np.random.RandomState(3)
        L, F = 30, 5

        def conc(M, lam):
            v = []
            for _ in range(300):
                X = rng.randint(0, F, (M, L))
                v.append((PL.estimate(X, PL.weights(X, {}), F, lam, 0.01 / F).max(-1) - 1 / F).mean())
            return float(np.mean(v))
        c5, c50, c50l10 = conc(5, 1.0), conc(50, 1.0), conc(50, 10.0)
        self.assertGreater(c5, c50)
        self.assertGreater(c50, c50l10)
        # lambda = 10 at M = 50 restores the E5 prior/data ratio of the signal, but NOT the noise concentration,
        # which falls with M: a pseudo-count cannot serve as the concentration control (design §5.3)
        self.assertLess(c50l10, 0.5 * c5)

    def test_entropy_matching(self):
        rng = np.random.RandomState(4)
        for L, F in ((6, 5), (15, 8)):
            P = rng.dirichlet(np.ones(F), L)
            for target in (0.3, 0.6, 0.9):
                Q, tau = PL.match_entropy(P, target, 1e-6)
                self.assertAlmostEqual(PL.mean_entropy(Q), target, delta=1e-4)
                np.testing.assert_allclose(Q.sum(-1), 1.0, atol=1e-12)
                # tempering keeps the order of the operations within every gene
                for l in range(L):
                    gt = P[l][:, None] > P[l][None, :]
                    self.assertTrue(np.all(Q[l][:, None][gt.any(1)] >= 0) and
                                    np.all((Q[l][:, None] >= Q[l][None, :] - 1e-15)[gt]))

    def test_rank_weights(self):
        """PL-3 weights: mean 1 (prior/data ratio of the uniform arm), decreasing with the rank, permuted control
        with the same multiset; the weighted estimator stays normalised and recovers weighted marginals."""
        rng = np.random.RandomState(5)
        for n in (1, 5, 50, 137):
            X = rng.randint(0, 4, (n, 7))
            w = PL.weights(X, {"weights": "rank"})
            self.assertAlmostEqual(w.mean(), 1.0, places=12)
            self.assertTrue(np.all(np.diff(w) <= 0))
            wp = PL.weights(X, {"weights": "rank_permuted"}, key=[3, 1, n])
            np.testing.assert_allclose(np.sort(wp), np.sort(w))
            np.testing.assert_array_equal(wp, PL.weights(X, {"weights": "rank_permuted"}, key=[3, 1, n]))
            P = PL.estimate(X, w, 4, 1.0, 0.0025)
            np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-12)
        # all mass on the top-ranked half recovers its marginals better than uniform weighting
        top = np.zeros((200, 3), int)
        bot = np.ones((200, 3), int)
        X = np.vstack([top, bot])
        Pr = PL.estimate(X, PL.weights(X, {"weights": "rank"}), 2, 1.0, 1e-6)
        Pu = PL.estimate(X, PL.weights(X, {}), 2, 1.0, 1e-6)
        self.assertGreater(Pr[0, 0], 0.8)
        self.assertAlmostEqual(Pu[0, 0], 0.5, places=6)
        # neutral: random ranking -> rank weights concentrate only through the smaller effective sample size
        ess = lambda w: w.sum() ** 2 / (w ** 2).sum()  # noqa: E731
        self.assertLess(ess(PL.weights(np.zeros((50, 1)), {"weights": "rank"})), 50 / 3)

    def test_small_samples(self):
        X = np.array([[1, 2]])
        P = PL.estimate(X, PL.weights(X, {}), 3, 1.0, 0.001)
        np.testing.assert_allclose(P[0], [0.25, 0.5, 0.25])
        empty = PL.estimate(np.zeros((0, 2), int), np.zeros(0), 3, 1.0, 0.001)
        np.testing.assert_allclose(empty, 1 / 3)

    def test_set_diagnostics(self):
        X = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [2, 2, 2]])
        d = PL.set_diagnostics(X)
        self.assertEqual((d["n"], d["n_geno"], d["n_clusters"]), (4, 4, 2))

    def test_validate(self):
        sb = {"variation": {"operator": "uniform1_nr", "fraction": 0.5}, "update": {"rule": "reest", "alpha": 1.0, "laplace": 1.0}}
        PL.validate({"data": "evaluated", "M": 50, "dedup": "functional", "min_hamming": 2}, sb)
        for bad in ({"data": "x", "M": 5}, {"data": "elites", "M": 0}, {"data": "elites", "M": 5, "dedup": "exact"},
                    {"data": "elites", "M": 5, "foo": 1}, {"data": "elites", "M": 5, "weights": "zipf"}):
            with self.assertRaises(ValueError):
                PL.validate(bad, sb)
        with self.assertRaises(ValueError):
            PL.validate({"data": "elites", "M": 5}, {"variation": sb["variation"]})


class Variants(unittest.TestCase):
    def test_pl_variants_change_one_field_of_C5(self):
        base = V.load_yaml(os.path.join(VARIANTS_DIR, "sb_reest10_u1nr.yaml"))
        strip = lambda d: {k: v for k, v in d.items() if k != "name"}  # noqa: E731
        frozen = V.load_yaml(os.path.join(VARIANTS_DIR, "pl1_frozen_u1nr.yaml"))
        self.assertEqual({k: v for k, v in strip(frozen).items() if k != "freeze_pmf"},
                         {k: v for k, v in strip(base).items() if k != "freeze_pmf"})
        self.assertTrue(frozen["freeze_pmf"])
        e3 = V.load_yaml(os.path.join(VARIANTS_DIR, "pl1_e3_u1nr.yaml"))
        self.assertEqual(e3["stageB"], {"variation": base["stageB"]["variation"]})
        self.assertEqual({k: v for k, v in strip(e3).items() if k != "stageB"},
                         {k: v for k, v in strip(base).items() if k != "stageB"})
        names = [f[:-5] for f in os.listdir(VARIANTS_DIR) if f.startswith("pl") and f.endswith(".yaml")]
        for name in names:
            doc = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(doc)
            if "stagePL" in doc:
                self.assertEqual({k: v for k, v in strip(doc).items() if k != "stagePL"}, strip(base), name)


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=300)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def test_elites_M5_is_bit_identical_to_C5(self):
        """data: elites, M = K, uniform weights reproduces the C5 run exactly (full budget, both instances)."""
        from run_benchmark_search import run_one
        with tempfile.TemporaryDirectory() as tmp:
            for proto in ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err12_flops__dist1000_cap2000"):
                pp = os.path.join(ROOT, "benchmark_configs", "protocols", proto + ".yaml")
                for seed in (11, 12):
                    run_one(pp, os.path.join(VARIANTS_DIR, "sb_reest10_u1nr.yaml"), seed, tmp)
                    m = run_one(pp, os.path.join(VARIANTS_DIR, "pl2_e5.yaml"), seed, tmp)
                    self.assertEqual(m["effective_parameters"]["stagePL"], {"data": "elites", "M": 5})
                    a = np.load(os.path.join(tmp, proto, "sb_reest10_u1nr", f"seed_{seed:03d}", "eval_trace.npz"))
                    b = np.load(os.path.join(tmp, proto, "pl2_e5", f"seed_{seed:03d}", "eval_trace.npz"))
                    for k in a.files:
                        np.testing.assert_array_equal(a[k], b[k], err_msg=f"{proto} {seed} {k}")

    def test_evaluated_sets_run_and_log(self):
        for name, M in (("pl2_h50", 50), ("pl2_h20", 20)):
            out = os.path.join(self.ws.dir, name)
            m = self.ws.run(name, seed=5, out=out)
            self.assertEqual(m["status"], "ok")
            with open(os.path.join(self.ws.run_dir(m, out), "stagePL_log.jsonl")) as f:
                recs = [json.loads(line) for line in f]
            self.assertTrue(recs and max(r["n"] for r in recs) == M)
            self.assertTrue(all(0 < r["entropy"] <= 1 for r in recs))

    def test_frozen_arm_never_moves_pmfs(self):
        import pickle
        out = os.path.join(self.ws.dir, "frozen")
        m = self.ws.run("pl1_frozen_u1nr", seed=3, out=out)
        self.assertEqual(m["status"], "ok")
        d = self.ws.run_dir(m, out)
        qp = os.path.join(d, "qpop_update")
        files = sorted(os.listdir(qp)) if os.path.isdir(qp) else []
        for fn in files:
            with open(os.path.join(qp, fn), "rb") as f:
                obj = pickle.load(f)
            P = np.asarray(obj.get("probabilities") if isinstance(obj, dict) else obj)
            if P.dtype != object and P.size:
                np.testing.assert_allclose(P, 1.0 / P.shape[-1])

    def test_e3_u1nr_runs(self):
        out = os.path.join(self.ws.dir, "e3")
        m = self.ws.run("pl1_e3_u1nr", seed=3, out=out)
        self.assertEqual(m["status"], "ok")
        self.assertNotIn("update", m["effective_parameters"]["stageB"]["config"] if "config" in m["effective_parameters"]["stageB"] else m["effective_parameters"]["stageB"])


if __name__ == "__main__":
    unittest.main()
