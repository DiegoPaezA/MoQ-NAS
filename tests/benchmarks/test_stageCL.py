"""Stage CL (docs/stages/stageCL_design.md §5, §7): contextual models and their engine glue.

Mathematical properties (normalisation, exact sampling, back-off, constraints, recovery, scalability) and the
engine invariants (C5 untouched, M0 = the S5 product, reproducibility and resume).
"""
import itertools
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from benchmarks import contextual as CX
from benchmarks import stageCL as SCL
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace
from tests.benchmarks.test_stageB import same_run

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPECS = [{"model": "product"}, {"model": "bayesnet", "graph": "chain"},
         {"model": "bayesnet", "graph": "chain_random"}, {"model": "bayesnet", "graph": "series_forest"},
         {"model": "bayesnet", "graph": "chow_liu"}, {"model": "bayesnet", "graph": "chow_liu_struct"},
         {"model": "mixture", "K": 3}, {"model": "hmm", "chi": 3}]
STRUCT = {"edges": CX.TSS_EDGES}


def _data(n=40, seed=0, card=(5,) * 6):
    rng = np.random.RandomState(seed)
    X = np.stack([rng.randint(0, F, n) for F in card], 1)
    X[:, 4] = X[:, 0] % card[4]
    return X


class Models(unittest.TestCase):
    def test_normalised_and_exact_sampling(self):
        sp = CX.Space([5] * 6)
        X = _data()
        for spec in SPECS:
            m = CX.make_model(spec, sp, X, None, STRUCT, np.random.RandomState(0))
            G, p = CX.exact_distribution(m, sp)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9, msg=spec)
            s = m.sample(40000, np.random.RandomState(1))
            emp = np.bincount(np.ravel_multi_index(s.T, (5,) * 6),
                              minlength=5 ** 6) / len(s)
            top = np.argsort(-p)[:10]
            self.assertLess(np.abs(emp[top] - p[top]).max(), 0.01, spec)
            json.dumps(m.state())                                      # serialisable

    def test_mixed_cardinalities(self):
        card = (2, 3, 4, 5, 3, 2, 6)
        sp = CX.Space(card)
        X = _data(60, 3, card)
        edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4)]
        for spec in SPECS:
            m = CX.make_model(spec, sp, X, None, {"edges": edges}, np.random.RandomState(0))
            _, p = CX.exact_distribution(m, sp)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9, msg=spec)
            s = m.sample(500, np.random.RandomState(2))
            self.assertTrue(all((s[:, l] < F).all() and (s[:, l] >= 0).all() for l, F in enumerate(card)))

    def test_backoff(self):
        sp = CX.Space([5] * 6)
        X = _data(30)
        prod = CX.Product(sp).fit(X)
        g = CX.chain(6)
        far = CX.BayesNet(sp, g, beta=1e9).fit(X)
        np.testing.assert_allclose(far.logp(X), prod.logp(X), atol=1e-6)
        bn = CX.BayesNet(sp, g, beta=2.0).fit(X[X[:, 0] != 4])
        row = np.zeros(6, int)
        row[0] = 4                                                    # unobserved parent value of variable 1
        np.testing.assert_allclose(bn.cond(1, row), bn.marg[1])

    def test_constraint_mask_is_respected(self):
        L, card = 20, [4] * 20

        def mask(l, partial):                                         # no op 3 after op 3 (cf. native pool rule)
            m = np.ones(4, bool)
            if l > 0 and partial[l - 1] == 3:
                m[3] = False
            return m
        sp = CX.Space(card, mask)
        X = np.random.RandomState(0).randint(0, 4, (50, L))
        for spec in SPECS[:2] + [{"model": "bayesnet", "graph": "chow_liu"}, {"model": "mixture", "K": 2},
                                 {"model": "hmm", "chi": 2}]:
            m = CX.make_model(spec, sp, X, None, None, np.random.RandomState(0))
            s = m.sample(300, np.random.RandomState(1))
            self.assertFalse(np.any((s[:, 1:] == 3) & (s[:, :-1] == 3)), spec)

    def test_chow_liu_recovers_planted_tree(self):
        rng = np.random.RandomState(0)
        n, L, F = 800, 6, 4
        parents = {1: 0, 2: 0, 3: 2, 4: 3, 5: 1}
        X = np.zeros((n, L), int)
        X[:, 0] = rng.randint(0, F, n)
        for v in range(1, L):
            noise = rng.random(n) < 0.2
            X[:, v] = np.where(noise, rng.randint(0, F, n), X[:, parents[v]])
        g = CX.chow_liu(X, [F] * L)
        self.assertEqual({frozenset(e) for e in g.edges}, {frozenset((p, c)) for c, p in parents.items()})

    def test_structural_relations_tss(self):
        rel = CX.structural_relations(CX.TSS_EDGES)
        self.assertEqual(sorted(k for k, v in rel.items() if v == "series"), [(0, 2), (0, 4), (1, 5), (2, 5)])
        self.assertEqual(sorted(k for k, v in rel.items() if v == "disjoint"), [(0, 5), (1, 4), (2, 3)])
        self.assertEqual(CX.series_forest(CX.TSS_EDGES).parents, [(), (), (0,), (), (0,), (2,)])
        # the encoding chain has no series link
        self.assertFalse(any(rel[(a, a + 1)] == "series" for a in range(5)))

    def test_permutation_keeps_marginals(self):
        X = _data(50)
        Xp = CX.permute_columns(X, np.random.RandomState(0))
        for l in range(6):
            self.assertEqual(sorted(X[:, l]), sorted(Xp[:, l]))

    def test_scaling_parameters(self):
        """Parameters grow linearly in L for trees, chains, mixtures and HMMs (fixed F, parents, K, chi)."""
        for L in (6, 30, 120):
            sp = CX.Space([7] * L)
            self.assertEqual(CX.BayesNet(sp, CX.chain(L)).n_params(), 6 + (L - 1) * 7 * 6)
            self.assertEqual(CX.Mixture(sp, 3).n_params(), 2 + 3 * L * 6)
            self.assertEqual(CX.HMM(sp, 2).n_params(), 1 + (L - 1) * 2 + 2 * L * 6)


class Glue(unittest.TestCase):
    def test_validate(self):
        SCL.validate(None)
        SCL.validate({"model": "bayesnet", "graph": "chow_liu", "beta": 2.0, "data": "evaluated", "M": 20})
        for bad in ({"model": "tree"}, {"model": "product", "graph": "chain"}, {"model": "bayesnet"},
                    {"model": "product", "data": "evaluated"}, {"model": "product", "M": 20},
                    {"model": "product", "beta": 0}, {"model": "product", "foo": 1}):
            with self.assertRaises(ValueError, msg=bad):
                SCL.validate(bad)

    def test_new_variants_are_C5_plus_stageCL(self):
        base = V.load_yaml(os.path.join(VARIANTS_DIR, "sb_reest10_u1nr.yaml"))
        names = [f[:-5] for f in os.listdir(VARIANTS_DIR) if f.startswith("cl_") and f.endswith(".yaml")]
        self.assertGreaterEqual(len(names), 9)
        for name in names:
            doc = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(doc)
            self.assertEqual({k: v for k, v in doc.items() if k not in ("name", "stageCL")},
                             {k: v for k, v in base.items() if k != "name"}, name)


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=300)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def test_m0_product_equals_s5_pmf(self):
        """M0 fits the product to the S5 elites: its marginals are the engine's S5 PMF (Laplace 1, alpha 1)."""
        state, checked = {}, []
        orig = SCL.install

        def keep(engine, cfg, sb=None):
            state["e"] = engine
            return orig(engine, cfg, sb)
        orig_fit = SCL.fit_individual

        def fit_check(engine, cfg, i, K, L, F, structure):
            m = orig_fit(engine, cfg, i, K, L, F, structure)
            if m is not None:
                np.testing.assert_allclose(np.array(m.p), engine.qpop_net.probabilities[i], atol=0.011)
                checked.append(1)
            return m
        with mock.patch.object(SCL, "install", keep), mock.patch.object(SCL, "fit_individual", fit_check):
            m = self.ws.run("cl_m0", seed=3, out=os.path.join(self.ws.dir, "m0"))
        self.assertEqual(m["status"], "ok")
        self.assertGreater(len(checked), 20)

    def test_reproducible_and_resume_identical(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        for name in ("cl_cl20g", "cl_f20g"):
            out = lambda tag: os.path.join(self.ws.dir, name + tag)  # noqa: E731
            m1 = self.ws.run(name, seed=7, out=out("r1"))
            m2 = self.ws.run(name, seed=7, out=out("r2"))
            self.assertEqual(m1["effective_parameters"]["stageCL"], m1["variant"]["stageCL"])
            same_run(self, self.ws.run_dir(m1, out("r1")), self.ws.run_dir(m2, out("r2")))
            original, st = BenchmarkEvaluator.__call__, {"crashed": False}

            def crash_at_6(ev, params, nets, generation=None):
                if generation == 6 and not st["crashed"]:
                    st["crashed"] = True
                    raise KeyboardInterrupt("simulated crash")
                return original(ev, params, nets, generation=generation)
            with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
                with self.assertRaises(KeyboardInterrupt):
                    self.ws.run(name, seed=7, out=out("res"))
            resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 7, out("res"), resume=True)
            self.assertEqual(resumed["resumed_from_generation"], 5)
            same_run(self, self.ws.run_dir(m1, out("r1")), self.ws.run_dir(resumed, out("res")))

    def test_functional_dedup(self):
        """dedup: functional drops observations computing the same cell function (dead edges -> none)."""
        canon = SCL.STRUCTURES["nats_tss"]["canonical"]
        # edge 0->1 is dead when node 1 has no outgoing edge (g2 = 1->2 and g4 = 1->3 are none)
        self.assertEqual(canon((3, 2, 0, 1, 0, 2)), canon((0, 2, 0, 1, 0, 2)))
        self.assertNotEqual(canon((3, 2, 3, 1, 0, 2)), canon((0, 2, 3, 1, 0, 2)))
        SCL.validate({"model": "product", "data": "evaluated", "M": 50, "dedup": "functional"})
        with self.assertRaises(ValueError):
            SCL.validate({"model": "product", "data": "evaluated", "M": 50, "dedup": "exact"})
        out = os.path.join(self.ws.dir, "dedup")
        m = self.ws.run("cl_p50d", seed=5, out=out)
        self.assertEqual(m["status"], "ok")
        with open(os.path.join(self.ws.run_dir(m, out), "stageCL_log.jsonl")) as f:
            n = [json.loads(line)["n_obs"] for line in f]
        self.assertTrue(n and max(n) <= 50 and min(n) < 50)

    def test_neutral_runs(self):
        from run_benchmark_search import run_one
        for name in ("cl_cl", "cl_prod_h20"):
            m = run_one(self.ws.protocol_path, self.ws.variant_path(name), 4, os.path.join(self.ws.dir, "neu"),
                        neutral_objectives=True)
            self.assertEqual(m["status"], "ok")


class C5Unchanged(unittest.TestCase):
    """C5 (and every arm without stageCL) is bit-identical with the Stage CL code: replay of stored B1c runs."""

    def test_c5_b1c_replay(self):
        from run_benchmark_search import run_one
        src = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB1c")
        if not os.path.isdir(src):
            self.skipTest("B1c runs not available")
        with tempfile.TemporaryDirectory() as tmp:
            for proto in ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err12_flops__dist1000_cap2000"):
                for seed in (61, 100):
                    m = run_one(os.path.join(ROOT, "benchmark_configs", "protocols", proto + ".yaml"),
                                os.path.join(VARIANTS_DIR, "sb_reest10_u1nr.yaml"), seed, tmp)
                    a = np.load(os.path.join(src, proto, "sb_reest10_u1nr", f"seed_{seed:03d}", "eval_trace.npz"))
                    b = np.load(os.path.join(tmp, proto, "sb_reest10_u1nr", f"seed_{seed:03d}", "eval_trace.npz"))
                    for k in a.files:
                        np.testing.assert_array_equal(a[k], b[k], err_msg=f"{proto} {seed} {k}")


if __name__ == "__main__":
    unittest.main()
