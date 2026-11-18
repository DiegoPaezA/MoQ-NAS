"""Stage B0: the S1/S2/S3/S5 mechanisms (benchmarks.stageB) are correct, isolated, reproducible and resumable."""
import math
import os
import unittest
from unittest import mock

import numpy as np

from benchmarks import stageB as B
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_qnas_data, load_trace

FLOOR = 0.002
SB = ("sb_s2", "sb_u1", "sb_eag", "sb_s2_frozen", "sb_ahk", "sb_dcga", "sb_reest03", "sb_reest10")


def same_run(test, da, db):
    ta, tb = load_trace(da), load_trace(db)
    for k in ("row", "generation", "position"):
        test.assertTrue(np.array_equal(ta[k], tb[k]), k)
    pa, pb = load_qnas_data(da), load_qnas_data(db)
    test.assertEqual(sorted(pa), sorted(pb))
    for g in pa:
        test.assertTrue(np.array_equal(pa[g]["net_probs"], pb[g]["net_probs"]), g)


class Rotation(unittest.TestCase):
    def test_norm_preserved_and_only_plane_changes(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = rng.dirichlet(np.ones(5))
            p = np.maximum(p, FLOOR); p /= p.sum()
            a = np.sqrt(p)
            x, b = rng.choice(5, 2, replace=False)
            a2 = B.givens_rotate(a, x, b, rng.uniform(0, 0.5), FLOOR)
            self.assertAlmostEqual(float(np.sum(a2 ** 2)), 1.0, places=12)
            others = [k for k in range(5) if k not in (x, b)]
            self.assertTrue(np.array_equal(a2[others], a[others]))
            self.assertGreaterEqual(a2[b], a[b] - 1e-15)                        # towards b
            self.assertGreaterEqual(a2[x] ** 2, min(FLOOR, a[x] ** 2) - 1e-12)   # support (R3)

    def test_angles_add_without_cap(self):
        a = np.sqrt(np.full(5, 0.2))
        one = B.givens_rotate(B.givens_rotate(a, 0, 3, 0.03, FLOOR), 0, 3, 0.05, FLOOR)
        both = B.givens_rotate(a, 0, 3, 0.08, FLOOR)
        self.assertTrue(np.allclose(one, both, atol=1e-14))

    def test_cap_keeps_floor_and_is_absorbing(self):
        a = np.sqrt(np.full(5, 0.2))
        for _ in range(500):
            a = B.givens_rotate(a, 0, 3, 0.1, FLOOR)
        self.assertAlmostEqual(a[0] ** 2, FLOOR, places=12)
        self.assertTrue(np.array_equal(B.givens_rotate(a, 0, 3, 0.1, FLOOR), a))

    def test_x_equal_b_is_identity(self):
        a = np.sqrt(np.full(5, 0.2))
        self.assertTrue(np.array_equal(B.givens_rotate(a, 2, 2, 0.3, FLOOR), a))

    def test_matched_transfer_equals_one_event_at_uniform(self):
        ang, R, F = 0.02 * math.pi, 4, 5
        a = B.givens_rotate(np.sqrt(np.full(F, 1 / F)), 0, 1, ang / R, FLOOR)
        moved = a[1] ** 2 - 1 / F
        self.assertAlmostEqual(moved, B.matched_transfer(ang, R, F), places=12)
        p = B.euclid_transfer(np.full(F, 1 / F), 0, 1, B.matched_transfer(ang, R, F), FLOOR)
        self.assertAlmostEqual(0.5 * np.abs(p - 1 / F).sum(), moved, places=12)


class DifferentialRules(unittest.TestCase):
    def setUp(self):
        self.P = np.full((6, 5), 0.2)
        self.b = np.array([0, 1, 2, 3, 4, 0])

    def test_no_credit_no_change(self):
        obs = np.random.default_rng(1).integers(0, 5, (4, 6))
        for rule, step in (("ahk", 0.05), ("dcga", 0.01)):
            out = B.differential_update(self.P, obs, np.zeros(4, bool), self.b, rule, step, FLOOR)
            self.assertTrue(np.array_equal(out, self.P))

    def test_observation_equal_to_attractor_no_change(self):
        obs = np.tile(self.b, (4, 1))
        for rule, step in (("ahk", 0.05), ("dcga", 0.01)):
            out = B.differential_update(self.P, obs, np.ones(4, bool), self.b, rule, step, FLOOR)
            self.assertTrue(np.array_equal(out, self.P))

    def test_rows_stay_on_simplex_and_move_only_x_to_b(self):
        rng = np.random.default_rng(2)
        P = self.P.copy()
        for _ in range(300):
            obs = np.array([[rng.choice(5, p=P[l]) for l in range(6)] for _ in range(4)])
            for rule, step in (("ahk", 0.0157), ("dcga", 0.0063)):
                Q = B.differential_update(P, obs, rng.random(4) < 0.7, self.b, rule, step, FLOOR)
                self.assertTrue(np.allclose(Q.sum(1), 1.0))
                self.assertTrue(np.all(Q >= FLOOR - 1e-12))
            P = B.differential_update(P, obs, np.ones(4, bool), self.b, "ahk", 0.0157, FLOOR)
        # with consistent credit the PMF converges to the attractor (self-limited by the floor of the others)
        self.assertTrue(np.all(P[np.arange(6), self.b] > 0.9))

    def test_duel_neutral_expectations(self):
        # one duel between operators j=0 and k=1 at p = (0.5, 0.1, ...): fair-coin winner
        p = np.array([0.5, 0.1, 0.2, 0.1, 0.1]); P = np.tile(p, (1, 1))
        o01, o10 = np.array([[0], [1]]), np.array([[1], [0]])
        for rule, step in (("dcga", 0.01), ("ahk", 0.05)):
            up = B.duel_update(P, o01, np.array([0.0, 1.0]), rule, step, FLOOR)[0]   # winner operator 1
            dn = B.duel_update(P, o10, np.array([0.0, 1.0]), rule, step, FLOOR)[0]   # winner operator 0
            mean = 0.5 * (up + dn) - p
            if rule == "dcga":
                self.assertTrue(np.allclose(mean, 0, atol=1e-15))                  # martingale
            else:
                self.assertAlmostEqual(mean[1], (p[0] - p[1]) * math.sin(step) ** 2, places=12)
            self.assertTrue(np.array_equal(B.duel_update(P, o01, np.array([1.0, 1.0]), rule, step, FLOOR), P))

    def test_reestimate(self):
        counts = np.zeros((2, 6, 5)); counts[:, :, 1] = 5
        P = np.full((2, 6, 5), 0.2)
        q = B.reestimate(P, counts, 1.0, 1.0, FLOOR)
        self.assertTrue(np.allclose(q[..., 1], 6 / 10) and np.allclose(q[..., 0], 1 / 10))
        h = B.reestimate(P, counts, 0.3, 1.0, FLOOR)
        self.assertTrue(np.allclose(h, 0.7 * P + 0.3 * q))
        self.assertTrue(np.allclose(h.sum(-1), 1))


class Variation(unittest.TestCase):
    def test_uniform1_and_s2_are_hamming_one(self):
        rs = np.random.RandomState(3)
        P = np.random.default_rng(3).dirichlet(np.ones(5), size=6)
        for _ in range(2000):
            e = rs.randint(0, 5, 6)
            for c in (B.child_uniform1(e, 5, rs), B.child_s2(e, P, rs)):
                self.assertEqual(int(np.sum(c != e)), 1)

    def test_s2_gene_and_operator_distributions(self):
        rs = np.random.RandomState(4)
        P = np.full((6, 5), 0.05); P[:, 0] = 0.8; P[0] = [0.05, 0.6, 0.2, 0.1, 0.05]
        e = np.zeros(6, int)                        # gene 0 disagrees with the PMF; genes 1..5 agree
        w = B.s2_weights(e, P)
        self.assertAlmostEqual(w[0], 0.95 / (0.95 + 5 * 0.2))
        n = 40000
        genes, ops = np.zeros(6), np.zeros(5)
        for _ in range(n):
            c = B.child_s2(e, P, rs)
            l = int(np.flatnonzero(c != e)[0])
            genes[l] += 1
            if l == 0:
                ops[c[0]] += 1
        self.assertTrue(np.allclose(genes / n, w, atol=0.01))
        self.assertEqual(ops[0], 0)
        self.assertTrue(np.allclose(ops[1:] / ops.sum(), np.array([0.6, 0.2, 0.1, 0.05]) / 0.95, atol=0.015))

    def test_eag_one_expected_change_at_uniform(self):
        rs = np.random.RandomState(5)
        beta = B.eag_prob_for_one_change(6, 5)
        P = np.full((6, 5), 0.2)
        e = np.zeros(6, int)
        d = [int(np.sum(B.child_eag(e, P, beta, rs) != e)) for _ in range(20000)]
        self.assertAlmostEqual(np.mean(d), 1.0, delta=0.03)
        self.assertTrue(np.array_equal(B.child_eag(e, P, 1e-12, rs), e))


class Config(unittest.TestCase):
    def test_variants_valid_and_only_add_stageB(self):
        base = {"sb_s2_frozen": "moqnas_frozen_noxover"}
        for name in SB:
            v = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(v)
            b = V.load_yaml(os.path.join(VARIANTS_DIR, base.get(name, "moqnas_topk_directed_noxover") + ".yaml"))
            diff = {k for k in set(v) | set(b) if v.get(k) != b.get(k)}
            self.assertEqual(diff, {"name", "stageB"}, name)

    def test_dcga_transfer_matched_to_ahk(self):
        a = V.load_yaml(os.path.join(VARIANTS_DIR, "sb_ahk.yaml"))["stageB"]["update"]["angle"]
        t = V.load_yaml(os.path.join(VARIANTS_DIR, "sb_dcga.yaml"))["stageB"]["update"]["transfer"]
        self.assertAlmostEqual(t, B.matched_transfer(a, B.events_per_generation("attractor", 4), 5), places=6)

    def test_invalid_configs_rejected(self):
        bad = [{}, {"variation": {"operator": "x", "fraction": 0.5}},
               {"variation": {"operator": "s2", "fraction": 0}},
               {"variation": {"operator": "s2", "fraction": 0.5, "eag_model_prob": 0.2}},
               {"update": {"rule": "ahk"}}, {"update": {"rule": "dcga", "transfer": 2, "credit": "duel"}},
               {"update": {"rule": "ahk", "angle": 0.1, "credit": "other"}},
               {"update": {"rule": "reest", "alpha": 0, "laplace": 1}}, {"other": 1}]
        for cfg in bad:
            with self.assertRaises(ValueError, msg=repr(cfg)):
                B.validate(cfg)
        B.validate(None)


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=240)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def out(self, tag):
        return os.path.join(self.ws.dir, tag)

    def test_null_stageB_is_the_original_run(self):
        a = self.ws.run("moqnas_topk_directed_noxover", seed=3, out=self.out("orig"))
        b = self.ws.run("moqnas_topk_directed_noxover", seed=3, out=self.out("null"), stageB=None)
        self.assertNotIn("stageB", a["effective_parameters"])
        same_run(self, self.ws.run_dir(a, self.out("orig")), self.ws.run_dir(b, self.out("null")))

    def test_every_variant_runs_reproducibly(self):
        for name in SB:
            m1 = self.ws.run(name, seed=7, out=self.out("r1"))
            m2 = self.ws.run(name, seed=7, out=self.out("r2"))
            self.assertEqual(m1["status"], "ok", name)
            self.assertEqual(m1["effective_parameters"]["stageB"], m1["variant"]["stageB"])
            same_run(self, self.ws.run_dir(m1, self.out("r1")), self.ws.run_dir(m2, self.out("r2")))

    def test_variation_children_are_local_to_earlier_evaluations(self):
        for name in ("sb_s2", "sb_u1"):
            m = self.ws.run(name, seed=2, out=self.out("loc"))
            t = load_trace(self.ws.run_dir(m, self.out("loc")))
            from benchmarks.spaces import NATS_TSS
            geno = np.array([NATS_TSS.from_arch_str(self.ws.table.arch_strs[r]) for r in t["row"]])
            for g in range(2, int(t["generation"].max()) + 1):
                prev = geno[t["generation"] < g]
                for pos in range(10):                     # r < 2: positions 0..9 are variation children
                    sel = (t["generation"] == g) & (t["position"] == pos)
                    if not sel.any():
                        continue
                    c = geno[sel][0]
                    self.assertTrue(np.any(np.sum(prev != c, axis=1) == 1), (name, g, pos))

    def test_frozen_s2_keeps_uniform_pmf(self):
        m = self.ws.run("sb_s2_frozen", seed=1, out=self.out("fz"))
        d = load_qnas_data(self.ws.run_dir(m, self.out("fz")))
        for g in d:
            self.assertTrue(np.allclose(d[g]["net_probs"], 0.2))

    def test_resume_identical(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        for name in ("sb_ahk", "sb_s2", "sb_reest03"):
            full = self.ws.run(name, seed=5, out=self.out("full"))
            original, state = BenchmarkEvaluator.__call__, {"crashed": False}

            def crash_at_6(ev, params, nets, generation=None):
                if generation == 6 and not state["crashed"]:
                    state["crashed"] = True
                    raise KeyboardInterrupt("simulated crash")
                return original(ev, params, nets, generation=generation)

            with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
                with self.assertRaises(KeyboardInterrupt):
                    self.ws.run(name, seed=5, out=self.out("res"))
            resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 5, self.out("res"), resume=True)
            self.assertEqual(resumed["resumed_from_generation"], 5)
            same_run(self, self.ws.run_dir(full, self.out("full")), self.ws.run_dir(resumed, self.out("res")))

    def test_neutral_objectives_run(self):
        from run_benchmark_search import run_one
        for name in ("sb_ahk", "sb_dcga", "sb_s2"):
            m = run_one(self.ws.protocol_path, self.ws.variant_path(name), 4, self.out("neu"), neutral_objectives=True)
            self.assertEqual(m["status"], "ok")


if __name__ == "__main__":
    unittest.main()
