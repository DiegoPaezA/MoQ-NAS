"""NSS-0: NSS-v1a in the competitive engine (benchmarks/nss.py, benchmarks/nss_run.py).

Identity: skip synonyms are one architecture for the budget, the cache, the archive, U1-NR and the duplicate
elimination. Runs: valid, budget exact, reproducible, resumable (resumed == continuous), archive rebuilt from the
trace. Backends: synthetic, neutral, factory (eval_id lookup) and surrogate (predicted, with uncertainty).
"""
import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmarks.evaluator import BudgetExhausted
from benchmarks.nss import (FactoryBackend, MissingEvaluation, NeutralBackend, NSSEvaluator, NSSSpace,
                            SurrogateBackend, SyntheticBackend, canonical_archive_from_trace)
from benchmarks.nss_run import run_nss
from benchmarks.spaces import get_space

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VARIANTS = os.path.join(ROOT, "benchmark_configs", "variants")
PROTOCOL = os.path.join(ROOT, "benchmark_configs", "protocols", "nss_v1a_synthetic_flops__dist1000_cap3000.yaml")
OBJ = [{"name": "val_accuracy", "column": "val_accuracy"}, {"name": "flops_m", "column": "flops_m"}]

# stage 0: conv3_n, skip, conv5_w, skip  ==  conv3_n, conv5_w, skip, skip  (same canonical spec)
G1 = (1, 0, 4, 0) + (0,) * 8
G2 = (1, 4, 0, 0) + (0,) * 8


def names(space, g):
    return space.decode(g)


class TestSpace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = NSSSpace()

    def test_registered_and_shape(self):
        s = get_space("nss_v1a")
        self.assertEqual((s.num_genes, len(s.alphabet)), (12, 13))
        self.assertEqual(s.alphabet[0], "skip")
        self.assertEqual(s.size, 13 ** 12)

    def test_synonyms_share_identity_and_f0(self):
        s = self.s
        self.assertNotEqual(G1, G2)
        self.assertEqual(s.arch_id(G1), s.arch_id(G2))
        self.assertEqual(s.canonical_genotype(G1), G2)
        self.assertEqual(s.static_metrics(G1), s.static_metrics(G2))
        self.assertEqual(s.to_arch_str(names(s, G1)), s.genotype_to_arch_str(G2))

    def test_identity_is_the_factory_arch_id(self):
        from benchmark_factory.search_space.nss_v1a import NSSv1a
        f = NSSv1a()
        rng = np.random.default_rng(0)
        for _ in range(200):
            g = rng.integers(0, 13, 12)
            self.assertEqual(self.s.arch_id(g), f.arch_id(f.decode(g)))
            self.assertEqual(self.s.arch_id(self.s.canonical_genotype(g)), self.s.arch_id(g))

    def test_every_genotype_valid_and_built_params_match_f0(self):
        rng = np.random.default_rng(1)
        for k in range(2000):
            g = rng.integers(0, 13, 12)
            self.assertEqual(self.s.validate(g), [])
        for k in range(6):                       # building is slower: a few, params must equal F0
            g = rng.integers(0, 13, 12)
            net = self.s.build(g, seed=k)
            self.assertEqual(sum(p.numel() for p in net.parameters()), self.s.static_metrics(g)["params"])

    def test_bad_genotypes_rejected(self):
        with self.assertRaises(ValueError):
            self.s.decode([0] * 11)
        with self.assertRaises(ValueError):
            self.s.decode([13] + [0] * 11)
        with self.assertRaises(ValueError):
            self.s.names_to_genotype(["skip"] * 11 + ["conv7_n"])


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.s = NSSSpace()

    def ev(self, U=3, cap=10, backend=None):
        return NSSEvaluator(self.s, backend or SyntheticBackend(), OBJ, U, cap)

    def call(self, ev, genos, gen=0):
        return ev([{"candidate_id": i} for i in range(len(genos))], [names(self.s, g) for g in genos], generation=gen)

    def test_synonym_does_not_consume_budget(self):
        ev = self.ev(U=2, cap=10)
        out = self.call(ev, [G1, G2])
        self.assertEqual(out[0], out[1])
        c = ev.counters()
        self.assertEqual((c["unique_architectures"], c["unique_genotypes"], c["synonym_requests"],
                          c["backend_calls"], c["evaluation_requests"]), (1, 2, 1, 1, 2))
        self.call(ev, [(2,) + (0,) * 11])          # second distinct architecture: U reached after this batch
        with self.assertRaises(BudgetExhausted):
            self.call(ev, [(3,) + (0,) * 11])
        self.assertEqual(ev.exhausted, "distinct_budget")

    def test_request_cap(self):
        ev = self.ev(U=3, cap=3)
        self.call(ev, [G1, G2])
        with self.assertRaises(BudgetExhausted):
            self.call(ev, [G1, G2])
        self.assertEqual(ev.exhausted, "request_cap")

    def test_u1nr_view_is_canonical(self):
        ev = self.ev(U=5, cap=10)
        self.call(ev, [G1])
        seen = {ev.table.arch_strs[r] for r in ev._seen_rows}
        self.assertIn(ev.space.genotype_to_arch_str(G2), seen)      # the synonym counts as evaluated

    def test_synthetic_is_explicit_and_deterministic(self):
        b = SyntheticBackend()
        st = self.s.static_metrics(G1)
        e = b(self.s.arch_id(G1), G1, st)["val_error"]
        self.assertEqual(e, b(self.s.arch_id(G2), G2, st)["val_error"])
        self.assertTrue(0.08 <= e <= 0.75)
        out = self.call(self.ev(), [G1])[0]
        self.assertAlmostEqual(out["val_accuracy"], 1 - e)
        self.assertAlmostEqual(out["flops_m"], st["flops"] / 1e6)

    def test_neutral_values_per_architecture(self):
        ev = self.ev(U=5, cap=10, backend=NeutralBackend(7))
        out = self.call(ev, [G1, G2, (5,) + (0,) * 11])
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0], out[2])
        self.assertTrue(all(0 <= v < 1 for v in out[2].values()))

    def test_factory_backend_lookup_and_missing(self):
        from benchmark_factory import ids
        contract = {"dataset_id": "cifar10", "split_id": "5c86936747a10ef7", "input_resolution": [32, 32],
                    "fidelity_id": "F1", "protocol_id": "p" * 16, "training_seed": 1}
        aid = self.s.arch_id(G1)
        eid = ids.eval_id(aid, "cifar10", "5c86936747a10ef7", [32, 32], "F1", "p" * 16, 1)
        res = {eid: {"status": "completed", "contract": {"arch_id": aid}, "metrics": {"val_accuracy": 81.5}}}
        ev = self.ev(U=5, cap=10, backend=FactoryBackend(res, contract))
        out = self.call(ev, [G2])
        self.assertAlmostEqual(out[0]["val_accuracy"], 0.815)
        self.assertEqual(ev._provenance[0]["eval_id"], eid)
        with self.assertRaises(MissingEvaluation):
            self.call(ev, [(7,) + (0,) * 11])
        with self.assertRaises(ValueError):
            FactoryBackend(res, {**contract, "fidelity_id": "F4"})

    def test_surrogate_backend_flags_prediction(self):
        class M:
            version = "toy-0"

            def predict(self, x):
                return 0.2, 0.03
        b = SurrogateBackend(M(), lambda a, g, s: [s["flops"]])
        ev = self.ev(U=5, cap=10, backend=b)
        self.call(ev, [G1])
        self.assertEqual((b.kind, ev._provenance[0]["val_error_std"]), ("predicted", 0.03))
        with self.assertRaises(ValueError):
            SurrogateBackend(type("N", (), {"version": ""})(), None)

    def test_objective_senses_checked(self):
        with self.assertRaises(ValueError):
            NSSEvaluator(self.s, SyntheticBackend(), [{"name": "flops_m", "column": "val_accuracy"}], 3, 5)
        with self.assertRaises(ValueError):
            NSSEvaluator(self.s, SyntheticBackend(), OBJ, None, None)

    def test_restore_rebuilds_registry_and_cache(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "t.npz")
            ev = NSSEvaluator(self.s, SyntheticBackend(), OBJ, 10, 20, trace_path=p)
            self.call(ev, [G1, (2,) + (0,) * 11], gen=0)
            self.call(ev, [G2, (3,) + (0,) * 11], gen=1)
            ev2 = NSSEvaluator(self.s, SyntheticBackend(), OBJ, 10, 20)
            self.assertEqual(ev2.restore_trace(p, 0), 2)
            self.assertEqual(ev2.registry.arch_strs, ev.registry.arch_strs[:2])
            self.call(ev2, [G2, (3,) + (0,) * 11], gen=1)
            np.testing.assert_array_equal(ev2.trace()["objectives"], ev.trace()["objectives"])
            self.assertEqual(ev2.counters(), ev.counters())
        finally:
            shutil.rmtree(d)


class RunCase(unittest.TestCase):
    """Small B_dist runs (U = 200, cap 600) of the real engines on the synthetic backend."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        p = yaml.safe_load(open(PROTOCOL))
        p.update(name="nss_test", budget=600, distinct_budget=200)
        self.protocol = os.path.join(self.dir, "p.yaml")
        yaml.safe_dump(p, open(self.protocol, "w"))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def variant(self, base, **over):
        v = yaml.safe_load(open(os.path.join(VARIANTS, base + ".yaml")))
        v.update(over)
        path = os.path.join(self.dir, v["name"] + ".yaml")
        yaml.safe_dump(v, open(path, "w"))
        return path

    def run_dir(self, meta, out):
        return os.path.join(out, meta["protocol"]["name"], meta["variant"]["name"], f"seed_{meta['seed']:04d}")


SKIP_HEAVY = {op: (0.85 if op == "skip" else 0.15 / 12) for op in NSSSpace().alphabet}


class TestRuns(RunCase):
    def test_all_algorithms_valid_and_exact_budget(self):
        for v in ("sb_reest10_u1nr", "nss0_nsga2_dedup", "nss0_nsga3_dedup", "nss0_moead_dedup", "random_search"):
            with self.subTest(v=v):
                out = os.path.join(self.dir, "o")
                m = run_nss(self.protocol, self.variant(v), 5, out)
                self.assertEqual(m["status"], "ok")
                c = m["counters"]
                self.assertGreaterEqual(c["unique_architectures"], 200)
                self.assertLess(c["unique_architectures"], 200 + 20)          # overshoot < one batch
                t = np.load(os.path.join(self.run_dir(m, out), "eval_trace.npz"))
                s = NSSSpace()
                ids = [s.arch_id(g) for g in t["genotype"]]
                self.assertEqual([t["arch_ids"][r] for r in t["row"]], ids)  # row = canonical index
                self.assertTrue(all(s.validate(g) == [] for g in t["genotype"]))
                if m["final_archive"] is not None:
                    self.assertEqual(len(set(m["final_archive"]["arch_ids"])), len(m["final_archive"]["arch_ids"]))
                    rows = canonical_archive_from_trace(t, ["max", "min"])
                    self.assertEqual(set(m["final_archive"]["arch_ids"]), {t["arch_ids"][r] for r in rows})

    def test_reproducible(self):
        a = run_nss(self.protocol, self.variant("sb_reest10_u1nr"), 3, os.path.join(self.dir, "a"))
        b = run_nss(self.protocol, self.variant("sb_reest10_u1nr"), 3, os.path.join(self.dir, "b"))
        ta = np.load(os.path.join(self.run_dir(a, os.path.join(self.dir, "a")), "eval_trace.npz"))
        tb = np.load(os.path.join(self.run_dir(b, os.path.join(self.dir, "b")), "eval_trace.npz"))
        np.testing.assert_array_equal(ta["genotype"], tb["genotype"])
        self.assertEqual(a["final_archive"], b["final_archive"])

    def test_synonym_stress_archive_and_u1nr(self):
        """C5 with a skip-heavy initial PMF (a test configuration, not a method): synonyms are frequent; they must
        be served by the cache, never double-counted, and collapse to one archive member."""
        out = os.path.join(self.dir, "s")
        m = run_nss(self.protocol, self.variant("sb_reest10_u1nr", name="stress", initial_pmf=SKIP_HEAVY), 4, out)
        c = m["counters"]
        self.assertGreater(c["synonym_requests"], 0)
        self.assertGreater(c["unique_genotypes"], c["unique_architectures"])
        self.assertEqual(c["backend_calls"], c["unique_architectures"])
        arch = m["final_archive"]["arch_ids"]
        self.assertEqual(len(set(arch)), len(arch))
        t = np.load(os.path.join(self.run_dir(m, out), "eval_trace.npz"))
        rows = canonical_archive_from_trace(t, ["max", "min"])
        self.assertEqual(set(arch), {t["arch_ids"][r] for r in rows})

    def test_canonical_dedup_key_installed(self):
        from benchmarks import variants as V
        from benchmarks.nss import install_canonical_identity
        s = NSSSpace()
        ev = NSSEvaluator(s, SyntheticBackend(), OBJ, 10, 40)
        for name in ("nss0_nsga2_dedup", "nss0_moead_dedup"):
            v = yaml.safe_load(open(os.path.join(VARIANTS, name + ".yaml")))
            eng = V.build_engine(v, s, ev, os.path.join(self.dir, name), 40, seed=1)
            info = install_canonical_identity(eng, s)
            self.assertEqual(info["canonical_identity"], ["archive", "dedup"])
            self.assertEqual(eng._dedup_key(np.array(G1)), eng._dedup_key(np.array(G2)))

    def test_archive_collapses_synonyms(self):
        """Direct check of the archive step: two synonyms with identical objectives are one member (the oldest)
        with canonical identity, two members without it."""
        from benchmarks import variants as V
        from benchmarks.nss import install_canonical_identity
        s = NSSSpace()
        nets = np.array([G1, G2, (2,) + (0,) * 11])
        fits = np.array([[0.7, 50.0], [0.7, 50.0], [0.5, 60.0]])
        ids = ["0_0", "0_1", "0_2"]
        for name in ("sb_reest10_u1nr", "nss0_nsga2_dedup"):
            for canonical in (False, True):
                with self.subTest(v=name, canonical=canonical):
                    v = yaml.safe_load(open(os.path.join(VARIANTS, name + ".yaml")))
                    ev = NSSEvaluator(s, SyntheticBackend(), OBJ, 10, 40)
                    eng = V.build_engine(v, s, ev, os.path.join(self.dir, f"{name}{canonical}"), 40, seed=1)
                    if canonical:
                        install_canonical_identity(eng, s)
                    eng._evaluated_buffer = [(nets, fits, np.zeros((3, 0)), list(ids))]
                    eng.update_global_pareto_front()
                    self.assertEqual(list(eng.pareto_global_ids), ["0_0"] if canonical else ["0_0", "0_1"])
        from algorithms.qnas import moqnas
        from algorithms.pareto import archive as A
        self.assertIs(moqnas.oldest_per_genotype, A.oldest_per_genotype)   # restored after the call

    def test_resume_matches_continuous(self):
        from benchmarks.nss import NSSEvaluator as E
        orig = E.__call__
        for v in ("sb_reest10_u1nr", "nss0_nsga2_dedup", "nss0_moead_dedup"):
            with self.subTest(v=v):
                vp = self.variant(v)
                full_out = os.path.join(self.dir, "full_" + v)
                full = run_nss(self.protocol, vp, 9, full_out)
                state = {"crashed": False}

                def crash(self_, params, nets, generation=None):
                    if generation == 4 and not state["crashed"]:
                        state["crashed"] = True
                        raise KeyboardInterrupt("simulated crash")
                    return orig(self_, params, nets, generation=generation)
                out = os.path.join(self.dir, "res_" + v)
                with mock.patch.object(E, "__call__", crash):
                    with self.assertRaises(KeyboardInterrupt):
                        run_nss(self.protocol, vp, 9, out)
                res = run_nss(self.protocol, vp, 9, out, resume=True)
                self.assertIsNotNone(res["resumed_from_generation"])
                a = np.load(os.path.join(self.run_dir(full, full_out), "eval_trace.npz"))
                b = np.load(os.path.join(self.run_dir(res, out), "eval_trace.npz"))
                for k in ("genotype", "row", "objectives", "generation"):
                    np.testing.assert_array_equal(a[k], b[k])
                self.assertEqual(full["final_archive"], res["final_archive"])
                self.assertEqual(full["counters"], res["counters"])


if __name__ == "__main__":
    unittest.main()
