"""Gate NSS-0-OR: subspace views of NSS-v1a in the competitive engine (benchmarks/nss.py ``subspace=``).

The view restricts the alphabet and translates local gene indices to the original NSS-v1a indices; blocks, F0,
canonical spec and arch_id are those of NSS-v1a. Without the option every path is the full space, unchanged.
Runs: C5 and the four baselines on every subspace (synthetic backend, integration only), only authorised
operations, budget in canonical architectures, reproducible, resumable.
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmark_factory.search_space import nss_subspaces as SS
from benchmark_factory.search_space.nss_v1a import OPS, NSSv1a
from benchmarks.nss import NSSEvaluator, NSSSpace, SyntheticBackend, canonical_archive_from_trace
from benchmarks.nss_run import run_nss, validate_protocol

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VARIANTS = os.path.join(ROOT, "benchmark_configs", "variants")
PROTOCOL = os.path.join(ROOT, "benchmark_configs", "protocols", "nss_v1a_synthetic_flops__dist1000_cap3000.yaml")
OBJ = [{"name": "val_accuracy", "column": "val_accuracy"}, {"name": "flops_m", "column": "flops_m"}]
ARMS = ("sb_reest10_u1nr", "nss0_nsga2_dedup", "nss0_nsga3_dedup", "nss0_moead_dedup", "random_search")


class TestDefinitions(unittest.TestCase):
    def test_alphabets(self):
        exp = {"s_conv": ["skip", "conv3_n", "conv3_w", "conv5_n", "conv5_w"],
               "s_conv_res": ["skip", "conv3_n", "conv3_w", "conv5_n", "conv5_w", "res3_n", "res3_w"],
               "s_conv_se": ["skip", "conv3_n", "conv3_w", "conv5_n", "conv5_w", "seconv3_n", "seconv3_w"],
               "s_efficient": ["skip", "dwsep3_n", "dwsep3_w", "mbconv3_n", "mbconv3_w"]}
        for n, ops in exp.items():
            self.assertEqual(list(SS.ops(n)), ops)
            self.assertEqual([OPS[i] for i in SS.global_indices(n)], ops)
            self.assertEqual(SS.global_indices(n)[0], 0)                       # skip kept, index 0
            for f in SS.families(n):                                          # both widths of every family
                self.assertIn(f"{f}_n", ops)
                self.assertIn(f"{f}_w", ops)
        self.assertEqual(SS.ops(SS.FULL), OPS)
        self.assertEqual(SS.cardinality(SS.FULL)["canonical"], 22621 ** 3)
        self.assertEqual(SS.cardinality("s_conv")["canonical"], 341 ** 3)
        self.assertEqual(SS.cardinality("s_conv_res")["canonical"], 1555 ** 3)
        with self.assertRaises(ValueError):
            SS.families("s_pool")

    def test_membership(self):
        empty = {"stages": [[], [], []]}
        self.assertEqual(SS.memberships(empty), list(SS.C002_SUBSPACES))
        conv = {"stages": [["conv3_n"], ["conv5_w"], []]}
        self.assertEqual(SS.memberships(conv), ["s_conv", "s_conv_res", "s_conv_se"])
        self.assertEqual(SS.memberships({"stages": [["mbconv3_w"], [], ["dwsep3_n"]]}), ["s_efficient"])
        self.assertEqual(SS.memberships({"stages": [["res3_n", "seconv3_n"], [], []]}), [])


class TestView(unittest.TestCase):
    def test_full_view_unchanged(self):
        a, b, c = NSSSpace(), NSSSpace(subspace=None), NSSSpace(subspace=SS.FULL)
        self.assertEqual(a.describe(), b.describe())
        self.assertEqual(a.describe(), c.describe())
        self.assertNotIn("subspace", a.describe())
        rng = np.random.default_rng(0)
        for _ in range(50):
            g = tuple(int(x) for x in rng.integers(0, 13, 12))
            self.assertEqual(c.arch_id(g), a.arch_id(g))
            self.assertEqual(c.static_metrics(g), a.static_metrics(g))

    def test_translation_identity_and_f0(self):
        full, fs = NSSSpace(), NSSv1a()
        rng = np.random.default_rng(1)
        for n in SS.C002_SUBSPACES:
            v = NSSSpace(subspace=n)
            self.assertEqual(v.alphabet, SS.ops(n))
            self.assertEqual(v.describe()["local_to_global"], list(SS.global_indices(n)))
            self.assertEqual(v.canonical_size, SS.cardinality(n)["canonical"])
            for _ in range(100):
                loc = tuple(int(x) for x in rng.integers(0, len(v.alphabet), 12))
                glo = v.to_global(loc)
                self.assertEqual([OPS[i] for i in glo], [v.alphabet[i] for i in loc])
                self.assertEqual(v.decode(loc), [v.alphabet[i] for i in loc])
                self.assertEqual(v.names_to_genotype(v.decode(loc)), loc)
                self.assertEqual(v.arch_id(loc), full.arch_id(glo))              # same identity as NSS-v1a
                self.assertEqual(v.arch_id(loc), fs.arch_id(fs.decode(glo)))
                self.assertEqual(v.genotype_to_arch_str(loc), full.arch_id(glo))  # U1-NR key
                self.assertEqual(v.static_metrics(loc), full.static_metrics(glo))
                self.assertEqual(v.canonical_genotype(loc), full.canonical_genotype(glo))
                self.assertTrue(SS.contains(n, v.spec(loc)))
                self.assertEqual(v.validate(loc), [])
            with self.assertRaises(ValueError):
                v.arch_id((len(v.alphabet),) + (0,) * 11)                         # outside the local alphabet
            with self.assertRaises(ValueError):
                v.names_to_genotype(["res3_n" if n == "s_efficient" else "mbconv3_n"] + ["skip"] * 11)

    def test_skip_synonyms_in_view(self):
        v = NSSSpace(subspace="s_conv")
        a = (1, 0, 4, 0) + (0,) * 8                       # conv3_n, skip, conv5_w, skip
        b = (0, 1, 0, 4) + (0,) * 8
        self.assertEqual(v.arch_id(a), v.arch_id(b))
        ev = NSSEvaluator(v, SyntheticBackend(), OBJ, 10, 40)
        ev([{}, {}], [v.decode(a), v.decode(b)])
        self.assertEqual(len(ev.registry), 1)
        self.assertEqual(ev.counters()["synonym_requests"], 1)

    def test_protocol_key(self):
        p = yaml.safe_load(open(PROTOCOL))
        validate_protocol(p)
        validate_protocol(dict(p, subspace="s_conv"))
        with self.assertRaises(ValueError):
            validate_protocol(dict(p, subspace="s_pool"))


class TestRuns(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def protocol(self, sub, U=200, cap=600):
        p = yaml.safe_load(open(PROTOCOL))
        p.update(name=f"nss_test_{sub}", budget=cap, distinct_budget=U, subspace=sub)
        path = os.path.join(self.dir, f"p_{sub}.yaml")
        yaml.safe_dump(p, open(path, "w"))
        return path

    def variant(self, base):
        v = yaml.safe_load(open(os.path.join(VARIANTS, base + ".yaml")))
        path = os.path.join(self.dir, v["name"] + ".yaml")
        yaml.safe_dump(v, open(path, "w"))
        return path

    @staticmethod
    def run_dir(meta, out):
        return os.path.join(out, meta["protocol"]["name"], meta["variant"]["name"], f"seed_{meta['seed']:04d}")

    def test_all_arms_all_subspaces(self):
        full = NSSSpace()
        for sub in SS.C002_SUBSPACES:
            v = NSSSpace(subspace=sub)
            allowed = set(SS.ops(sub))
            for arm in ARMS:
                with self.subTest(sub=sub, arm=arm):
                    out = os.path.join(self.dir, f"o_{sub}")
                    m = run_nss(self.protocol(sub), self.variant(arm), 7, out)
                    self.assertEqual(m["status"], "ok")
                    self.assertEqual(m["space"]["subspace"], sub)
                    c = m["counters"]
                    self.assertGreaterEqual(c["unique_architectures"], 200)
                    t = np.load(os.path.join(self.run_dir(m, out), "eval_trace.npz"))
                    G = t["genotype"].astype(int)
                    self.assertTrue(((G >= 0) & (G < len(v.alphabet))).all())     # local indices
                    for g in G:
                        self.assertTrue(set(v.decode(g)) <= allowed)
                        self.assertTrue(SS.contains(sub, v.spec(g)))
                    ids = [v.arch_id(g) for g in G]
                    self.assertEqual([t["arch_ids"][r] for r in t["row"]], ids)    # counted by arch_id
                    self.assertEqual(len(set(ids)), c["unique_architectures"])
                    self.assertEqual(ids, [full.arch_id(v.to_global(g)) for g in G])
                    if m["final_archive"] is not None:
                        arch = m["final_archive"]["arch_ids"]
                        self.assertEqual(len(set(arch)), len(arch))
                        rows = canonical_archive_from_trace(t, ["max", "min"])
                        self.assertEqual(set(arch), {t["arch_ids"][r] for r in rows})

    def test_reproducible(self):
        for arm in ("sb_reest10_u1nr", "nss0_nsga2_dedup"):
            a = run_nss(self.protocol("s_efficient"), self.variant(arm), 3, os.path.join(self.dir, "a"))
            b = run_nss(self.protocol("s_efficient"), self.variant(arm), 3, os.path.join(self.dir, "b"))
            ta = np.load(os.path.join(self.run_dir(a, os.path.join(self.dir, "a")), "eval_trace.npz"))
            tb = np.load(os.path.join(self.run_dir(b, os.path.join(self.dir, "b")), "eval_trace.npz"))
            np.testing.assert_array_equal(ta["genotype"], tb["genotype"])
            self.assertEqual(a["final_archive"], b["final_archive"])

    def test_resume_matches_continuous(self):
        from benchmarks.nss import NSSEvaluator as E
        orig = E.__call__
        for arm in ("sb_reest10_u1nr", "nss0_nsga2_dedup", "nss0_moead_dedup"):
            with self.subTest(arm=arm):
                vp, pp = self.variant(arm), self.protocol("s_conv_res")
                full_out = os.path.join(self.dir, "full_" + arm)
                full = run_nss(pp, vp, 9, full_out)
                state = {"crashed": False}

                def crash(self_, params, nets, generation=None):
                    if generation == 4 and not state["crashed"]:
                        state["crashed"] = True
                        raise KeyboardInterrupt("simulated crash")
                    return orig(self_, params, nets, generation=generation)
                out = os.path.join(self.dir, "res_" + arm)
                with mock.patch.object(E, "__call__", crash):
                    with self.assertRaises(KeyboardInterrupt):
                        run_nss(pp, vp, 9, out)
                res = run_nss(pp, vp, 9, out, resume=True)
                self.assertIsNotNone(res["resumed_from_generation"])
                a = np.load(os.path.join(self.run_dir(full, full_out), "eval_trace.npz"))
                b = np.load(os.path.join(self.run_dir(res, out), "eval_trace.npz"))
                for k in ("genotype", "row", "objectives", "generation"):
                    np.testing.assert_array_equal(a[k], b[k])
                self.assertEqual(full["final_archive"], res["final_archive"])
                self.assertEqual(full["counters"], res["counters"])

    def test_registry_records_global_genotype(self):
        v = NSSSpace(subspace="s_efficient")
        ev = NSSEvaluator(v, SyntheticBackend(), OBJ, 10, 40)
        g = (1, 0, 4, 0) + (0,) * 8
        ev([{}], [v.decode(g)])
        r = ev.registry.records()[0]
        self.assertEqual(r["genotype"], list(g))
        self.assertEqual(r["genotype_global"], list(v.to_global(g)))
        f = NSSSpace()
        ef = NSSEvaluator(f, SyntheticBackend(), OBJ, 10, 40)
        ef([{}], [f.decode(g)])
        self.assertNotIn("genotype_global", ef.registry.records()[0])          # full space: records unchanged


if __name__ == "__main__":
    unittest.main()
