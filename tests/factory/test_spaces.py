"""N2 tests 2-4 (nss_v1_spec.md §3.7): NSS-v1a blocks, F0 additivity, identity, validity; S0 parity with N0;
deterministic initialisation; the FLOPs convention; the depth-stratified catalog; NSS-v1b compatibility."""
import csv
import os
import random
import unittest

import numpy as np
import torch
import yaml

from benchmark_factory import ids
from benchmark_factory.catalog import sampler
from benchmark_factory.search_space import get_space
from benchmark_factory.search_space import nss_v1a as N
from benchmark_factory.search_space.base import check_genotype, count_flops, count_params

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N0 = os.path.join(ROOT, "data", "factory", "n0", "n0_records.csv")


class TestNSSv1aBlocks(unittest.TestCase):
    def test_every_op_cin_stage_resolution(self):
        n = 0
        for R in (32, 28):
            for s in range(3):
                H = R // 2 ** s
                for op in N.NON_SKIP:
                    for cin in (N.BASE[s], 2 * N.BASE[s]):
                        m = N.block(op, cin, N.width(op, s)).eval()
                        with torch.no_grad():
                            y = m(torch.randn(2, cin, H, H))
                        self.assertEqual(tuple(y.shape), (2, N.width(op, s), H, H), op)
                        self.assertTrue(torch.isfinite(y).all())
                        self.assertGreater(count_flops(m, (cin, H, H)), 0)
                        n += 1
        self.assertEqual(n, 144)

    def test_f0_additivity_matches_full_build(self):
        sp = get_space("NSS-v1a")
        rng = np.random.default_rng(2025)
        for _ in range(40):
            spec = sp.decode(rng.integers(0, 13, 12))
            for R, ncls in ((32, 10), (28, 9)):
                net = sp.build(spec, (3, R, R), ncls, seed=0).eval()
                st = sp.static_metrics(spec, (3, R, R), ncls)
                self.assertEqual((count_params(net), count_flops(net, (3, R, R))), (st["params"], st["flops"]))
                with torch.no_grad():
                    self.assertEqual(tuple(net(torch.randn(2, 3, R, R)).shape), (2, ncls))

    def test_flops_convention_groups(self):
        m = N.block("dwsep3_n", 32, 32)
        conv = [x for x in m.modules() if isinstance(x, torch.nn.Conv2d)]
        dw = [c for c in conv if c.groups > 1][0]
        self.assertEqual(dw.groups, 32)
        expected = sum((c.in_channels // c.groups) * c.out_channels * c.kernel_size[0] * c.kernel_size[1] * 8 * 8 * 2
                       for c in conv)
        self.assertEqual(count_flops(m, (32, 8, 8)), expected)


class TestIdentityValidity(unittest.TestCase):
    sp = get_space("NSS-v1a")

    def test_identity_properties(self):
        sp = self.sp
        g = [1, 0, 0, 3, 5, 6, 0, 0, 9, 0, 11, 12]
        h = [0, 1, 3, 0, 0, 5, 6, 0, 0, 9, 11, 12]
        self.assertEqual(sp.arch_id(sp.decode(g)), sp.arch_id(sp.decode(h)))
        self.assertNotEqual(sp.arch_id(sp.decode([1, 0, 0, 0, 3, 5, 6, 0, 9, 0, 11, 12])), sp.arch_id(sp.decode(g)))
        self.assertNotEqual(sp.arch_id(sp.decode([3, 1, 0, 0] + g[4:])), sp.arch_id(sp.decode(g)))
        self.assertEqual(sp.arch_id(sp.decode(g)), sp.arch_id(sp.decode(list(g))))
        self.assertEqual(sp.arch_id(sp.decode(g)), "80e87d97728b475d")
        spec = sp.decode(g)
        self.assertEqual(sp.decode(sp.canonical_genotype(spec)), spec)

    def test_hash_is_pinned(self):
        # Pinned value: a change of the canonical form or of the hashing would silently re-key every label.
        spec = {"stages": [["conv3_n", "mbconv3_w"], [], ["res3_n"]]}
        self.assertEqual(self.sp.arch_id(spec), ids.sha256_hex("NSS-v1a" + ids.canonical_json(spec))[:16])
        self.assertEqual(self.sp.arch_id(spec), "991190bb7d2a1fad")

    def test_rejects_bad_genotypes(self):
        for g in ([0] * 11, [0] * 13, [13] + [0] * 11, [-1] + [0] * 11):
            with self.assertRaises(ValueError):
                self.sp.decode(g)

    def test_uniform_validity(self):
        rng = np.random.default_rng(7)
        seen = set()
        for g in rng.integers(0, 13, (10000, 12)):
            spec = self.sp.decode(g)
            self.assertEqual(self.sp.validate(spec, (3, 32, 32)), [])
            seen.add(self.sp.arch_id(spec))
        self.assertGreater(len(seen), 9990)

    def test_cardinality(self):
        c = N.cardinality()
        self.assertEqual(c["genotypes"], 13 ** 12)
        self.assertEqual(c["per_stage"], 22621)

    def test_config_matches_code(self):
        with open(os.path.join(ROOT, "benchmark_configs", "factory", "spaces", "nss_v1a.yaml")) as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(tuple(cfg["alphabet"]), N.OPS)
        self.assertEqual(tuple(cfg["base_widths"]), N.BASE)
        self.assertEqual((cfg["stages"], cfg["slots_per_stage"]), (N.STAGES, N.SLOTS))


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_weights_and_output(self):
        for version, spec, shape in (("NSS-v1a", {"stages": [["mbconv3_w"], ["res3_n"], ["seconv3_w"]]}, (3, 32, 32)),
                                     ("Native-S0", {"net_list": ["conv_3_1_32", "max_pool_2_2"] + ["no_op"] * 18},
                                      (3, 32, 32))):
            sp = get_space(version)
            a, b = sp.build(spec, shape, 10, seed=3).eval(), sp.build(spec, shape, 10, seed=3).eval()
            c = sp.build(spec, shape, 10, seed=4).eval()
            for (k, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
                self.assertTrue(torch.equal(x, y), k)
            self.assertFalse(all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), c.state_dict().values())))
            x = torch.randn(2, *shape)
            with torch.no_grad():
                self.assertTrue(torch.equal(a(x), b(x)))


class TestS0Parity(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(N0), "data/factory/n0/n0_records.csv not present (N0 output is not versioned)")
    def test_parity_with_n0_sample(self):
        """Fixed sample of n0_closure.md §3 (random.seed(7), 40 per dataset, S0 signature ef0157aaaec4)."""
        sp = get_space("Native-S0")
        with open(N0) as f:
            rows = [r for r in csv.DictReader(f) if r["space_sig"] == "ef0157aaaec4" and r["source"] == "search"]
        shapes = {"cifar10": ((3, 32, 32), 10), "pathmnist": ((3, 28, 28), 9), "tissuemnist": ((3, 28, 28), 8)}
        random.seed(7)
        ok = 0
        for ds, (shape, ncls) in shapes.items():
            for r in random.sample([x for x in rows if x["dataset"] == ds], 40):
                st = sp.static_metrics({"net_list": r["net_list"].split("/")}, shape, ncls)
                ok += abs(st["params"] - float(r["total_params"])) < 0.5
                ok += abs(st["flops"] - float(r["total_flops"])) < 0.5
        self.assertEqual(ok, 240)

    def test_s0_identity(self):
        sp = get_space("Native-S0")
        a = {"net_list": ["conv_3_1_32", "no_op"] + ["no_op"] * 18}
        b = {"net_list": ["no_op", "conv_3_1_32"] + ["no_op"] * 18}
        self.assertNotEqual(sp.arch_id(a), sp.arch_id(b))                       # positional id
        self.assertEqual(sp.arch_id_effective(a, 32), sp.arch_id_effective(b, 32))
        self.assertEqual(sp.decode(sp.encode(a["net_list"])), a)
        self.assertEqual(sp.fn_list[:3], ("avg_pool_2_2", "conv_1_1_32", "conv_1_1_64"))


class TestCatalog(unittest.TestCase):
    def test_depth_stratified(self):
        sp = get_space("NSS-v1a")
        recs = sampler.depth_stratified(sp, 2, seed=17)
        self.assertEqual(len(recs), 1 + 2 * 124)                 # stratum (0,0,0) holds a single architecture
        self.assertEqual(len({r["arch_id"] for r in recs}), len(recs))
        counts = {}
        for r in recs:
            self.assertEqual(sp.depths(r["spec"]), tuple(r["stratum"]))
            self.assertEqual(sp.arch_id(sp.decode(r["genotype"])), r["arch_id"])
            counts[tuple(r["stratum"])] = counts.get(tuple(r["stratum"]), 0) + 1
        self.assertEqual(len(counts), 125)
        again = sampler.depth_stratified(sp, 2, seed=17)
        self.assertEqual([r["arch_id"] for r in recs], [r["arch_id"] for r in again])
        # the uniform genotype prior is depth-biased; the stratified catalog is not
        uni = sampler.uniform_genotypes(sp, 500, seed=1)
        self.assertGreater(np.mean([sum(sp.depths(r["spec"])) / 3 for r in uni]), 3.5)
        self.assertAlmostEqual(np.mean([sum(r["stratum"]) / 3 for r in recs]), 2.0, delta=0.05)


class TestNSSv1bCompatibility(unittest.TestCase):
    """The Factory contracts do not assume one alphabet: a heterogeneous-alphabet decoder (NSS-v1b shape, test
    stub only) goes through check_genotype, arch_id and the partition roles unchanged."""

    def test_heterogeneous_alphabets(self):
        sizes = (5, 2, 6, 6, 6, 6) * 3 + (3, 3)
        self.assertEqual(len(sizes), 20)
        g = [0, 1, 0, 0, 0, 0, 2, 0, 1, 2, 3, 4, 4, 1, 5, 5, 5, 5, 1, 2]
        self.assertEqual(check_genotype(g, sizes, "NSS-v1b"), g)
        with self.assertRaises(ValueError):
            check_genotype([0, 2] + g[2:], sizes, "NSS-v1b")      # width gene has 2 values
        def canon(x):                                               # inactive slots do not enter the spec
            return {"stages": [{"d": x[i], "w": x[i + 1], "ops": list(x[i + 2:i + 2 + x[i]])} for i in (0, 6, 12)],
                    "transitions": x[18:]}
        spec = canon(g)
        g2 = list(g)
        g2[2] = 5                                                   # inactive slot of stage 1 (d=0)
        self.assertEqual(ids.arch_id("NSS-v1b", spec), ids.arch_id("NSS-v1b", canon(g2)))
        g3 = list(g)
        g3[8] = 5                                                   # active slot of stage 2 (d=2)
        self.assertNotEqual(ids.arch_id("NSS-v1b", spec), ids.arch_id("NSS-v1b", canon(g3)))
        self.assertIn(ids.partition_role(ids.arch_id("NSS-v1b", spec)), "STV")
        self.assertEqual((2 * sum(6 ** d for d in range(5))) ** 3 * 9, 3110 ** 3 * 9)


if __name__ == "__main__":
    unittest.main()
