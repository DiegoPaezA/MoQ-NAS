"""Stage A frozen competitive matrix: structure, seeds, budget and variant consistency (no runs)."""
import os
import sys
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stageA_competitive as S  # noqa: E402
from benchmarks.variants import validate_variant  # noqa: E402


class TestStageAMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mx = S.load_matrix()

    def test_ten_arms_with_roles(self):
        arms = self.mx["arms"]
        self.assertEqual(set(arms), {"E6", "E3", "E0", "N2D", "N3D", "MOEAD", "MOEAD-S", "RS", "LOMONAS", "IMS-LOMONAS"})
        self.assertTrue(arms["MOEAD-S"]["role"].startswith("sensitivity"))
        self.assertEqual(arms["MOEAD"]["variant"], "moead_n20_t4_norm_dedup")
        self.assertEqual(arms["MOEAD-S"]["variant"], "moead_n100_t20_norm_dedup")

    def test_blocks_partition_arms(self):
        blocks = self.mx["execution_blocks"]
        allb = [a for b in blocks.values() for a in b]
        self.assertEqual(sorted(allb), sorted(self.mx["arms"]))
        self.assertEqual(set(blocks["block_2"]), {"LOMONAS", "IMS-LOMONAS"})

    def test_seeds_exploratory_and_disjoint_from_confirmation(self):
        seeds = S.seed_list(self.mx["seeds"])
        reserved = S.seed_list(self.mx["reserved_seeds"])
        self.assertEqual(seeds, list(range(1, 21)))
        self.assertFalse(set(seeds) & set(reserved))

    def test_protocols_frozen_distinct_budget(self):
        for inst, spec in self.mx["instances"].items():
            with open(S.proto_path(spec["protocol"])) as f:
                p = yaml.safe_load(f)
            self.assertEqual(p.get("budget_currency"), "distinct", inst)
            self.assertEqual(int(p.get("distinct_budget")), 1000, inst)
            self.assertEqual(int(p.get("budget")), 2000, inst)
            with open(S.proto_path(spec["protocol"])) as f:
                self.assertIn("FROZEN", f.read(), inst)

    def test_variants_valid_or_external(self):
        for arm, spec in self.mx["arms"].items():
            with open(S.var_path(spec["variant"])) as f:
                v = yaml.safe_load(f)
            if spec.get("source", "").startswith("adapter"):
                self.assertTrue(v["algorithm"].startswith("external_"), arm)
            else:
                validate_variant(v)

    def test_moead_frozen_parameters(self):
        for arm in ("MOEAD", "MOEAD-S"):
            with open(S.var_path(self.mx["arms"][arm]["variant"])) as f:
                v = yaml.safe_load(f)
            params = {**v.get("params", {}), **v}
            for k, x in S.MOEAD_FROZEN.items():
                found = [d[k] for d in (params, v.get("params", {}), v.get("moead", {})) if isinstance(d, dict) and k in d]
                self.assertTrue(found and found[0] == x, f"{arm}: {k}")


if __name__ == "__main__":
    unittest.main()
