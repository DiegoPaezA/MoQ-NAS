import json
import os
import unittest

from benchmark_factory import ids
from benchmark_factory.catalog import store

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "factory", "catalog", "NSS-v1a")


@unittest.skipUnless(os.path.exists(os.path.join(ROOT, "C003.jsonl")), "C003 is local data")
class TestC003(unittest.TestCase):
    def test_disjoint_roles_partition_and_frozen_hashes(self):
        new = store.read_batch(os.path.join(ROOT, "C003.jsonl"))
        old = {r["arch_id"] for b in ("C000", "C001", "C002", "P012") for r in store.read_batch(os.path.join(ROOT, f"{b}.jsonl"))}
        ids_new = [r["arch_id"] for r in new]
        self.assertEqual((len(new), len(set(ids_new))), (1000, 1000))
        self.assertFalse(set(ids_new) & old)
        self.assertTrue(all(ids.partition_role(a) == "S" for a in ids_new))
        man = json.load(open(os.path.join(ROOT, "c003_extension_v1.json")))
        self.assertEqual(man["roles"], {"train": 800, "val": 100, "test": 100})
        for f, h in man["frozen_sha256"].items():
            self.assertEqual(ids.file_sha256(os.path.join(ROOT, f)), h, f)


if __name__ == "__main__":
    unittest.main()
