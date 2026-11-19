"""Catalog C002 (Gate NSS-0-OR (a)): label-free subspace selection rule ``c002_subspace_v1``.

The rule is tested on its own (it is fast and deterministic); if the local catalog files exist, the stored batch
and manifest are also checked against the rule and the frozen batches against their recorded hashes.
"""
import json
import os
import tempfile
import unittest
from collections import Counter

from benchmark_factory import ids
from benchmark_factory.catalog import store
from benchmark_factory.catalog import subspace_selection as C
from benchmark_factory.search_space import nss_subspaces as SS
from benchmark_factory.search_space.nss_v1a import NSSv1a

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAT = os.path.join(ROOT, "data", "factory", "catalog", "NSS-v1a")


class TestRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.space = NSSv1a()
        cls.picks, cls.infos = {}, {}
        for k, n in enumerate(SS.C002_SUBSPACES):
            cls.picks[n], cls.infos[n] = C.select_subspace(n, k, set(), cls.space)

    def test_quotas_and_membership(self):
        for n, picks in self.picks.items():
            self.assertEqual(len(picks), 40)
            self.assertEqual(Counter(p["cell"][0] for p in picks), {0: 13, 1: 14, 2: 13})
            cells = Counter(tuple(p["cell"]) for p in picks)
            self.assertEqual(cells, {(0, 0): 4, (0, 1): 5, (0, 2): 4, (1, 0): 5, (1, 1): 4, (1, 2): 5,
                                     (2, 0): 4, (2, 1): 5, (2, 2): 4})
            for p in picks:
                d = sum(len(s) for s in p["spec"]["stages"])
                self.assertEqual(C.band_of(d), p["cell"][0])
                self.assertEqual([len(s) for s in p["spec"]["stages"]], p["stratum"])
                self.assertGreater(d, 0)                                         # empty network excluded
                self.assertTrue(SS.contains(n, p["spec"]))
                aid = self.space.arch_id(p["spec"])
                self.assertEqual(ids.partition_role(aid), "S")                   # never T or V
                f = self.space.static_metrics(p["spec"], (3, 32, 32), 10)["flops"]
                lo, hi = self.infos[n]["flops_terciles_by_band"][p["cell"][0]]
                self.assertEqual(p["cell"][1], (f >= lo) + (f >= hi))       # searchsorted side="right"
            self.assertEqual(len({self.space.arch_id(p["spec"]) for p in picks}), 40)

    def test_deterministic(self):
        again, info = C.select_subspace("s_conv", 0, set(), self.space)
        self.assertEqual([p["spec"] for p in again], [p["spec"] for p in self.picks["s_conv"]])
        self.assertEqual(info, self.infos["s_conv"])

    def test_holdout_excluded(self):
        bad = {self.space.arch_id(self.picks["s_efficient"][0]["spec"])}
        again, info = C.select_subspace("s_efficient", 3, bad, self.space)
        self.assertNotIn(next(iter(bad)), {self.space.arch_id(p["spec"]) for p in again})
        self.assertEqual(info["excluded"]["frozen_holdout"], 1)

    def test_build_counts_shared_architectures_once(self):
        first = self.picks["s_conv"][0]["spec"]
        aid = self.space.arch_id(first)
        existing = {aid: ("C001", {"spec": first})}
        new, assign, _ = C.build_c002(existing, set(), self.space)
        self.assertEqual(len(assign), 160)
        self.assertNotIn(aid, {r["arch_id"] for r in new})                     # reused, not duplicated
        self.assertEqual(next(a for a in assign if a["arch_id"] == aid)["source_batch"], "C001")
        self.assertEqual(len({r["arch_id"] for r in new}), len(new))
        for r in new:
            self.assertEqual(r["catalog_batch"], "C002")
            self.assertTrue(r["c002_subspaces"])
            self.assertEqual(r["genotype"], self.space.canonical_genotype(r["spec"]))

    def test_draft_protocol_refused_by_labeling_queue(self):
        """C002 jobs use the regular Factory job contract; the labeling queue refuses them while F1 is a draft."""
        from benchmark_factory.scheduler.queue import Queue, QueueError
        from benchmark_factory.worker import make_job
        new, _, _ = C.build_c002({}, set(), self.space)
        man = {"dataset_id": "cifar10", "dataset_version": "v", "split_id": "s" * 16, "role": "D",
               "num_classes": 10}
        prot = {"fidelity_id": "F1", "protocol_id": "p" * 16, "name": "nss_f1_cifar10", "version": 1}
        job = make_job(new[0], man, prot, 1, "c002_c10_f1", "D", new[0]["static"]["input_resolution"])
        with tempfile.TemporaryDirectory() as d:
            q = Queue(os.path.join(d, "q.sqlite"))
            q.create_campaign("c002_c10_f1", "D", "labeling")
            with self.assertRaises(QueueError):
                q.enqueue(job, "draft", synthetic=False)
            self.assertTrue(q.enqueue(job, "frozen", synthetic=False))
            self.assertFalse(q.enqueue(job, "frozen", synthetic=False))         # idempotent by eval_id
            q.close()


@unittest.skipUnless(os.path.exists(os.path.join(CAT, "c002_subspaces_v1.json")), "local catalog not present")
class TestStoredC002(unittest.TestCase):
    def test_stored_matches_rule_and_frozen_files_intact(self):
        m = json.load(open(os.path.join(CAT, "c002_subspaces_v1.json")))
        for f, h in m["frozen_files_sha256"].items():
            self.assertEqual(ids.file_sha256(os.path.join(CAT, f)), h, f)
        cat = json.load(open(os.path.join(CAT, "catalog_c10_v1.json")))
        hold = ({r["arch_id"] for r in cat["cifar10"] if r["role"] in ("val", "test")}
                | {r["arch_id"] for r in cat["cifar100"] if r["role"] in ("val", "test")})
        existing = {}
        for b in ("C000", "C001", "P012"):
            for r in store.read_batch(os.path.join(CAT, f"{b}.jsonl")):
                existing.setdefault(r["arch_id"], (b, r))
        new, assign, _ = C.build_c002(existing, hold, NSSv1a())
        stored = store.read_batch(os.path.join(CAT, "C002.jsonl"))
        self.assertEqual([r["arch_id"] for r in stored], [r["arch_id"] for r in new])
        self.assertEqual([(a["subspace"], a["arch_id"]) for a in m["assignments"]],
                         [(a["subspace"], a["arch_id"]) for a in assign])
        self.assertFalse({a["arch_id"] for a in m["assignments"]} & hold)
        self.assertFalse({r["arch_id"] for r in stored} & set(existing))


if __name__ == "__main__":
    unittest.main()
