"""Split of the S2 + test F2 queues into one campaign per machine, and the separation of the results by role (synthetic jobs
and results only; the local queues are not touched)."""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

import nss_n5_f2_s2_merge as M  # noqa: E402
import nss_n5_f2_s2_shard as S  # noqa: E402


def source(campaign, roles):
    rows = [{"job_id": f"{campaign}-{i:04d}", "role": r} for i, r in enumerate(roles)]
    jobs = {r["job_id"]: {"job_id": r["job_id"], "campaign": campaign, "x": i} for i, r in enumerate(rows)}
    return {"protocol_id": "p", "split_id": "s", "jobs": rows}, jobs


class Sharding(unittest.TestCase):
    def setUp(self):
        self.sources = [source("a", (["train"] * 4 + ["val"]) * 100), source("b", ["test"] * 200)]

    def test_every_shard_has_the_same_mix_and_no_job_is_lost(self):
        _, _, shards = S.split(self.sources)
        self.assertEqual([Counter(r["role"] for _, r in s) for s in shards], [Counter(train=100, val=25, test=50)] * 4)
        got = [j["job_id"] for s in shards for j, _ in s]
        self.assertEqual(sorted(got), sorted(x for _, jobs in self.sources for x in jobs))

    def test_only_the_campaign_name_changes_and_sources_are_not_mutated(self):
        original = {k: dict(v) for _, jobs in self.sources for k, v in jobs.items()}
        _, _, shards = S.split(self.sources)
        for k, s in enumerate(shards):
            for job, _ in s:
                self.assertEqual(job, {**original[job["job_id"]], "campaign": S.shard_name(k)})
        self.assertEqual(original, {k: v for _, jobs in self.sources for k, v in jobs.items()})

    def test_any_prefix_keeps_the_role_proportions(self):
        _, _, shards = S.split(self.sources)
        for s in shards:
            for n in (35, 70, 105):
                c = Counter(r["role"] for _, r in s[:n])
                for role, share in (("train", 4 / 7), ("val", 1 / 7), ("test", 2 / 7)):
                    self.assertLessEqual(abs(c[role] - share * n), 1.5)

    def test_uneven_sizes_differ_by_at_most_one(self):
        _, _, shards = S.split([source("a", ["train"] * 7 + ["val"] * 5), source("b", ["test"] * 6)])
        sizes = [len(s) for s in shards]
        self.assertEqual(sum(sizes), 18)
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_sources_must_share_protocol_and_split(self):
        other = source("b", ["test"])
        other[0]["split_id"] = "t"
        with self.assertRaises(SystemExit):
            S.split([source("a", ["train"]), other])

    def test_budget_and_deployment_files_match_the_shards(self):
        cfg = os.path.join(ROOT, "benchmark_configs", "factory")
        labels = set()
        for k in range(S.SHARDS):
            b = yaml.safe_load(open(os.path.join(cfg, f"vast_budget_f2s{k + 1}.yaml")))
            d = yaml.safe_load(open(os.path.join(cfg, f"vast_deployment_f2s{k + 1}.yaml")))
            self.assertEqual((b["campaign"], d["env"]["NSS_CAMPAIGN"]), (S.shard_name(k),) * 2)
            self.assertEqual(d["offer_filter"]["min_cuda"], 13.0)
            self.assertEqual(d["env"]["NSS_REQUIRE_SUPERVISOR"], "1")
            labels.add(d["label"])
        self.assertEqual(len(labels), S.SHARDS)


class Merge(unittest.TestCase):
    def result(self, d, job, attempt, status="completed"):
        path = os.path.join(d, "results", job, str(attempt))
        os.makedirs(path)
        json.dump({"job_id": job, "status": status}, open(os.path.join(path, "result.json"), "w"))

    def test_results_are_separated_by_role(self):
        roles = {"j1": "train", "j2": "val", "j3": "test"}
        with tempfile.TemporaryDirectory() as t:
            a, b, out = (os.path.join(t, x) for x in "abo")
            self.result(a, "j1", 1)
            self.result(a, "j3", 1)
            self.result(a, "j2", 1, "failed")
            with self.assertRaises(SystemExit):
                M.merge(roles, [a], out)
            self.assertFalse(os.path.exists(out))
            self.result(b, "j2", 2)
            self.result(b, "j1", 1)
            self.assertEqual(M.merge(roles, [a, b], out), {"missing": 0, "repeated": 1, "s2": 2, "sealed_test": 1})
            self.assertEqual(sorted(os.listdir(os.path.join(out, M.NAMES["s2"], "results"))), ["j1", "j2"])
            self.assertEqual(os.listdir(os.path.join(out, M.NAMES["sealed_test"], "results")), ["j3"])
            with self.assertRaises(SystemExit):
                M.merge(roles, [a, b], out)


if __name__ == "__main__":
    unittest.main()
