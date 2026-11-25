"""S1 / S2 preparation: selection rules, protocol guards, analysis functions and --check-only (writes nothing)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

import _common
import _prepare as Q
import nss_c004_build
import nss_n5_f2_noise_analysis as NA
import nss_n5_f2_noise_prepare as NP
import nss_n5_f2_s2_prepare as S2P
import nss_n5_f3_calibration_analysis as F3A
import nss_n5_f3_calibration_prepare as F3P
import nss_n5_s2_select as SEL

from benchmark_factory.catalog import f2_selection as S
from benchmark_factory.catalog import store
from benchmark_factory.scheduler.queue import QueueError
from benchmark_factory.trainer import protocol as P

DATA = os.path.join(ROOT, "data", "factory")
LOCAL = os.path.exists(os.path.join(DATA, "queue", "n5_calibration_f2_c10_matrix.json"))


def listing():
    out = {}
    for d in ("queue", os.path.join("catalog", "NSS-v1a"), "analysis"):
        for f in sorted(os.listdir(os.path.join(DATA, d))):
            if not f.endswith(("-wal", "-shm")):
                s = os.stat(os.path.join(DATA, d, f))
                out[os.path.join(d, f)] = (s.st_size, s.st_mtime_ns)
    return out


def quiet(f, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        f(*a)
    return buf.getvalue()


class TestSelectionRule(unittest.TestCase):
    def rows(self):
        return [{"arch_id": f"a{i:04d}", "role": ("train" if i % 10 < 8 else "val" if i % 10 == 8 else "test"),
                 "flops": 1000 + (i * 37) % 997, "family": "abc"[i % 3]} for i in range(600)]

    def test_quotas_exclusions_and_determinism(self):
        excl = {"a0000", "a0001"}
        a, info = S.select_s2(self.rows(), excluded=excl, quotas={"train": 100, "val": 30})
        b, _ = S.select_s2(list(reversed(self.rows())), excluded=excl, quotas={"train": 100, "val": 30})
        self.assertEqual(Counter(r["role"] for r in a), {"train": 100, "val": 30})
        self.assertEqual([r["arch_id"] for r in a], [r["arch_id"] for r in b])
        self.assertEqual(len({r["arch_id"] for r in a}), 130)
        self.assertFalse({r["arch_id"] for r in a} & excl)
        self.assertEqual(info["pool"], {"train": 478, "val": 60})
        for role, cells in info["strata"].items():
            for quota, size in cells.values():
                self.assertLess(abs(quota - info["quotas"][role] * size / info["pool"][role]), 1.0)

    def test_labels_are_not_read(self):
        a, _ = S.select_s2(self.rows(), quotas={"train": 50, "val": 10})
        b, _ = S.select_s2([{**r, "acc": hash(r["arch_id"]) % 100} for r in self.rows()], quotas={"train": 50, "val": 10})
        self.assertEqual([r["arch_id"] for r in a], [r["arch_id"] for r in b])

    def test_too_many_is_an_error(self):
        with self.assertRaises(ValueError):
            S.select_s2(self.rows(), quotas={"val": 61})

    def test_f3_rule_uses_even_quantiles_of_f2(self):
        rows = [{"arch_id": f"a{i:02d}", "f2": 80 + i * 0.1, "f1": -i} for i in range(60)]
        c = F3P.select(list(reversed(rows)))
        self.assertEqual([r["arch_id"] for r in c], [f"a{i:02d}" for i in range(1, 60, 2)])


class TestF3Guard(unittest.TestCase):
    def protocol(self, **kw):
        base = P.load(os.path.join(_common.PROTOCOLS, "nss_f3_cifar10_v1.yaml"))
        return P.from_dict({**{k: v for k, v in base.items() if k != "protocol_id"}, **kw})

    def test_draft_is_blocked_frozen_same_recipe_is_not(self):
        self.assertEqual(len(F3P.blockers(self.protocol(status="draft"))), 1)
        self.assertEqual(F3P.blockers(self.protocol(status="frozen")), [])

    def test_changed_recipe_is_blocked(self):
        self.assertTrue(F3P.blockers(self.protocol(status="frozen", epochs=100, eval_window=100)))


class TestAnalyses(unittest.TestCase):
    def inputs(self):
        cal = [{"arch_id": f"a{i}", "f2": 85 + i, "flops": 100 - i} for i in range(6)]
        mat = {"jobs": [{"job_id": f"a{i}s{s}", "arch_id": f"a{i}", "seed": s} for i in range(6) for s in (2, 3)]}
        res = {j["job_id"]: {"status": "completed", "contract": {"arch_id": j["arch_id"], "training_seed": j["seed"]},
                             "metrics": {"val_accuracy": 85 + int(j["arch_id"][1:]) + 0.1 * j["seed"]},
                             "env": {"gpu": "g", "instance_id": "1"}} for j in mat["jobs"]}
        return cal, mat, res

    def test_noise(self):
        cal, mat, res = self.inputs()
        out = NA.analyse(cal, mat, res)
        self.assertEqual((out["n_arch"], out["seeds"]), (6, [1, 2, 3]))
        self.assertAlmostEqual(out["reference"]["rho"], 1.0)
        self.assertAlmostEqual(out["mean_shift_vs_seed1"]["2"], 0.2)
        self.assertTrue(out["attainability"]["A1_seed_rho_reaches_absolute_threshold"])
        del res["a0s2"]
        with self.assertRaises(ValueError):
            NA.analyse(cal, mat, res)

    def test_f3(self):
        mat = {"jobs": [{"job_id": f"j{i}", "arch_id": f"a{i}", "f2_acc": 85.0 + i} for i in range(10)]}
        res = {f"j{i}": {"status": "completed", "contract": {"arch_id": f"a{i}"}, "metrics": {"val_accuracy": 90.0 + 0.5 * i},
                         "static": {"flops": 100 - i}, "cost": {"wall_s": 10.0}} for i in range(10)}
        out = F3A.analyse(mat, res)
        self.assertAlmostEqual(out["spearman"], 1.0)
        self.assertTrue(out["gate"]["pass"])
        self.assertIsNone(out["time"]["usd"])


@unittest.skipUnless(LOCAL, "needs the local catalog and queues")
class TestCheckOnlyOnLocalData(unittest.TestCase):
    def test_every_preparation_is_clean_and_writes_nothing(self):
        before = listing()
        out = quiet(NP.main, ["--check-only"])
        self.assertIn("check-only: 120 jobs valid", out)
        out = quiet(F3P.main, ["--check-only"])
        self.assertIn("check-only: 30 jobs valid", out)
        self.assertIn("S2 selection: 500", quiet(SEL.main, ["--check-only"]))
        self.assertIn("C004: 200 new records, 0 problems", quiet(nss_c004_build.main, ["--check-only"]))
        out = quiet(S2P.main, ["--check-only"])
        self.assertIn("500 jobs valid", out)
        self.assertIn("200 jobs valid", out)
        self.assertEqual(listing(), before)

    def test_c004_is_disjoint_and_sealed_from_the_f1_roles(self):
        p = _common.paths()
        new = nss_c004_build.build(p)[3]
        old = {r["arch_id"] for b in nss_c004_build.PREVIOUS
               for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl"))}
        self.assertFalse({r["arch_id"] for r in new} & old)
        self.assertEqual(Counter(r["surrogate_role"] for r in new), {"test": 200})
        self.assertEqual({r["catalog_batch"] for r in new}, {"C004"})
        f1_test = {r["arch_id"] for r in json.load(open(os.path.join(p["catalog"], "NSS-v1a", "c003_extension_v1.json")))["rows"]
                   if r["role"] == "test"}
        self.assertFalse({r["arch_id"] for r in SEL.build(p)["rows"]} & f1_test)

    def test_draft_f3_cannot_be_enqueued(self):
        status = P.load(os.path.join(_common.PROTOCOLS, "nss_f3_cifar10_v1.yaml"))["status"]
        if status != "draft":
            self.skipTest("F3 already frozen")
        before = listing()
        with self.assertRaises(SystemExit):
            quiet(F3P.main, [])
        self.assertEqual(listing(), before)

    def test_enqueue_in_a_temporary_directory(self):
        p = _common.paths()
        prot, jobs, rows = NP.plan(p)
        with tempfile.TemporaryDirectory() as d:
            tmp = {**p, "queue": d}
            out = None
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                out = Q.finish(tmp, NP.CAMPAIGN, prot, jobs, rows, {}, False)
            self.assertEqual(len(json.load(open(out))["jobs"]), 120)
            with self.assertRaises((SystemExit, QueueError)):
                Q.finish(tmp, "x", {**prot, "status": "draft"}, jobs, rows, {}, False)


if __name__ == "__main__":
    unittest.main()
