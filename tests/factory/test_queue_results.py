"""N2 tests 6-8, 11 (F4 path), 12 and the end-to-end worker: idempotent queue, lease expiry, atomic writes,
role guards, merge without duplicates, resume across a lost lease, export with manifest."""
import json
import os
import tempfile
import unittest

from benchmark_factory import ids
from benchmark_factory.catalog import sampler, store
from benchmark_factory.datasets import splits as S
from benchmark_factory.exports.table import export
from benchmark_factory.io import atomic_write_json
from benchmark_factory.results.merge import merge
from benchmark_factory.results.writer import result_path, write_final_test, write_result
from benchmark_factory.scheduler.queue import Queue, QueueError
from benchmark_factory.search_space import get_space
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, run_one
from tests.factory.test_data_trainer import TOY, toy_setup
from tests.factory.test_ids_schemas import result


def a_job(campaign="c", role="D", seed=1, split_role="D"):
    sp = get_space("NSS-v1a")
    rec = sampler.make_record(sp, [1] + [0] * 11, (3, 16, 16), 4, "test", 0, "T")
    _, m = toy_setup(role=split_role)
    return make_job(rec, m, P.load(TOY), seed, campaign, role, [16, 16])


class TestQueue(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.q = Queue(os.path.join(self.d.name, "q.sqlite"), lease_s=60, max_attempts=2)
        self.q.create_campaign("c", "D", "dry_run")

    def tearDown(self):
        self.q.close()
        self.d.cleanup()

    def test_idempotent_enqueue_and_completed_not_rerun(self):
        j = a_job()
        self.assertTrue(self.q.enqueue(j, "test_only", True))
        self.assertFalse(self.q.enqueue(j, "test_only", True))
        self.assertEqual(self.q.counts(), {"queued": 1})
        c = self.q.claim("w1", now=100)
        self.q.complete(j["job_id"], "w1", "path", now=101)
        self.assertIsNone(self.q.claim("w2", now=102))
        self.assertFalse(self.q.enqueue(j, "test_only", True))
        self.assertEqual(self.q.status(j["job_id"])["status"], "completed")
        self.q.force(j["job_id"], "audit", now=103)
        c2 = self.q.claim("w2", now=104)
        self.assertTrue(c2["force"])
        self.assertEqual(c2["attempt"], c["attempt"] + 1)
        self.assertIn("force: audit", [e[4] for e in self.q.events(j["job_id"])])

    def test_conflicting_content_is_refused(self):
        j = a_job()
        self.q.enqueue(j, "test_only", True)
        with self.assertRaises(QueueError):
            self.q.enqueue(dict(j, architecture_manifest_hash="other"), "test_only", True)

    def test_lease_expiry_requeues(self):
        j = a_job()
        self.q.enqueue(j, "test_only", True)
        self.q.claim("w1", now=1000)
        self.assertEqual(self.q.expire_leases(now=1030), [])
        self.assertEqual(self.q.expire_leases(now=1061), [j["job_id"]])
        self.assertEqual(self.q.status(j["job_id"])["status"], "queued")
        c = self.q.claim("w2", now=1062)
        self.assertEqual((c["attempt"], c["job"]["job_id"]), (2, j["job_id"]))
        with self.assertRaises(QueueError):
            self.q.complete(j["job_id"], "w1", "p")                   # the old worker lost the job

    def test_retry_then_final(self):
        j = a_job()
        self.q.enqueue(j, "test_only", True)
        self.q.claim("w", now=1)
        self.assertEqual(self.q.fail(j["job_id"], "w", "error", final=False, now=2), "queued")
        self.q.claim("w", now=3)
        self.assertEqual(self.q.fail(j["job_id"], "w", "error", final=False, now=4), "failed_final")
        j2 = a_job(seed=2)
        self.q.enqueue(j2, "test_only", True)
        self.q.claim("w", now=5)
        self.assertEqual(self.q.fail(j2["job_id"], "w", "nan", final=True, now=6), "failed_final")

    def test_role_and_kind_guards(self):
        with self.assertRaises(ValueError):                          # C split in a D campaign
            self.q.enqueue(a_job(split_role="C"), "test_only", True)
        self.q.create_campaign("lab", "D", "labeling")
        with self.assertRaises(QueueError):
            self.q.enqueue(a_job(campaign="lab"), "draft", False)    # draft protocol
        with self.assertRaises(QueueError):
            self.q.enqueue(a_job(campaign="lab"), "frozen", True)    # synthetic data
        with self.assertRaises(QueueError):
            self.q.create_campaign("c", "C", "dry_run")              # campaign role is immutable


class TestResults(unittest.TestCase):
    def test_atomic_write_leaves_nothing_visible_on_crash(self):
        with tempfile.TemporaryDirectory() as d:
            r = result()
            with self.assertRaises(RuntimeError):
                write_result(d, r, _fail_before_rename=True)
            p = result_path(d, r["eval_id"], 1)
            self.assertFalse(os.path.exists(p))
            self.assertEqual([f for f in os.listdir(os.path.dirname(p))], [])
            write_result(d, r)
            self.assertTrue(os.path.exists(p))

    def test_results_are_immutable(self):
        from benchmark_factory.results.writer import ResultExists
        with tempfile.TemporaryDirectory() as d:
            write_result(d, result())
            with self.assertRaises(ResultExists):
                write_result(d, result())

    def test_invalid_result_is_not_written(self):
        with tempfile.TemporaryDirectory() as d:
            r = result()
            r["metrics"]["test_accuracy"] = 1.0
            with self.assertRaises(ValueError):
                write_result(d, r)
            self.assertEqual(os.listdir(d), [])

    def test_final_test_is_separate(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_final_test(d, {"fidelity_id": "F1", "eval_id": "e", "attempt": 1, "metrics": {}})
            with self.assertRaises(ValueError):
                write_final_test(d, {"fidelity_id": "F4", "eval_id": "e", "attempt": 1,
                                     "metrics": {"val_accuracy": 1}})
            p = write_final_test(d, {"fidelity_id": "F4", "eval_id": "e", "attempt": 1,
                                     "metrics": {"test_accuracy": 1}})
            self.assertIn(os.path.join(d, "e"), p)

    def test_merge_two_workers_one_row_per_eval(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            r1 = result()
            r2 = result(attempt=2)
            write_result(a, r1)
            write_result(b, r1)                                       # identical duplicate (another worker)
            write_result(b, r2)                                       # later attempt
            other = result()
            c = dict(other["contract"], training_seed=7)
            other.update(contract=c, eval_id=ids.eval_id(c["arch_id"], c["dataset_id"], c["split_id"],
                                                         c["input_resolution"], c["fidelity_id"], c["protocol_id"], 7))
            other["job_id"] = other["eval_id"]
            write_result(a, other)
            out, conflicts = merge([a, b])
            self.assertEqual(len(out), 2)
            self.assertEqual(out[r1["eval_id"]]["attempt"], 2)
            self.assertEqual(conflicts, [])
            r3 = result()
            r3["metrics"]["val_accuracy"] = 99.0
            atomic_write_json(result_path(b, r3["eval_id"], 1), r3)   # same key, different content (bypass)
            _, conflicts = merge([a, b])
            self.assertEqual(len(conflicts), 1)


class TestEndToEnd(unittest.TestCase):
    """Catalog -> split -> enqueue -> worker (one simulated crash, lease expiry, resume) -> export."""

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {k: os.path.join(d, k) for k in ("catalog", "splits", "results", "checkpoints", "exports")}
            paths["protocols"] = "benchmark_configs/factory/protocols"
            sp = get_space("NSS-v1a")
            recs = [sampler.make_record(sp, g, (3, 16, 16), 4, "test", 0, "T000")
                    for g in ([1] + [0] * 11, [0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0], [0] * 12)]
            store.write_batch(os.path.join(paths["catalog"], "NSS-v1a", "T000.jsonl"), recs)
            src, m = toy_setup()
            S.save_manifest(paths["splits"], m)
            prot = P.load(TOY)
            q = Queue(os.path.join(d, "q.sqlite"), lease_s=60)
            q.create_campaign("dry", "D", "dry_run")
            for r in recs:
                q.enqueue(make_job(r, m, prot, 1, "dry", "D", [16, 16]), prot["status"], True)

            first = run_one(q, "w1", paths, allow_dirty=True, stop_after_epoch=1, now=1000)
            self.assertEqual(first[1], "running")                     # crashed after epoch 1
            done = [run_one(q, "w2", paths, allow_dirty=True, now=1000 + 61 + i) for i in range(3)]
            self.assertEqual(sorted(s for _, s in done), ["completed"] * 3)
            self.assertIsNone(run_one(q, "w2", paths, allow_dirty=True, now=2000))
            with open(q.status(first[0])["result_path"]) as f:
                res = json.load(f)
            self.assertTrue(res["cost"]["resumed"])
            self.assertEqual(res["attempt"], 2)
            self.assertTrue(res["env"]["allow_dirty"])
            self.assertIn("lease_expired", [e[4] for e in q.events(first[0])])

            out, _ = merge([paths["results"]])
            cat = store.read_catalog(paths["catalog"], "NSS-v1a")
            exp_dir, man = export(out, cat, {prot["protocol_id"]: prot}, {m["split_id"]: m}, paths["exports"], "x")
            self.assertEqual(man["rows"], 3)
            with open(os.path.join(exp_dir, "table.csv")) as f:
                text = f.read()
            self.assertEqual(man["table_sha256"], ids.sha256_hex(text))
            self.assertNotIn("test_", text)
            self.assertIn("synthetic_not_a_label", text)
            q.close()


if __name__ == "__main__":
    unittest.main()
