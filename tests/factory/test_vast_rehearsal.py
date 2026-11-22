"""Rehearsal of the vast.ai pipeline without any network or spending (NSS_vast_deployment.md §6).

- the worker with ``provider: vastai`` on CPU, toy protocol and synthetic data: crash, lease expiry, resume;
- two workers on one queue never run the same eval_id; a failed attempt is not a completed evaluation;
- the attributable cost is written from the instance price;
- backup manifest written on the "instance" and verified on the copy; destroy refused without a verified backup;
- every spending command refuses without the authorization file, --execute and VAST_API_KEY.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAST = os.path.join(ROOT, "scripts", "factory", "vast")
sys.path.insert(0, VAST)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(VAST, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Rehearsal(unittest.TestCase):
    def setUp(self):
        from benchmark_factory.catalog import sampler, store
        from benchmark_factory.datasets import loaders as L
        from benchmark_factory.datasets import splits
        from benchmark_factory.scheduler.queue import Queue
        from benchmark_factory.search_space.nss_v1a import NSSv1a
        from benchmark_factory.trainer import protocol as P
        from benchmark_factory.worker import make_job
        self.dir = tempfile.mkdtemp()
        b = self.dir
        self.paths = {k: os.path.join(b, k) for k in ("catalog", "splits", "queue", "results", "checkpoints")}
        self.paths["protocols"] = os.path.join(ROOT, "benchmark_configs", "factory", "protocols")
        self.paths["data"] = None
        for k in ("catalog", "splits", "queue", "results", "checkpoints"):
            os.makedirs(self.paths[k])
        space = NSSv1a()
        recs = sampler.depth_stratified(space, 1, 5, (3, 16, 16), 4, batch="T")[:3]
        os.makedirs(os.path.join(self.paths["catalog"], "NSS-v1a"))
        store.write_batch(os.path.join(self.paths["catalog"], "NSS-v1a", "T.jsonl"), recs)
        src = L.synthetic_source(n=96, num_classes=4, hw=16, seed=0)
        X, y = src["pool"]
        m = splits.make_manifest(src["dataset_id"], src["dataset_version"], range(64), range(64, 96),
                                 splits.mean_std(X, range(64)), "D", "test", "trainval_pool", y, y, 4)
        splits.save_manifest(self.paths["splits"], m)
        prot = P.load(os.path.join(self.paths["protocols"], "toy_cpu_v1.yaml"))
        self.q = Queue(os.path.join(self.paths["queue"], "rh.sqlite"), lease_s=1)
        self.q.create_campaign("rh", "D", "dry_run")
        for r in recs:
            self.q.enqueue(make_job(r, m, prot, 1, "rh", "D", [16, 16]), prot["status"], synthetic=True)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_worker_crash_resume_two_workers_and_backup(self):
        from benchmark_factory.worker import run_one
        env = {"NSS_INSTANCE_ID": "rehearsal-1", "NSS_DPH_USD": "0.47"}
        with mock.patch.dict(os.environ, env):
            jid, st = run_one(self.q, "w1", self.paths, allow_dirty=True, stop_after_epoch=1, provider="vastai")
            self.assertEqual(st, "running")                      # simulated crash: no result, not completed
            self.assertEqual(self.q.counts("rh").get("completed", 0), 0)
            import time
            time.sleep(1.2)                                      # lease of 1 s expires
            self.assertEqual(self.q.expire_leases(), [jid])     # the crashed job returns to the queue
            done = []
            lock = threading.Lock()

            def worker(name):
                from benchmark_factory.scheduler.queue import Queue
                q = Queue(self.q.path, lease_s=60)
                while True:
                    out = run_one(q, name, self.paths, allow_dirty=True, provider="vastai")
                    if out is None:
                        return
                    with lock:
                        done.append(out)
            ts = [threading.Thread(target=worker, args=(f"w{i}",)) for i in (2, 3)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        ids = [j for j, s in done if s == "completed"]
        self.assertEqual(sorted(ids), sorted(set(ids)))           # no eval_id ran twice
        self.assertEqual(self.q.counts("rh"), {"completed": 3})
        res = []
        for d, _, names in os.walk(self.paths["results"]):
            res += [json.load(open(os.path.join(d, n))) for n in names if n.endswith(".json")]
        self.assertEqual(len(res), 3)
        resumed = [r for r in res if r["job_id"] == jid][0]
        self.assertTrue(resumed["cost"]["resumed"])
        self.assertEqual(resumed["attempt"], 2)
        for r in res:
            self.assertEqual(r["env"]["provider"], "vastai")
            self.assertEqual(r["env"]["instance_id"], "rehearsal-1")
            self.assertAlmostEqual(r["cost"]["attributable_usd"], r["cost"]["wall_s"] / 3600 * 0.47)
        # backup: manifest on the "instance", copy, verify; tampering is detected
        backup = _load("backup")
        man = backup.manifest(self.dir)
        copy = os.path.join(self.dir, "_copy")
        for sub in ("results", "queue"):
            shutil.copytree(os.path.join(self.dir, sub), os.path.join(copy, sub))
        json.dump(man, open(os.path.join(copy, "BACKUP_MANIFEST.json"), "w"))
        ok, msg = backup.verify_manifest(os.path.join(copy, "BACKUP_MANIFEST.json"))
        self.assertTrue(ok, msg)
        f = next(os.path.join(d, n) for d, _, ns in os.walk(os.path.join(copy, "results")) for n in ns)
        open(f, "a").write(" ")
        self.assertFalse(backup.verify_manifest(os.path.join(copy, "BACKUP_MANIFEST.json"))[0])


class RemoteBundle(unittest.TestCase):
    def test_git_archive_bundle_identity(self):
        import subprocess
        from benchmark_factory.worker import git_state
        d = tempfile.mkdtemp()
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            subprocess.run(f"git archive HEAD benchmark_factory | tar -x -C {d}", shell=True, cwd=ROOT, check=True)
            open(os.path.join(d, "CODE_SHA"), "w").write(sha + "\n")
            g = git_state(d)
            self.assertEqual((g["code_sha"], g["code_dirty"], g["code_source"]), (sha, False, "git_archive"))
        finally:
            shutil.rmtree(d)


class SpendingGuards(unittest.TestCase):
    def setUp(self):
        self.v = _load("vast_ctl")
        self.offer = {"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.47, "reliability2": 0.995, "verified": True,
                      "storage_cost": 0.27, "inet_down_cost": 0.01, "inet_up_cost": 0.01}

    def test_unauthorized_authorization_refuses(self):
        """The repository ships authorized: false; the author flips it for a campaign. Whatever the current file says,
        an authorization that is not true refuses every offer."""
        for auth in ({}, {"authorized": False, "allowed_gpus": ["RTX 4090"], "max_hourly_usd": 1.0}):
            with self.assertRaises(self.v.SpendingRefused):
                self.v.check_offer_allowed(self.offer, auth)

    def test_limits_enforced_when_authorized(self):
        auth = {"authorized": True, "allowed_gpus": ["RTX 4090"], "max_hourly_usd": 1.0, "min_reliability": 0.98}
        self.v.check_offer_allowed(self.offer, auth)
        with self.assertRaises(self.v.SpendingRefused):
            self.v.check_offer_allowed({**self.offer, "dph_total": 1.5}, auth)
        with self.assertRaises(self.v.SpendingRefused):
            self.v.check_offer_allowed({**self.offer, "gpu_name": "H100"}, auth)

    def test_create_without_execute_sends_nothing(self):
        a = type("A", (), {"offer": "123", "execute": False})()
        with mock.patch("urllib.request.urlopen") as up:
            self.v.cmd_create(a)
            up.assert_not_called()

    def test_execute_without_key_refuses(self):
        a = type("A", (), {"offer": "123", "execute": True})()
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("urllib.request.urlopen") as up, \
                mock.patch.object(self.v, "KEY_FILE", "/nonexistent/api_key"):
            with self.assertRaises(self.v.SpendingRefused):
                self.v.cmd_create(a)
            up.assert_not_called()

    def test_key_file_permissions(self):
        d = tempfile.mkdtemp()
        try:
            f = os.path.join(d, "api_key")
            open(f, "w").write("abc\n")
            os.chmod(f, 0o644)
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(self.v, "KEY_FILE", f):
                with self.assertRaises(self.v.SpendingRefused):
                    self.v.api_key()
                os.chmod(f, 0o600)
                self.assertEqual(self.v.api_key(), "abc")
        finally:
            shutil.rmtree(d)

    def test_destroy_needs_verified_backup(self):
        a = type("A", (), {"instance": "9", "backup_verified": "/nonexistent.json", "execute": True})()
        with mock.patch("urllib.request.urlopen") as up:
            with self.assertRaises(self.v.SpendingRefused):
                self.v.cmd_destroy(a)
            up.assert_not_called()

    def test_cost_model(self):
        c = self.v.offer_cost(self.offer, hours=10, disk_gb=40, down_gb=1, up_gb=2)
        self.assertAlmostEqual(c["gpu_usd"], 4.7)
        self.assertAlmostEqual(c["storage_usd"], 0.27 * 40 * 10 / 720)
        self.assertAlmostEqual(c["transfer_usd"], 0.03)


if __name__ == "__main__":
    unittest.main()
