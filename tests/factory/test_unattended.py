"""Unattended execution (Mac off), simulated locally: external store, instance guardian, deadline/spend plan, recovery.
Nothing here touches vast.ai or B2: the bucket is a directory and every clock/API is injected."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory", "vast"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

import budget_supervisor as B  # noqa: E402
import external_store as X  # noqa: E402
import instance_watchdog as W  # noqa: E402
import vast_recover as R  # noqa: E402


def make_tree(base, jobs=3, pending=1, campaign="c1"):
    """A data/factory tree: `jobs` jobs of which `pending` are queued, results for the completed ones, checkpoints for all."""
    for d in ("results", "queue", "probes", "checkpoints"):
        os.makedirs(os.path.join(base, d), exist_ok=True)
    db = sqlite3.connect(os.path.join(base, "queue", f"{campaign}.sqlite"))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, status TEXT)")
    for i in range(jobs):
        jid = f"job{i}"
        done = i < jobs - pending
        db.execute("INSERT INTO jobs VALUES (?,?)", (jid, "completed" if done else "queued"))
        if done:
            os.makedirs(os.path.join(base, "results", jid, "1"), exist_ok=True)      # real layout: results/<job_id>/<attempt>/result.json
            json.dump({"job_id": jid, "metrics": {"val_accuracy": 80 + i}}, open(os.path.join(base, "results", jid, "1", "result.json"), "w"))
        os.makedirs(os.path.join(base, "checkpoints", jid), exist_ok=True)
        open(os.path.join(base, "checkpoints", jid, "last.pt"), "wb").write(os.urandom(64))
        open(os.path.join(base, "checkpoints", jid, "best.pt"), "wb").write(os.urandom(64))
    db.commit(); db.close()
    json.dump({"x": 1}, open(os.path.join(base, "probes", "p.json"), "w"))
    json.dump({"torch": "x"}, open(os.path.join(base, "PREFLIGHT.json"), "w"))


class Store(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.bucket = os.path.join(self.d, "bucket"); self.base = os.path.join(self.d, "factory")
        make_tree(self.base)
        self.store = X.DirStore(self.bucket)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_push_selects_deliverables_and_only_unfinished_checkpoints(self):
        r = X.push(self.base, self.store, "c1/inst", state_path=os.path.join(self.d, "st.json"))
        self.assertTrue(r["ok"], r)
        keys = {os.path.relpath(k, "c1/inst") for k in self.store.list("c1/inst")}
        self.assertIn("results/job0/1/result.json", keys)
        self.assertIn("queue/c1.sqlite", keys)
        self.assertIn("probes/p.json", keys)
        self.assertIn(X.MANIFEST_KEY, keys)
        self.assertIn("checkpoints/job2/last.pt", keys)             # job2 has no result: needed to resume elsewhere
        self.assertNotIn("checkpoints/job0/last.pt", keys)          # finished: a convenience, not a deliverable
        self.assertFalse(any(k.endswith("best.pt") for k in keys))

    def test_incremental_skips_unchanged_and_uploads_new(self):
        st = os.path.join(self.d, "st.json")
        r1 = X.push(self.base, self.store, "c1/inst", state_path=st)
        r2 = X.push(self.base, self.store, "c1/inst", state_path=st)
        self.assertEqual((r2["uploaded"], r2["skipped"]), (0, r1["n_files"]))
        os.makedirs(os.path.join(self.base, "results", "new", "1"), exist_ok=True)
        json.dump({"job_id": "new"}, open(os.path.join(self.base, "results", "new", "1", "result.json"), "w"))
        r3 = X.push(self.base, self.store, "c1/inst", state_path=st)
        self.assertEqual(r3["uploaded"], 1)

    def test_queue_snapshot_is_a_consistent_sqlite_copy_of_a_live_wal_db(self):
        writer = sqlite3.connect(os.path.join(self.base, "queue", "c1.sqlite"))
        writer.execute("UPDATE jobs SET status='running' WHERE job_id='job2'")      # uncommitted / WAL activity
        X.push(self.base, self.store, "c1/inst")
        db = sqlite3.connect(os.path.join(self.bucket, "c1/inst/queue/c1.sqlite"))
        self.assertEqual(db.execute("SELECT status FROM jobs WHERE job_id='job2'").fetchone()[0], "queued")   # committed state only
        db.close(); writer.rollback(); writer.close()

    def test_server_side_corruption_is_detected_at_push(self):
        class Bad(X.DirStore):
            def put(self, local, key):
                super().put(local, key)
                return "0" * 40
        r = X.push(self.base, Bad(self.bucket), "c1/inst")
        self.assertFalse(r["ok"])
        self.assertTrue(r["failed"])

    def test_pull_verifies_and_detects_tampering_and_missing_manifest(self):
        X.push(self.base, self.store, "c1/inst")
        dest = os.path.join(self.d, "back")
        ok, msg, man = X.pull(self.store, "c1/inst", dest)
        self.assertTrue(ok, msg)
        open(os.path.join(dest, "results", "job0", "1", "result.json"), "a").write(" ")
        ok2, msg2, _ = X.pull(X.DirStore(os.path.join(self.d, "other")), "c1/inst", os.path.join(self.d, "back2"))
        self.assertFalse(ok2)                                         # nothing stored: no manifest
        # tamper a stored object in the bucket itself, then pull: sha256 mismatch
        with open(os.path.join(self.bucket, "c1/inst/results/job0/1/result.json"), "a") as f:
            f.write(" ")
        ok3, msg3, _ = X.pull(self.store, "c1/inst", os.path.join(self.d, "back3"))
        self.assertFalse(ok3)
        self.assertIn("1 missing/different", msg3)

    def test_pull_can_skip_prefixes_and_resumes_without_downloading_again(self):
        X.push(self.base, self.store, "c1/inst")
        calls = []

        class Counting(X.DirStore):
            def get(self, key, local):
                calls.append(key)
                return super().get(key, local)

        st = Counting(self.bucket)
        dest = os.path.join(self.d, "skip")
        ok, msg, man = X.pull(st, "c1/inst", dest, skip=("results/",))
        self.assertTrue(ok, msg)
        self.assertIn("NOT downloaded", msg)
        self.assertFalse(os.path.exists(os.path.join(dest, "results")))     # skipped files are not there...
        self.assertTrue(all("/results/" not in k for k in calls))            # ...and were not requested
        calls.clear()
        ok2, msg2, _ = X.pull(st, "c1/inst", dest)                            # now everything: only the missing part is fetched
        self.assertTrue(ok2, msg2)
        self.assertTrue(calls and all("/results/" in k or k.endswith("EXTERNAL_MANIFEST.json") for k in calls))
        calls.clear()
        ok3, _, _ = X.pull(st, "c1/inst", dest)                               # complete and verified: only the manifest again
        self.assertTrue(ok3)
        self.assertEqual([k for k in calls if not k.endswith("EXTERNAL_MANIFEST.json")], [])

    def test_push_without_checkpoints_and_pull_ignores_stale_objects(self):
        X.push(self.base, self.store, "c1/inst")                              # an earlier push stored job2's checkpoint
        stale = os.path.join(self.bucket, "c1/inst/checkpoints/job2/last.pt")
        self.assertTrue(os.path.isfile(stale))
        r = X.push(self.base, self.store, "c1/inst", checkpoints=False)
        self.assertTrue(r["ok"])
        man = json.load(open(os.path.join(self.bucket, "c1/inst/EXTERNAL_MANIFEST.json")))
        self.assertFalse(any(k.startswith("checkpoints/") for k in man["files"]))
        dest = os.path.join(self.d, "nostale")
        ok, msg, _ = X.pull(self.store, "c1/inst", dest)
        self.assertTrue(ok, msg)
        self.assertFalse(os.path.exists(os.path.join(dest, "checkpoints")))   # the stale object was not downloaded

    def test_incomplete_push_is_flagged_in_the_manifest(self):
        class Flaky(X.DirStore):
            def put(self, local, key):
                if key.endswith("p.json"):
                    raise X.StoreError("network down")
                return super().put(local, key)
        r = X.push(self.base, Flaky(self.bucket), "c1/inst")
        self.assertFalse(r["ok"])
        ok, msg, _ = X.pull(X.DirStore(self.bucket), "c1/inst", os.path.join(self.d, "b"))
        self.assertFalse(ok)
        self.assertIn("INCOMPLETE", msg)

    def test_b2_store_never_puts_the_secret_in_argv(self):
        s = X.B2Store({"B2_KEY_ID": "kid", "B2_APP_KEY": "SECRET", "B2_BUCKET": "bk"}, cli="/bin/echo")
        seen = {}
        orig = subprocess.run

        def spy(args, **kw):
            seen["argv"] = args
            seen["env"] = kw.get("env", {})
            return subprocess.CompletedProcess(args, 0, stdout='{"contentSha1": "abc"}', stderr="")
        X.subprocess.run = spy
        try:
            self.assertEqual(s.put(os.path.join(self.base, "PREFLIGHT.json"), "k"), "abc")
        finally:
            X.subprocess.run = orig
        self.assertNotIn("SECRET", " ".join(seen["argv"]))
        self.assertEqual(seen["env"]["B2_APPLICATION_KEY"], "SECRET")


CFG = {"t_end": 1_000_000.0, "start_ts": 1_000_000.0 - 6 * 3600, "dph": 0.43, "spend_cap_usd": 5.0, "shutdown_budget_min": 25,
       "idle_stop_min": 15, "campaign": "c1", "backup_interval_min": 15, "grace_s": 60, "release": "destroy",
       "push_attempts": 2, "release_attempts": 3, "store": {"dir": "x", "prefix": "c1/inst"}}


class Decide(unittest.TestCase):
    def test_run_while_limits_hold(self):
        cfg = dict(CFG, start_ts=1_000_000.0 - 3600)
        self.assertEqual(W.decide(1_000_000.0 - 3 * 3600, cfg, {"remaining": 5, "worker_alive": True})[0], "RUN")

    def test_deadline_includes_shutdown_budget(self):
        self.assertEqual(W.decide(CFG["t_end"] - 26 * 60, dict(CFG, spend_cap_usd=99), {"remaining": 5, "worker_alive": True})[0], "RUN")
        self.assertEqual(W.decide(CFG["t_end"] - 24 * 60, dict(CFG, spend_cap_usd=99), {"remaining": 5, "worker_alive": True})[0], "SHUTDOWN")

    def test_spend_cap_with_shutdown_cost(self):
        cfg = dict(CFG, start_ts=1000.0, t_end=1000.0 + 100 * 3600, spend_cap_usd=1.0)
        now = 1000.0 + 3600 * 1.0            # 0.43 USD spent, +0.18 shutdown: still ok
        self.assertEqual(W.decide(now, cfg, {"remaining": 1, "worker_alive": True})[0], "RUN")
        now = 1000.0 + 3600 * 1.5            # 0.645 + 0.18 = 0.825 -> ok ; 2.0 h -> 0.86+0.18 > 1
        self.assertEqual(W.decide(1000.0 + 3600 * 2.0, cfg, {"remaining": 1, "worker_alive": True})[0], "SHUTDOWN")

    def test_idle_worker_is_bounded(self):
        cfg = dict(CFG, t_end=1e12, spend_cap_usd=1e9)
        self.assertEqual(W.decide(5000, cfg, {"remaining": 3, "worker_alive": False, "idle_since": 5000 - 14 * 60})[0], "RUN")
        self.assertEqual(W.decide(5000, cfg, {"remaining": 3, "worker_alive": False, "idle_since": 5000 - 16 * 60})[0], "SHUTDOWN")

    def test_waits_for_remote_run_to_finish_before_final_push(self):
        cfg = dict(CFG, t_end=1e12, spend_cap_usd=1e9, start_ts=0)
        self.assertEqual(W.decide(10, cfg, {"remaining": 0, "worker_alive": False, "remote_run_done": False})[0], "RUN")
        self.assertEqual(W.decide(10, cfg, {"remaining": 0, "worker_alive": False, "remote_run_done": True})[0], "SHUTDOWN")

    def test_restarted_instance_past_deadline_shuts_down_at_once(self):
        self.assertEqual(W.decide(CFG["t_end"] + 3600, CFG, {"remaining": 9, "worker_alive": False})[0], "SHUTDOWN")

    def test_release_plan(self):
        self.assertEqual(W.release_plan(True, CFG), "destroy")
        self.assertEqual(W.release_plan(False, CFG), "stop")
        self.assertEqual(W.release_plan(True, dict(CFG, release="stop")), "stop")
        self.assertEqual(W.release_plan(True, dict(CFG, release="none")), "none")


class FakeMachine(W.Machine):
    def __init__(self, base, cfg, bucket, clock):
        super().__init__(base, cfg)
        self.bucket, self.clock, self.workers, self.releases, self.events = bucket, clock, [1], [], []
        self.push_ok, self.release_ok = True, True

    def worker_pids(self):
        return list(self.workers)

    def kill_workers(self):
        self.events.append("kill"); self.workers = []

    def push(self):
        self.events.append("push")
        if not self.push_ok:
            raise X.StoreError("b2 down")
        return X.push(self.base, X.DirStore(self.bucket), self.cfg["store"]["prefix"], state_path=self.p("st.json"))

    def release(self, how):
        self.releases.append(how); self.events.append("release:" + how)
        return (True, "ok") if self.release_ok else (False, "HTTP 401")

    def touch(self, name):
        self.events.append("touch:" + name); super().touch(name)

    def remove(self, name):
        self.events.append("rm:" + name); super().remove(name)


class Guardian(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.base = os.path.join(self.d, "f"); self.bucket = os.path.join(self.d, "b")
        make_tree(self.base)
        self.t = [CFG["t_end"] - 4 * 3600]
        self.cfg = dict(CFG, spend_cap_usd=99, store={"dir": self.bucket, "prefix": "c1/inst"})

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def wd(self):
        m = FakeMachine(self.base, self.cfg, self.bucket, lambda: self.t[0])

        def sleep(s):
            self.t[0] += s
        return W.Watchdog(self.cfg, m, clock=lambda: self.t[0], sleep=sleep), m

    def test_renews_gate_file_by_itself_and_pushes_periodically(self):
        wd, m = self.wd()
        for _ in range(40):
            self.assertEqual(wd.cycle(), "RUN"); self.t[0] += 60
        self.assertTrue(os.path.exists(os.path.join(self.base, "SUPERVISOR_OK")))
        self.assertGreaterEqual(m.events.count("push"), 2)           # every 15 min over 40 min

    def test_deadline_shutdown_sequence_and_destroy_after_verified_push(self):
        self.t[0] = self.cfg["t_end"] - 20 * 60
        wd, m = self.wd()
        self.assertEqual(wd.cycle(), "SHUTDOWN")
        ev = m.events
        self.assertLess(ev.index("touch:STOP_NEW"), ev.index("push"))
        self.assertLess(ev.index("rm:SUPERVISOR_OK"), ev.index("push"))
        self.assertEqual(m.releases, ["destroy"])
        self.assertLess(ev.index("push"), ev.index("release:destroy"))   # never released before the push
        done = json.load(open(os.path.join(self.base, "WATCHDOG_DONE.json")))
        self.assertTrue(done["verified_backup"])
        ok, _, _ = X.pull(X.DirStore(self.bucket), "c1/inst", os.path.join(self.d, "back"))
        self.assertTrue(ok)
        self.assertIn("kill", ev)                                        # worker still alive after grace -> terminated

    def test_unverified_backup_stops_instead_of_destroying(self):
        self.t[0] = self.cfg["t_end"] - 20 * 60
        wd, m = self.wd(); m.push_ok = False
        wd.cycle()
        self.assertEqual(m.releases, ["stop"])
        self.assertFalse(json.load(open(os.path.join(self.base, "WATCHDOG_DONE.json")))["verified_backup"])

    def test_release_failure_is_retried_then_logged(self):
        self.t[0] = self.cfg["t_end"] - 20 * 60
        wd, m = self.wd(); m.release_ok = False
        wd.cycle()
        self.assertEqual(len(m.releases), 3)
        log = [json.loads(l) for l in open(os.path.join(self.base, "watchdog.jsonl"))]
        self.assertIn("RELEASE_FAILED", [e["event"] for e in log])

    def test_end_of_queue_waits_for_flag_then_finishes(self):
        db = sqlite3.connect(os.path.join(self.base, "queue", "c1.sqlite")); db.execute("UPDATE jobs SET status='completed'"); db.commit(); db.close()
        wd, m = self.wd(); m.workers = []
        self.assertEqual(wd.cycle(), "RUN")                          # remote_run.sh still doing probe + manifest
        open(os.path.join(self.base, "QUEUE_DONE"), "w").close()
        self.assertEqual(wd.cycle(), "SHUTDOWN")
        self.assertEqual(m.releases, ["destroy"])

    def test_no_worker_ever_started_is_bounded_by_idle_stop(self):
        wd, m = self.wd(); m.workers = []
        acts = []
        for _ in range(20):
            acts.append(wd.cycle()); self.t[0] += 60
            if acts[-1] == "SHUTDOWN":
                break
        self.assertEqual(acts[-1], "SHUTDOWN")
        self.assertGreaterEqual(len(acts), 15)


class SetupAndHang(unittest.TestCase):
    """Guardian started before the installation, and a job that stops making progress (both off unless configured)."""
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.base = os.path.join(self.d, "f")
        os.makedirs(os.path.join(self.base, "queue"))
        self.db = os.path.join(self.base, "queue", "c1.sqlite")
        db = sqlite3.connect(self.db); db.execute("CREATE TABLE jobs (job_id TEXT, status TEXT, heartbeat_at REAL)"); db.commit(); db.close()
        self.t = [CFG["t_end"] - 4 * 3600]

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def wd(self, workers, **cfg):
        cfg = dict(CFG, spend_cap_usd=99, store={"dir": os.path.join(self.d, "b"), "prefix": "c1/i"}, **cfg)
        m = FakeMachine(self.base, cfg, cfg["store"]["dir"], lambda: self.t[0]); m.workers = workers
        def sleep(s):                                              # the grace loop of a shutdown needs the clock to move
            self.t[0] += s
        return W.Watchdog(cfg, m, clock=lambda: self.t[0], sleep=sleep), m

    def minutes(self, wd, n):
        for i in range(n):
            if wd.cycle() == "SHUTDOWN":
                return i
            self.t[0] += 60
        return None

    def row(self, beat):
        db = sqlite3.connect(self.db); db.execute("DELETE FROM jobs"); db.execute("INSERT INTO jobs VALUES ('j','running',?)", (beat,))
        db.commit(); db.close()

    def test_setup_has_its_own_limit_and_the_idle_clock_starts_after_it(self):
        marker = os.path.join(self.base, "SETUP_IN_PROGRESS")
        open(marker, "w").close()
        wd, _ = self.wd([], setup_stop_min=30)
        self.assertIsNone(self.minutes(wd, 25))                    # longer than idle_stop_min: still installing
        os.remove(marker)
        self.assertIsNone(self.minutes(wd, 10))                    # the idle limit counts from here, not from the start
        wd, _ = self.wd([], setup_stop_min=30)
        open(marker, "w").close()
        self.assertEqual(self.minutes(wd, 60), 30)

    def test_hung_job_shuts_down_only_when_configured(self):
        self.row(self.t[0])
        wd, _ = self.wd([1])
        self.assertIsNone(self.minutes(wd, 40))                    # default: no hang limit
        self.row(self.t[0])
        wd, m = self.wd([1], hang_min=15)
        self.assertEqual(self.minutes(wd, 60), 15)
        self.assertIn("release:destroy", m.events)

    def test_progress_and_old_rows_of_a_resumed_queue_do_not_trigger(self):
        wd, _ = self.wd([1], hang_min=15)
        for _ in range(40):
            self.row(self.t[0] - 30)
            self.assertEqual(wd.cycle(), "RUN"); self.t[0] += 60
        self.row(self.t[0] - 86400)                                # heartbeat left by another machine
        wd, _ = self.wd([1], hang_min=15)
        self.assertEqual(self.minutes(wd, 60), 15)

    def test_plan_passes_the_new_limits_only_when_present(self):
        self.assertNotIn("hang_min", B.watchdog_plan(24.4, 0.43, Plan.CFG, 0.0))
        p = B.watchdog_plan(24.4, 0.43, dict(Plan.CFG, hang_min=15, setup_stop_min=30), 0.0)
        self.assertEqual((p["hang_min"], p["setup_stop_min"]), (15, 30))

    def test_stale_wal_files_are_set_aside_before_reading_the_recovered_queue(self):
        base = os.path.join(self.d, "g"); make_tree(base, jobs=2, pending=0)
        bucket, dest = os.path.join(self.d, "b2"), os.path.join(self.d, "rec")
        X.push(base, X.DirStore(bucket), "c1/instance_3")
        os.makedirs(os.path.join(dest, "queue"))
        for suffix in ("-wal", "-shm"):
            open(os.path.join(dest, "queue", "c1.sqlite" + suffix), "wb").write(os.urandom(4096))
        rep = R.recover("c1", "3", X.DirStore(bucket), dest, "/nonexistent/vastai")
        self.assertEqual(rep["verdict"], "RECOVERED")
        self.assertEqual(sorted(os.listdir(os.path.join(dest, "stale_wal"))), ["c1.sqlite-shm", "c1.sqlite-wal"])


class Plan(unittest.TestCase):
    CFG = {"reserve_usd": 2.0, "preventive_margin_usd": 3.0, "campaign_limit_usd": 5.0, "max_duration_h": 6, "shutdown_budget_min": 25,
           "campaign": "c1"}

    def test_each_limit_can_bind(self):
        p = B.watchdog_plan(24.4, 0.43, self.CFG, 0.0)
        self.assertEqual(p["limiting"], "campaign_limit")                 # (5-3)/0.43 = 4.65 h < 6 h
        p = B.watchdog_plan(24.4, 0.43, dict(self.CFG, campaign_limit_usd=50), 0.0)
        self.assertEqual(p["limiting"], "max_duration")
        p = B.watchdog_plan(7.0, 0.43, dict(self.CFG, campaign_limit_usd=50, max_duration_h=99), 0.0)
        self.assertEqual(p["limiting"], "balance")                        # (7-2-3)/0.43 = 4.65 h

    def test_reserve_never_planned_away(self):
        for bal in (5.5, 7.0, 12.0, 24.4, 100.0):
            try:
                p = B.watchdog_plan(bal, 0.43, self.CFG, 0.0)
            except ValueError:
                continue
            spent_at_end = 0.43 * p["hours_planned"]
            self.assertGreaterEqual(bal - spent_at_end, self.CFG["reserve_usd"] + self.CFG["preventive_margin_usd"] - 1e-9)
            self.assertLessEqual(p["spend_cap_usd"], bal - self.CFG["reserve_usd"])
            self.assertLessEqual(p["spend_cap_usd"], self.CFG["campaign_limit_usd"])

    def test_refuses_when_no_budget_for_a_run(self):
        with self.assertRaises(ValueError):
            B.watchdog_plan(5.1, 0.43, self.CFG, 0.0)
        with self.assertRaises(ValueError):
            B.watchdog_plan(24.0, 0.43, self.CFG, 0.0, spent_before_usd=4.9)

    def test_plan_feeds_the_guardian_decision(self):
        p = B.watchdog_plan(24.4, 0.43, self.CFG, 0.0)
        self.assertEqual(W.decide(p["t_end"] - 3600 * 0.3, dict(p, spend_cap_usd=99), {"remaining": 5, "worker_alive": True})[0], "SHUTDOWN")
        self.assertEqual(W.decide(10, p, {"remaining": 5, "worker_alive": True})[0], "RUN")


class Recover(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.bucket = os.path.join(self.d, "b")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_recovered_partial_failed(self):
        base = os.path.join(self.d, "f"); make_tree(base, jobs=3, pending=0)
        X.push(base, X.DirStore(self.bucket), "c1/instance_9")
        rep = R.recover("c1", "9", X.DirStore(self.bucket), os.path.join(self.d, "rec"), "/nonexistent/vastai")
        self.assertEqual(rep["verdict"], "RECOVERED"); self.assertEqual(rep["result_files"], 3)
        self.assertIsNone(rep["instance_exists"])                       # cannot ask vast: never guesses
        base2 = os.path.join(self.d, "f2"); make_tree(base2, jobs=3, pending=1)
        X.push(base2, X.DirStore(self.bucket), "c1/instance_10")
        rep2 = R.recover("c1", "10", X.DirStore(self.bucket), os.path.join(self.d, "rec2"), "/nonexistent/vastai")
        self.assertEqual(rep2["verdict"], "PARTIAL"); self.assertEqual(rep2["queue"]["pending_jobs"], ["job2"])
        rep3 = R.recover("c1", "11", X.DirStore(self.bucket), os.path.join(self.d, "rec3"), "/nonexistent/vastai")
        self.assertEqual(rep3["verdict"], "FAILED")


class EndToEnd(unittest.TestCase):
    """The N3 scenario with the Mac absent: real worker on a toy queue behind the real gate, fed by the real guardian;
    queue finishes; guardian pushes, verifies and releases; the 'Mac' then recovers from the bucket alone."""

    def test_campaign_completes_and_is_recovered_without_any_mac_heartbeat(self):
        from tests.factory.test_vast_rehearsal import Rehearsal
        t = Rehearsal("test_worker_crash_resume_two_workers_and_backup"); t.setUp(); t.q.close()
        base, bucket = t.dir, os.path.join(t.dir, "..", f"bucket_{os.getpid()}")
        try:
            cfg = dict(CFG, t_end=time.time() + 6 * 3600, start_ts=time.time(), spend_cap_usd=99, campaign="rh", poll_s=1,
                       store={"dir": bucket, "prefix": "rh/instance_77"}, grace_s=5, backup_interval_min=0.05)
            env = dict(os.environ, NSS_INSTANCE_ID="e2e", NSS_DPH_USD="0.4", NSS_REQUIRE_SUPERVISOR="1", NSS_GATE_WAIT_MAX_S="120")
            self.assertFalse(os.path.exists(os.path.join(base, "SUPERVISOR_OK")))       # no Mac heartbeat exists
            proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", "rh",
                                     "--base", base, "--provider", "vastai", "--allow-dirty", "--max-jobs", "20"], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

            class M(W.Machine):
                releases = []

                def worker_pids(self):
                    return [proc.pid] if proc.poll() is None else []

                def kill_workers(self):
                    proc.terminate()

                def release(self, how):
                    M.releases.append(how); return True, "ok"
            m = M(base, cfg)
            wd = W.Watchdog(cfg, m)
            th = threading.Thread(target=wd.run, daemon=True); th.start()
            proc.wait(timeout=300)                                                        # worker finished the whole queue
            open(os.path.join(base, "QUEUE_DONE"), "w").close()                           # what remote_run.sh does when it is empty
            th.join(timeout=120)
            self.assertFalse(th.is_alive())
            self.assertEqual(M.releases, ["destroy"])
            rep = R.recover("rh", "77", X.DirStore(bucket), os.path.join(t.dir, "..", f"rec_{os.getpid()}"), "/nonexistent/vastai")
            self.assertEqual(rep["verdict"], "RECOVERED", rep)
            self.assertEqual(rep["queue"]["counts"], {"completed": 3})
        finally:
            shutil.rmtree(bucket, ignore_errors=True); shutil.rmtree(os.path.join(t.dir, "..", f"rec_{os.getpid()}"), ignore_errors=True)
            shutil.rmtree(t.dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
