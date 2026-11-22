"""Budget supervisor for vast.ai, tested with SIMULATED balances (no network, no instance, no cost).

Covers: heartbeat, preventive pause, reserve guarantee along whole trajectories, per-campaign limit, maximum duration,
API failures (no new training, outage escalation, destroy retried), backup-before-destroy, fallback to STOP, refusal to
destroy an instance that was not created under the authorization, dry-run default, decision log, worker gate and
creation gate."""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAST = os.path.join(ROOT, "scripts", "factory", "vast")
sys.path.insert(0, VAST)
sys.path.insert(0, ROOT)

import budget_supervisor as B  # noqa: E402
from budget_sim import SimWorld, make_supervisor  # noqa: E402
from benchmark_factory.scheduler.gate import gate_state  # noqa: E402


def cfg(**kw):
    """Scenario numbers (20 USD campaign, 24 h) independent of the limits of the current campaign file."""
    c = B.load_cfg()
    c.update(campaign_limit_usd=20.0, max_duration_h=24)
    c.update(kw)
    return c


def drive(sup, w, max_h=60):
    """The supervisor loop of ``Supervisor.run`` on the simulated clock."""
    while sup.st["phase"] not in ("done", "stopped") and w.t < max_h * 3600:
        sup.cycle()
        w.sleep(60 if sup.st["phase"] == "shutting_down" else sup.cfg["poll_interval_s"])
    return sup


def order(w, *names):
    seq = [c[0] for c in w.calls if c[0] in names]
    return seq


class Decide(unittest.TestCase):
    base = dict(available=25.0, dph=0.35, campaign_spent=0.0, next_job_cost=0.1, elapsed_h=0.0, running_jobs=1,
                queue_done=False, api_fail_n=0, api_fail_min=0)

    def d(self, **kw):
        return B.decide({**self.base, **kw}, cfg())

    def test_healthy(self):
        self.assertEqual(self.d()[0], B.OK)

    def test_thresholds_on_balance(self):
        self.assertEqual(self.d(available=5.1)[0], B.OK)                  # just above reserve + margin
        self.assertEqual(self.d(available=5.0)[0], B.PAUSE)               # preventive threshold = 2 + 3
        self.assertEqual(self.d(available=2.2)[0], B.CRITICAL)            # 2.2 - 0.35 x 35/60 = 2.0 -> reserve touched
        self.assertEqual(self.d(available=2.21)[0], B.PAUSE)              # 2.21 - 0.204 > 2.0 but below the margin
        self.assertEqual(self.d(available=2.0)[0], B.CRITICAL)

    def test_pause_becomes_shutdown_when_drained(self):
        self.assertEqual(self.d(available=4.0, running_jobs=0)[0], B.SHUTDOWN)

    def test_campaign_limit_is_independent_of_balance(self):
        self.assertEqual(self.d(available=900.0, campaign_spent=17.1)[0], B.PAUSE)       # 85 % of 20
        self.assertEqual(self.d(available=900.0, campaign_spent=19.9)[0], B.CRITICAL)    # + lookahead >= 20
        self.assertEqual(self.d(available=900.0, campaign_spent=16.0, next_job_cost=4.5)[0], B.PAUSE)
        self.assertEqual(self.d(available=5.5, next_job_cost=3.6)[0], B.PAUSE)   # one more job would reach the reserve

    def test_duration(self):
        self.assertEqual(self.d(elapsed_h=21.7)[0], B.PAUSE)
        self.assertEqual(self.d(elapsed_h=23.5)[0], B.CRITICAL)

    def test_api_failure_never_ok(self):
        self.assertEqual(self.d(available=None, api_fail_n=1, api_fail_min=5)[0], B.PAUSE)
        self.assertEqual(self.d(available=None, api_fail_n=9, api_fail_min=31)[0], B.CRITICAL)

    def test_queue_complete(self):
        self.assertEqual(self.d(queue_done=True)[0], B.SHUTDOWN)

    def test_every_decision_has_reasons(self):
        for kw in ({}, {"available": 4.0}, {"available": 1.0}, {"available": None, "api_fail_n": 1, "api_fail_min": 1}):
            self.assertTrue(self.d(**kw)[1])


class Cycles(unittest.TestCase):
    def setUp(self):
        self._out, sys.stdout = sys.stdout, open(os.devnull, "w")

    def tearDown(self):
        sys.stdout.close()
        sys.stdout = self._out

    def sup(self, w, **kw):
        return make_supervisor(cfg(**{k: v for k, v in kw.items() if k not in ("execute", "state_dir", "verify")}), w,
                               execute=kw.get("execute", True), state_dir=kw.get("state_dir"), verify=kw.get("verify"))

    def test_ok_refreshes_heartbeat_only(self):
        w = SimWorld(25, 0.35, 300)
        s = self.sup(w)
        self.assertEqual(s.cycle(), B.OK)
        self.assertEqual((w.heartbeats, w.calls), (1, []))

    def test_preventive_pause_stops_new_jobs_keeps_instance(self):
        w = SimWorld(4.9, 0.35, 300)
        w.running = 1
        s = self.sup(w)
        self.assertEqual(s.cycle(), B.PAUSE)
        self.assertIn("STOP_NEW", w.flags)
        self.assertEqual((w.heartbeats, [c[0] for c in w.calls if c[0] in ("destroy", "stop")]), (0, []))
        self.assertEqual(s.st["phase"], "paused")

    def test_reserve_holds_along_trajectories(self):
        for bal, dph, poll in ((25, 0.35, 300), (12, 1.0, 300), (7, 1.5, 600), (30, 3.0, 300), (4.0, 0.5, 300)):
            with self.subTest(balance=bal, dph=dph):
                w = SimWorld(bal, dph, poll, jobs=10_000)
                s = self.sup(w, poll_interval_s=poll, critical_lookahead_min=poll / 60 + 30, campaign_limit_usd=10_000, max_duration_h=1000)
                drive(s, w)
                self.assertEqual(s.st["phase"], "done", w.calls)
                self.assertGreaterEqual(w.min_balance, 2.0, f"balance fell to {w.min_balance:.3f}")
                self.assertEqual(order(w, "STOP_NEW", "manifest", "pull", "destroy")[-3:], ["manifest", "pull", "destroy"])

    def test_destroy_only_after_stop_new_and_verified_backup(self):
        w = SimWorld(2.5, 0.35, 300)
        s = self.sup(w)
        drive(s, w)
        seq = order(w, "STOP_NEW", "manifest", "pull", "destroy")
        self.assertEqual(seq[0], "STOP_NEW")
        self.assertLess(seq.index("pull"), seq.index("destroy"))
        self.assertTrue(s.st["backup_verified"])
        self.assertGreaterEqual(w.calls[-1][2], 2.0)

    def test_campaign_limit_20_usd(self):
        w = SimWorld(500, 1.0, 300, jobs=10_000)
        s = self.sup(w)
        drive(s, w)
        log = [json.loads(x) for x in open(s.log_path)]
        first = next(r["decision"] for r in log if r["decision"] != "OK")
        self.assertIn(first, ("PAUSE", "SHUTDOWN"))                                 # preventive threshold acts first
        spent = w.start_balance - w.balance
        self.assertLessEqual(spent, 20.0)
        self.assertGreater(spent, 15.0)
        self.assertEqual(s.st["phase"], "done")

    def test_max_duration(self):
        w = SimWorld(500, 0.1, 300, jobs=10_000)
        s = self.sup(w)
        drive(s, w)
        self.assertEqual(s.st["phase"], "done")
        self.assertLessEqual(w.calls[-1][1], 24 * 3600)

    def test_api_down_no_new_training_then_outage_backup_then_retry_destroy(self):
        w = SimWorld(25, 0.35, 300, jobs=10_000, api_down=lambda h: 2.0 <= h < 5.0)      # API out from 2 h to 5 h
        s = self.sup(w)
        while w.t < 2.0 * 3600 - 1:
            s.cycle(); w.sleep(300)
        hb_at_outage = w.heartbeats
        self.assertGreater(hb_at_outage, 0)                                               # heartbeat while the API answers
        self.assertNotIn("STOP_NEW", w.flags)
        for _ in range(4):
            s.cycle(); w.sleep(300)
        self.assertEqual(w.heartbeats, hb_at_outage)                                      # none while the API fails
        self.assertIn("STOP_NEW", w.flags)                                                # explicit after 3 failures
        drive(s, w, max_h=8)
        names = order(w, "manifest", "pull", "destroy")
        self.assertIn("pull", names)                                                      # backup over SSH during the outage
        self.assertEqual(s.st["phase"], "done")                                           # destroy retried after recovery
        self.assertGreaterEqual(w.calls[-1][1], 5.0 * 3600)

    def test_invalid_balance_is_an_api_failure(self):
        for bad in (float("nan"), -3.0, "x"):
            w = SimWorld(25, 0.35, 300)
            w.available_usd = lambda bad=bad: bad
            s = self.sup(w)
            self.assertEqual(s.cycle(), B.PAUSE)
            self.assertEqual(w.heartbeats, 0)

    def test_backup_failure_never_destroys(self):
        w = SimWorld(2.5, 0.35, 300, backup_ok=False)
        s = self.sup(w)
        drive(s, w, max_h=3)
        self.assertEqual(s.st["phase"], "stopped")
        self.assertEqual(order(w, "destroy"), [])
        self.assertEqual(order(w, "stop"), ["stop"])

    def test_unauthorized_instance_is_not_destroyed(self):
        d = tempfile.mkdtemp()
        w = SimWorld(2.5, 0.35, 300)
        s = self.sup(w, state_dir=d)
        os.remove(os.path.join(d, "instance_7.json"))                                       # not created by vast_ctl
        drive(s, w, max_h=3)
        self.assertFalse(any(c[0] == "destroy" for c in w.calls))
        self.assertTrue(any(c[0] == "stop" for c in w.calls))

    def test_dry_run_changes_nothing(self):
        w = SimWorld(2.2, 0.35, 300)
        s = self.sup(w, execute=False)
        s.cycle()
        self.assertEqual((w.calls, w.heartbeats, w.alive), ([], 0, True))
        rec = json.loads(open(s.log_path).read().splitlines()[-1])
        self.assertEqual(rec["decision"], B.CRITICAL)
        self.assertIn("dry-run", json.dumps(rec["actions"]))

    def test_instance_gone_ends_supervision(self):
        w = SimWorld(25, 0.35, 300)
        w.alive = False
        s = self.sup(w)
        self.assertEqual(s.cycle(), "done")

    def test_log_records_every_cycle_without_secrets(self):
        w = SimWorld(8, 0.35, 300, jobs=500)
        s = self.sup(w)
        n = 0
        while s.st["phase"] not in ("done", "stopped") and n < 200:
            s.cycle(); w.sleep(60 if s.st["phase"] == "shutting_down" else 300); n += 1
        lines = open(s.log_path).read().splitlines()
        self.assertEqual(len(lines), n)
        for ln in lines:
            r = json.loads(ln)
            self.assertTrue(all(k in r for k in ("decision", "reasons", "observations", "actions", "ts")))
            self.assertNotRegex(ln.lower(), r"bearer|api_key|authorization|password")
        self.assertTrue(json.load(open(s.state_path)))

    def test_restart_resumes_state(self):
        d = tempfile.mkdtemp()
        w = SimWorld(2.5, 0.35, 300, backup_ok=False)
        s = self.sup(w, state_dir=d)
        s.cycle()
        s2 = self.sup(w, state_dir=d)
        self.assertEqual(s2.st["backup_attempts"], 1)


class Support(unittest.TestCase):
    def test_gate(self):
        d = tempfile.mkdtemp()
        self.assertEqual(gate_state(d, env={})[0], "open")
        env = {"NSS_REQUIRE_SUPERVISOR": "1", "NSS_SUPERVISOR_TTL_S": "100"}
        self.assertEqual(gate_state(d, env=env)[0], "wait")                  # no heartbeat: budget unverified
        ok = os.path.join(d, "SUPERVISOR_OK")
        open(ok, "w").close()
        self.assertEqual(gate_state(d, env=env)[0], "open")
        os.utime(ok, (time.time() - 500, time.time() - 500))
        self.assertEqual(gate_state(d, env=env)[0], "wait")                  # stale heartbeat (API/supervisor down)
        open(os.path.join(d, "STOP_NEW"), "w").close()
        self.assertEqual(gate_state(d, env=env)[0], "stop")

    def test_worker_claims_nothing_when_stopped(self):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "queue"))
        open(os.path.join(d, "STOP_NEW"), "w").close()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", "x", "--base", d,
                            "--max-jobs", "5"], capture_output=True, text=True, timeout=120, cwd=ROOT)
        self.assertIn("gate: stop", r.stdout)
        self.assertNotIn("Traceback", r.stderr)

    def test_creation_gate(self):
        c = cfg()
        self.assertTrue(B.check_can_create(25.0, 12.0, c)[0])
        self.assertFalse(B.check_can_create(25.0, 21.0, c)[0])               # above the campaign limit
        self.assertFalse(B.check_can_create(7.0, 3.0, c)[0])                 # would leave < reserve + margin
        self.assertFalse(B.check_can_create(None, 1.0, c)[0])

    def test_config(self):
        c = B.load_cfg()
        self.assertEqual(c["reserve_usd"], 2.0)                                 # never below the 2 USD reserve
        self.assertLessEqual(c["campaign_limit_usd"], 20.0)                     # N3 campaign: 5 USD (authorization caps it too)
        self.assertLessEqual(c["max_duration_h"], 24)
        with self.assertRaises(ValueError):
            cfg_bad = dict(c, critical_lookahead_min=5)
            f = tempfile.mktemp(suffix=".yaml")
            import yaml
            yaml.safe_dump(cfg_bad, open(f, "w"))
            B.load_cfg(f)

    def test_pending_estimate_and_queue_progress(self):
        import sqlite3
        from benchmark_factory.scheduler.queue import Queue
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "instance_7", "queue"))
        qp = os.path.join(d, "instance_7", "queue", cfg()["campaign"] + ".sqlite")
        q = Queue(qp)
        for i, (st, dur) in enumerate((("completed", 1800), ("completed", 5400), ("queued", None), ("queued", None), ("running", None))):
            q.db.execute("INSERT INTO jobs(job_id,campaign,status,attempt,max_attempts,priority,job_json,job_hash,created_at,updated_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?)", (f"j{i}", cfg()["campaign"], st, 1, 3, 0, "{}", "h", 0, 0))
            if dur:
                q.db.execute("INSERT INTO events(job_id,ts,to_status,attempt) VALUES (?,?,?,?)", (f"j{i}", 100, "running", 1))
                q.db.execute("INSERT INTO events(job_id,ts,to_status,attempt) VALUES (?,?,?,?)", (f"j{i}", 100 + dur, "completed", 1))
        q.close()
        w = SimWorld(25, 0.4, 300)
        s = make_supervisor(cfg(), w, state_dir=d)
        s.progress_fn = None
        counts, mean_h = s.progress()
        self.assertEqual(counts, {"completed": 2, "queued": 2, "running": 1})
        self.assertAlmostEqual(mean_h, 1.0)                                  # (0.5 h + 1.5 h) / 2
        self.assertAlmostEqual(B.pending_estimate(counts, mean_h, 0.4, cfg()), 2.5 * 1.0 * 0.4 * 1.15)


if __name__ == "__main__":
    unittest.main()
