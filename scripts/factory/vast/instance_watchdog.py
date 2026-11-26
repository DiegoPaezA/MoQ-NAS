"""Instance-side budget guardian: keeps the campaign inside its limits WITHOUT the Mac.

Runs on the vast.ai instance, detached from any SSH session (started by remote_run.sh with setsid). It is configured once,
at creation time, by data/factory/WATCHDOG.json (written by the Mac: absolute deadline t_end and spend cap derived from the
real balance, the 2 USD reserve and the campaign limit; see budget_supervisor.watchdog_plan). It then
  1. renews data/factory/SUPERVISOR_OK every poll (so the worker gate does not need the Mac) while every limit holds;
  2. pushes results/queue/probes to external storage every backup_interval_min (incremental, verified);
  3. at the deadline / spend cap / end of the queue / idle worker: STOP_NEW, lets the worker finish (grace), terminates it,
     final verified push, WATCHDOG_DONE.json, and releases the instance (destroy if the push is verified, else stop);
  4. is idempotent across restarts: past t_end it goes straight to shutdown, so a restarted instance never resumes billing.
The release credential is the instance-scoped CONTAINER_API_KEY (unverified until the acceptance test A1).

    python instance_watchdog.py run [--config data/factory/WATCHDOG.json]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
API = "https://console.vast.ai/api/v0"


# ------------------------------------------------------------------ pure decision
def decide(now, cfg, obs):
    """obs: remaining (jobs not finished), worker_alive, idle_since (ts when the worker disappeared with jobs left, or None),
    stopped (shutdown already begun); optional setup_since (ts since the installation runs without a worker) and stalled_since
    (ts of the last progress of the running job while the worker lives). Returns (action, reason): RUN | SHUTDOWN. Never raises."""
    if obs.get("stopped"):
        return "SHUTDOWN", "already shutting down"
    guard = float(cfg.get("shutdown_budget_min", 25)) * 60
    if now >= float(cfg["t_end"]) - guard:
        return "SHUTDOWN", f"deadline: {int(float(cfg['t_end']) - now)} s to t_end (shutdown budget {int(guard)} s)"
    spend = float(cfg["dph"]) * (now - float(cfg["start_ts"])) / 3600 + float(cfg.get("spent_before_usd", 0))
    cap = float(cfg["spend_cap_usd"])
    if spend + float(cfg["dph"]) * guard / 3600 >= cap:
        return "SHUTDOWN", f"spend: estimated {spend:.2f} USD + shutdown {float(cfg['dph']) * guard / 3600:.2f} >= cap {cap:.2f}"
    if obs.get("remote_run_done") and not obs.get("worker_alive"):
        return "SHUTDOWN", "remote_run.sh finished (QUEUE_DONE or QUEUE_INCOMPLETE)"   # waits for the probe + manifest
    idle = obs.get("idle_since")
    if idle is not None and now - idle >= float(cfg.get("idle_stop_min", 15)) * 60:
        return "SHUTDOWN", f"worker absent for {int((now - idle) / 60)} min with {obs.get('remaining')} jobs left"
    setup = obs.get("setup_since")
    if setup is not None and now - setup >= float(cfg.get("setup_stop_min", cfg.get("idle_stop_min", 15))) * 60:
        return "SHUTDOWN", f"setup not finished after {int((now - setup) / 60)} min"
    stalled, hang = obs.get("stalled_since"), cfg.get("hang_min")
    if hang and stalled is not None and now - stalled >= float(hang) * 60:
        return "SHUTDOWN", f"job hung: no progress for {int((now - stalled) / 60)} min with the worker alive"
    return "RUN", "limits hold"


def release_plan(verified, cfg):
    """destroy only after a verified push; otherwise stop (keeps the disk, GPU billing ends)."""
    mode = cfg.get("release", "destroy")
    if mode == "none":
        return "none"
    return "destroy" if verified and mode == "destroy" else "stop"


# ------------------------------------------------------------------ actions on the machine
class Machine:
    """Everything with side effects, replaceable in tests."""

    def __init__(self, base, cfg):
        self.base, self.cfg = base, cfg

    def p(self, name):
        return os.path.join(self.base, name)

    def touch(self, name):
        open(self.p(name), "a").close()
        os.utime(self.p(name), None)

    def remove(self, name):
        try:
            os.remove(self.p(name))
        except FileNotFoundError:
            pass

    def exists(self, name):
        return os.path.exists(self.p(name))

    def remaining(self):
        import sqlite3
        qp = self.p(os.path.join("queue", f"{self.cfg['campaign']}.sqlite"))
        if not os.path.exists(qp):
            return None
        db = sqlite3.connect(f"file:{qp}?mode=ro", uri=True, timeout=30)
        c = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
        db.close()
        return c.get("queued", 0) + c.get("running", 0) + c.get("failed_retryable", 0)

    def last_heartbeat(self):
        """Newest heartbeat among the running jobs (written at the claim and at every epoch), or None."""
        import sqlite3
        qp = self.p(os.path.join("queue", f"{self.cfg['campaign']}.sqlite"))
        if not os.path.exists(qp):
            return None
        db = sqlite3.connect(f"file:{qp}?mode=ro", uri=True, timeout=30)
        t = db.execute("SELECT MAX(heartbeat_at) FROM jobs WHERE status='running'").fetchone()[0]
        db.close()
        return t

    def worker_pids(self):
        r = subprocess.run(["pgrep", "-f", "scripts/factory/run_worker.py"], capture_output=True, text=True)
        return [int(x) for x in r.stdout.split()]

    def kill_workers(self):
        for pid in self.worker_pids():
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def push(self):
        from external_store import B2Store, DirStore, load_creds, push
        st = self.cfg["store"]
        store = DirStore(st["dir"]) if st.get("dir") else B2Store(load_creds(st.get("creds", "~/.config/b2/credentials")),
                                                                  account_info=st.get("account_info", "/root/.config/b2/account_info"))
        return push(self.base, store, st["prefix"], state_path=self.p("external_push_state.json"),
                    checkpoints=bool(self.cfg.get("push_checkpoints", False)))

    def release(self, how):
        """DELETE (destroy) or PUT state=stopped with the instance-scoped key. Returns (ok, detail)."""
        key, iid = os.environ.get("CONTAINER_API_KEY"), os.environ.get("CONTAINER_ID") or self.cfg.get("instance_id")
        if not key or not iid:
            return False, "CONTAINER_API_KEY / CONTAINER_ID not available in this container"
        url = f"{API}/instances/{iid}/"
        hdr = {"Authorization": "Bearer " + key, "Accept": "application/json", "Content-Type": "application/json",
               "User-Agent": "moqnas-watchdog/1"}
        req = urllib.request.Request(url, headers=hdr, method="DELETE" if how == "destroy" else "PUT",
                                     data=None if how == "destroy" else json.dumps({"state": "stopped"}).encode())
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return True, f"HTTP {r.status}"
        except Exception as e:  # noqa: BLE001
            return False, f"{type(e).__name__}: {str(e)[:160]}"


class Watchdog:
    def __init__(self, cfg, machine, clock=time.time, sleep=time.sleep, log=None):
        self.cfg, self.m, self.clock, self.sleep = cfg, machine, clock, sleep
        self.idle_since, self.stopped, self.last_push = None, False, 0.0
        self.setup_since = self.alive_since = None
        self.logfile = log or machine.p("watchdog.jsonl")

    def log(self, **kw):
        kw["ts"] = self.clock()
        try:
            with open(self.logfile, "a") as f:
                f.write(json.dumps(kw) + "\n")
        except OSError:
            pass

    def observe(self):
        alive = bool(self.m.worker_pids())
        rem = self.m.remaining()
        finished = self.m.exists("QUEUE_DONE") or self.m.exists("QUEUE_INCOMPLETE")
        # SETUP_IN_PROGRESS exists only when remote_run.sh starts the guardian before the installation (NSS_WATCHDOG_EARLY)
        setting_up = not alive and not finished and self.m.exists("SETUP_IN_PROGRESS")
        self.setup_since = (self.setup_since or self.clock()) if setting_up else None
        if not alive and not finished and not setting_up:
            self.idle_since = self.idle_since or self.clock()      # no worker and remote_run.sh not finished: bounded wait
        else:
            self.idle_since = None
        self.alive_since = (self.alive_since or self.clock()) if alive else None
        stalled = None
        if alive and self.cfg.get("hang_min"):
            beat = self.m.last_heartbeat()
            if beat is not None:                                   # an old row of a resumed queue counts from the worker start
                stalled = max(beat, self.alive_since)
        return {"remaining": rem, "worker_alive": alive, "idle_since": self.idle_since, "stopped": self.stopped,
                "remote_run_done": finished, "setup_since": self.setup_since, "stalled_since": stalled}

    def cycle(self):
        """One poll. Returns the action taken."""
        now = self.clock()
        act, why = decide(now, self.cfg, self.observe())
        if act == "RUN":
            self.m.touch("SUPERVISOR_OK")
            if now - self.last_push >= float(self.cfg.get("backup_interval_min", 15)) * 60:
                self.last_push = now
                try:
                    r = self.m.push()
                    self.log(event="push", ok=r["ok"], uploaded=r["uploaded"], failed=len(r["failed"]))
                except Exception as e:  # noqa: BLE001
                    self.log(event="push", ok=False, error=str(e)[:200])
            return "RUN"
        self.shutdown(why)
        return "SHUTDOWN"

    def shutdown(self, why):
        self.stopped = True
        self.log(event="shutdown_begin", reason=why)
        self.m.touch("STOP_NEW")
        self.m.remove("SUPERVISOR_OK")
        end = self.clock() + float(self.cfg.get("grace_s", 600))
        while self.m.worker_pids() and self.clock() < end:      # a running job may finish (no new claims after STOP_NEW)
            self.sleep(10)
        if self.m.worker_pids():
            self.log(event="worker_terminated", reason="grace over")
            self.m.kill_workers()
            self.sleep(15)
        verified, last = False, None
        for attempt in range(1, int(self.cfg.get("push_attempts", 3)) + 1):
            try:
                last = self.m.push()
                verified = bool(last["ok"])
            except Exception as e:  # noqa: BLE001
                last, verified = {"error": str(e)[:200]}, False
            self.log(event="final_push", attempt=attempt, verified=verified, detail=last)
            if verified:
                break
            self.sleep(30 * attempt)
        done = {"reason": why, "verified_backup": verified, "finished_at": self.clock(), "remaining_jobs": self.m.remaining()}
        json.dump(done, open(self.m.p("WATCHDOG_DONE.json"), "w"))
        if verified:
            try:
                self.m.push()                                       # also store the DONE marker and the final log
            except Exception:  # noqa: BLE001
                pass
        how = release_plan(verified, self.cfg)
        self.log(event="release", how=how, verified=verified)
        if how == "none":
            return
        for attempt in range(1, int(self.cfg.get("release_attempts", 12)) + 1):
            ok, detail = self.m.release(how)
            self.log(event="release_try", how=how, attempt=attempt, ok=ok, detail=detail)
            if ok:
                return
            self.sleep(min(300, 30 * attempt))
        self.log(event="RELEASE_FAILED", how=how, note="the instance keeps billing: the Mac supervisor or the console must act")

    def run(self):
        poll = float(self.cfg.get("poll_s", 60))
        self.log(event="start", t_end=self.cfg["t_end"], cap=self.cfg["spend_cap_usd"], dph=self.cfg["dph"])
        while True:
            if self.cycle() == "SHUTDOWN":
                return
            self.sleep(poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--config", default=None)
    ap.add_argument("--base", default=None, help="data/factory directory")
    a = ap.parse_args()
    base = a.base or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "data", "factory")
    cfg = json.load(open(a.config or os.path.join(base, "WATCHDOG.json")))
    Watchdog(cfg, Machine(base, cfg)).run()


if __name__ == "__main__":
    main()
