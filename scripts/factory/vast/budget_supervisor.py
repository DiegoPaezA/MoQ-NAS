"""Independent budget supervisor for vast.ai (docs/benchmark_factory/NSS_vast_budget_supervisor.md). DRY-RUN BY DEFAULT.

    python budget_supervisor.py run      --instance <id> [--execute]       # poll until the instance is gone
    python budget_supervisor.py once     --instance <id> [--execute]       # one cycle
    python budget_supervisor.py simulate --balance 12 --dph 0.35 [--hours 40]   # scripted run, no network, no cost
    python budget_supervisor.py can-create --estimate-usd 12               # is it allowed to start a campaign?

It reads the REAL balance and the instance through the vast.ai CLI of ``~/.venvs/vastai`` (its own stored key; no key
is read, passed or printed here) and acts on the instance by SSH. Every cycle appends one JSON line to
``data/factory/vast/supervisor_<instance>.jsonl`` with the observations, the decision, its reasons and the actions.

States of a cycle (``decide``): OK -> refresh the heartbeat (workers may claim jobs); PAUSE -> STOP_NEW (running jobs
finish, none starts; shutdown once idle); SHUTDOWN/CRITICAL -> STOP_NEW, wait for workers, back up, VERIFY the
backup, destroy the authorized instance. Without a verified backup the instance is never destroyed: after
``max_backup_attempts`` failures it is only STOPPED (GPU billing ends, data kept). A failing or inconsistent API
answer withholds the heartbeat, so workers (NSS_REQUIRE_SUPERVISOR=1) start nothing new.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from backup import verify_manifest  # noqa: E402

# NSS_BUDGET_CFG / NSS_DEPLOY_CFG: alternative files for a second, independent campaign running at the same time
CFG_FILE = os.environ.get("NSS_BUDGET_CFG") or os.path.join(ROOT, "benchmark_configs", "factory", "vast_budget.yaml")
AUTH_FILE = os.path.join(ROOT, "benchmark_configs", "factory", "vast_authorization.yaml")
DEPLOY_FILE = os.environ.get("NSS_DEPLOY_CFG") or os.path.join(ROOT, "benchmark_configs", "factory", "vast_deployment.yaml")
STATE_DIR = os.path.join(ROOT, "data", "factory", "vast")
OK, PAUSE, SHUTDOWN, CRITICAL = "OK", "PAUSE", "SHUTDOWN", "CRITICAL"


class ApiError(RuntimeError):
    pass


def load_cfg(path=CFG_FILE, auth_path=AUTH_FILE):
    c = yaml.safe_load(open(path))
    a = (yaml.safe_load(open(auth_path)) if os.path.exists(auth_path) else {}) or {}
    if a.get("max_total_usd") is not None:
        c["campaign_limit_usd"] = min(float(c["campaign_limit_usd"]), float(a["max_total_usd"]))
    if a.get("max_gpu_hours") is not None:
        c["max_duration_h"] = min(float(c["max_duration_h"]), float(a["max_gpu_hours"]))
    if float(c["critical_lookahead_min"]) < float(c["poll_interval_s"]) / 60 + float(c["shutdown_budget_min"]):
        raise ValueError("critical_lookahead_min must cover poll_interval + shutdown_budget (the reserve would not hold)")
    if float(c["reserve_usd"]) < 0 or float(c["campaign_limit_usd"]) <= 0:
        raise ValueError("invalid budget limits")
    return c


# ============================================================ pure decision

def decide(o, cfg):
    """o: observation dict -> (decision, reasons). Pure: no I/O, no clock.

    Keys: available (USD or None when the API failed), dph, campaign_spent, next_job_cost (estimated cost of starting
    one more job), elapsed_h, running_jobs, queue_done, api_fail_n, api_fail_min. The estimate of the WHOLE pending
    queue (``pending_cost``) is logged and gates the start (``check_can_create``); it does not pause a run, because
    the thresholds above already bound the spending whatever the queue size."""
    res, crit, shut, pause = float(cfg["reserve_usd"]), [], [], []
    if o["available"] is None:
        n, m = o["api_fail_n"], o["api_fail_min"]
        if m >= float(cfg["api_outage_critical_min"]):
            crit.append(f"API unreachable for {m:.0f} min (limit {cfg['api_outage_critical_min']})")
        elif n >= int(cfg["api_soft_failures"]):
            pause.append(f"{n} consecutive API failures")
        else:
            pause.append(f"API failure ({n}); heartbeat withheld, no new training")
    else:
        look_h = float(cfg["critical_lookahead_min"]) / 60
        burn = look_h * o["dph"]
        if o["available"] - burn <= res:
            crit.append(f"available {o['available']:.2f} USD projected {o['available'] - burn:.2f} <= reserve {res:.2f} within {cfg['critical_lookahead_min']} min")
        elif o["available"] <= res + float(cfg["preventive_margin_usd"]):
            pause.append(f"available {o['available']:.2f} <= reserve + margin {res + float(cfg['preventive_margin_usd']):.2f}")
        if o["available"] - o["next_job_cost"] <= res and not crit:
            pause.append(f"one more job (~{o['next_job_cost']:.2f} USD) would take the balance {o['available']:.2f} to the reserve")
    lim = float(cfg["campaign_limit_usd"])
    if o["campaign_spent"] + o["dph"] * float(cfg["critical_lookahead_min"]) / 60 >= lim:
        crit.append(f"campaign spend {o['campaign_spent']:.2f} + lookahead reaches the limit {lim:.2f}")
    elif o["campaign_spent"] >= float(cfg["preventive_fraction"]) * lim:
        pause.append(f"campaign spend {o['campaign_spent']:.2f} >= {float(cfg['preventive_fraction']):.0%} of {lim:.2f}")
    elif o["campaign_spent"] + o["next_job_cost"] > lim:
        pause.append(f"spend {o['campaign_spent']:.2f} + one more job {o['next_job_cost']:.2f} > limit {lim:.2f}")
    mh = float(cfg["max_duration_h"])
    if o["elapsed_h"] >= mh - float(cfg["critical_lookahead_min"]) / 60:
        crit.append(f"duration {o['elapsed_h']:.2f} h within the lookahead of the {mh:.1f} h cap")
    elif o["elapsed_h"] >= float(cfg["preventive_duration_fraction"]) * mh:
        pause.append(f"duration {o['elapsed_h']:.2f} h >= {float(cfg['preventive_duration_fraction']):.0%} of {mh:.1f} h")
    if crit:
        return CRITICAL, crit + pause
    if o.get("queue_done"):
        return SHUTDOWN, ["queue complete"]
    if pause:
        if o["running_jobs"] == 0 and o["available"] is not None:
            return SHUTDOWN, pause + ["no job running: drained"]
        return PAUSE, pause
    return OK, ["all limits hold"]


def next_job_estimate(mean_job_h, dph, cfg):
    return (mean_job_h or float(cfg["fallback_job_hours"])) * dph * (1 + float(cfg["pending_margin"]))


def pending_estimate(counts, mean_job_h, dph, cfg):
    jobs = counts.get("queued", 0) + 0.5 * counts.get("running", 0)
    h = mean_job_h if mean_job_h else float(cfg["fallback_job_hours"])
    return jobs * h * dph * (1 + float(cfg["pending_margin"]))


def check_can_create(available, estimate_usd, cfg):
    """Gate for creating a campaign: the estimate must fit the campaign limit and leave the reserve untouched."""
    if available is None:
        return False, "balance unknown"
    if estimate_usd > float(cfg["campaign_limit_usd"]):
        return False, f"estimate {estimate_usd:.2f} > campaign limit {float(cfg['campaign_limit_usd']):.2f}"
    if available - estimate_usd < float(cfg["reserve_usd"]) + float(cfg["preventive_margin_usd"]):
        return False, f"available {available:.2f} - estimate {estimate_usd:.2f} would leave less than reserve + margin"
    return True, "ok"


# ============================================================ adapters

class VastCli:
    """Read/act through the vast.ai CLI of the isolated venv. The key stays in the CLI's own store."""

    def __init__(self, cfg):
        self.bin, self.cfg = os.path.expanduser(cfg["vastai_bin"]), cfg

    def _run(self, *args):
        try:
            r = subprocess.run([self.bin, *args], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ApiError(f"{type(e).__name__}") from None
        if r.returncode != 0:
            raise ApiError(f"vastai {args[0]} {args[1]} exit {r.returncode}")
        return r.stdout

    def _json(self, *args):
        try:
            return json.loads(self._run(*args, "--raw"))
        except ValueError:
            raise ApiError("non-JSON answer") from None

    def available_usd(self):
        u = self._json("show", "user")
        try:
            return float(sum(float(u.get(f) or 0) for f in self.cfg["balance_fields"]))
        except (TypeError, ValueError):
            raise ApiError("balance fields not numeric") from None

    def instance(self, iid):
        for i in self._json("show", "instances"):
            if int(i["id"]) == int(iid):
                return i
        return None

    def stop(self, iid):
        self._run("stop", "instance", str(iid))

    def destroy(self, iid):
        self._run("destroy", "instance", str(iid))


class SshRemote:
    """Actions on the instance. Every command is idempotent; the key is passed as a path only."""

    def __init__(self, cfg, host, port):
        self.cfg, self.host, self.port = cfg, host, int(port)
        self.key, self.root = os.path.expanduser(cfg["ssh_key"]), cfg["remote_root"]
        self.opts = ["-i", self.key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                     "-o", "StrictHostKeyChecking=accept-new", "-p", str(self.port)]

    def _ssh(self, cmd, timeout=120):
        r = subprocess.run(["ssh", *self.opts, f"root@{self.host}", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip()

    def set_stop_new(self):
        return self._ssh(f"touch {self.root}/data/factory/STOP_NEW")[0] == 0

    def heartbeat(self):
        return self._ssh(f"touch {self.root}/data/factory/SUPERVISOR_OK")[0] == 0

    def workers_running(self):
        rc, out = self._ssh("pgrep -f scripts/factory/run_worker.py >/dev/null && echo running || echo idle")
        return rc == 0 and out.endswith("running")

    def make_manifest(self):
        return self._ssh(f"cd {self.root} && python3 scripts/factory/vast/backup.py manifest --root data/factory "
                         f"--out data/factory/BACKUP_MANIFEST.json", 600)[0] == 0

    def pull(self, dest):
        os.makedirs(dest, exist_ok=True)
        e = "ssh " + " ".join(self.opts)
        ok = True
        for sub in ("results", "queue", "checkpoints", "probes", "BACKUP_MANIFEST.json", "PREFLIGHT.json", "QUEUE_DONE"):
            r = subprocess.run(["rsync", "-az", "-e", e, f"root@{self.host}:{self.root}/data/factory/{sub}", dest + "/"],
                               capture_output=True, text=True, timeout=1800)
            ok = ok and (r.returncode == 0 or (sub in ("probes", "QUEUE_DONE", "PREFLIGHT.json") and r.returncode == 23))
        return ok


# ============================================================ supervisor

class Supervisor:
    def __init__(self, cfg, api, remote_factory, iid, execute=False, clock=time.time, sleep=time.sleep, state_dir=STATE_DIR,
                 verify=verify_manifest, progress_fn=None):
        self.cfg, self.api, self.rf, self.iid, self.execute = cfg, api, remote_factory, int(iid), execute
        self.clock, self.sleep, self.dir, self.verify = clock, sleep, state_dir, verify
        self.progress_fn = progress_fn
        os.makedirs(state_dir, exist_ok=True)
        self.log_path = os.path.join(state_dir, f"supervisor_{iid}.jsonl")
        self.state_path = os.path.join(state_dir, f"supervisor_{iid}.state.json")
        self.dest = os.path.join(state_dir, f"instance_{iid}")
        self.st = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {
            "phase": "running", "fail_n": 0, "fail_since": None, "start_available": None, "start_ts": None,
            "backup_attempts": 0, "backup_verified": False, "last_pull": 0}

    # ---- plumbing
    def _save(self):
        json.dump(self.st, open(self.state_path, "w"), indent=1)

    def _log(self, rec):
        rec["ts"] = self.clock()
        rec["execute"] = self.execute
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        print(f"[{time.strftime('%H:%M:%S', time.localtime(rec['ts']))}] {rec.get('decision')} {'; '.join(rec.get('reasons', []))}", flush=True)

    def _act(self, name, fn, actions):
        """Runs a state-changing action only with --execute and records it either way. A callable returning False or
        raising counts as a failure. Returns True (done), False (failed) or None (dry-run)."""
        if not self.execute:
            actions.append({"action": name, "result": "dry-run (not executed)"})
            return None
        try:
            ok = fn() is not False
        except Exception as e:                                  # noqa: BLE001 - every failure is a recorded decision input
            actions.append({"action": name, "result": f"FAILED {type(e).__name__}"})
            return False
        actions.append({"action": name, "result": "ok" if ok else "FAILED"})
        return ok

    def authorized_instance(self, inst):
        """Only the instance created by vast_ctl under the author's authorization may be destroyed."""
        p = os.path.join(self.dir, f"instance_{self.iid}.json")
        if not os.path.exists(p):
            return False, f"no creation record {os.path.basename(p)}"
        lab = yaml.safe_load(open(DEPLOY_FILE))["label"]
        if inst is not None and inst.get("label") != lab:
            return False, f"label {inst.get('label')!r} != {lab!r}"
        return True, "ok"

    def progress(self):
        """Counts and mean job duration (h) from the last pulled copy of the queue (read-only)."""
        if self.progress_fn:
            return self.progress_fn()
        import sqlite3
        p = os.path.join(self.dest, "queue", f"{self.cfg['campaign']}.sqlite")
        if not os.path.exists(p):
            return {}, None
        try:
            db = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5)
            counts = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
            d = db.execute("SELECT AVG(c.ts - r.ts) FROM events r JOIN events c ON c.job_id = r.job_id AND c.to_status='completed' "
                           "AND r.to_status='running' AND r.attempt = c.attempt").fetchone()[0]
            db.close()
            return counts, (d / 3600 if d else None)
        except sqlite3.Error:
            return {}, None

    # ---- one cycle
    def cycle(self):
        now, actions, cfg, st = self.clock(), [], self.cfg, self.st
        if st["phase"] in ("done", "stopped"):
            return st["phase"]
        obs, inst, err = {"available": None}, None, None
        try:
            avail = self.api.available_usd()
            inst = self.api.instance(self.iid)
            if not isinstance(avail, (int, float)) or avail != avail or avail < 0:
                raise ApiError("invalid balance")
            obs["available"] = float(avail)
        except ApiError as e:
            err = str(e)
        if err is None and inst is None:
            st["phase"] = "done"
            self._log({"decision": "DONE", "reasons": ["instance no longer exists (destroyed or expired)"], "observations": obs, "actions": []})
            self._save()
            return "done"
        if err:
            st["fail_n"] += 1
            st["fail_since"] = st["fail_since"] or now
        else:
            st["fail_n"], st["fail_since"] = 0, None
            if st["start_available"] is None:
                st["start_available"], st["start_ts"] = obs["available"], now
        if inst:                                                    # last good reading: lets SSH actions survive an API outage
            st["inst"] = {k: inst.get(k) for k in ("id", "label", "ssh_host", "ssh_port", "dph_total")}
        known = inst or st.get("inst")
        dph = float(inst.get("dph_total") or 0) if inst else float(st.get("dph", 0))
        st["dph"] = dph
        counts, mean_h = self.progress()
        created = os.path.join(self.dir, f"instance_{self.iid}.json")
        t0 = json.load(open(created)).get("created_at") if os.path.exists(created) else st["start_ts"] or now
        elapsed_h = (now - t0) / 3600
        ledger = elapsed_h * dph                                              # time-based estimate
        drop = (st["start_available"] - obs["available"]) if (st["start_available"] is not None and obs["available"] is not None) else 0.0
        obs.update({"dph": dph, "elapsed_h": round(elapsed_h, 4), "campaign_spent": round(max(ledger, drop), 4),
                    "spent_ledger": round(ledger, 4), "spent_balance_drop": round(drop, 4),
                    "pending_cost": round(pending_estimate(counts, mean_h, dph, cfg), 4), "next_job_cost": round(next_job_estimate(mean_h, dph, cfg), 4),
                    "queue_exceeds_campaign_limit": (max(ledger, drop) + pending_estimate(counts, mean_h, dph, cfg)) > float(cfg["campaign_limit_usd"]),
                    "counts": counts,
                    "running_jobs": counts.get("running", 0), "queue_done": os.path.exists(os.path.join(self.dest, "QUEUE_DONE")),
                    "api_fail_n": st["fail_n"], "api_fail_min": round(((now - st["fail_since"]) / 60) if st["fail_since"] else 0, 2),
                    "instance_status": inst.get("actual_status") if inst else None, "api_error": err})
        decision, reasons = decide(obs, cfg)
        if st["phase"] == "shutting_down" and decision in (OK, PAUSE):
            decision, reasons = CRITICAL, ["shutdown already in progress"] + reasons
        remote = self.rf(known) if known else None
        if decision == OK:
            if remote is not None:
                self._act("heartbeat", remote.heartbeat, actions)
        elif decision == PAUSE:
            st["phase"] = "paused"
            if remote is not None:
                self._act("STOP_NEW", remote.set_stop_new, actions)
        else:
            st["phase"] = "shutting_down"
            self._shutdown(decision, known, remote, actions)
        if decision == OK and st["phase"] == "paused":
            st["phase"] = "running"
        rec = {"decision": decision, "reasons": reasons, "observations": obs, "actions": actions, "phase": st["phase"]}
        self._log(rec)
        self._save()
        return decision

    # ---- shutdown sequence (idempotent; resumes on the next cycle)
    def _shutdown(self, decision, inst, remote, actions):
        st, cfg = self.st, self.cfg
        if remote is not None:
            self._act("STOP_NEW", remote.set_stop_new, actions)
        if not st["backup_verified"] and remote is not None and self.execute:
            grace = float(cfg["worker_grace_s"]) if decision == CRITICAL else 0
            t_end = self.clock() + grace
            while remote.workers_running() and self.clock() < t_end:
                self.sleep(min(10, max(1, t_end - self.clock())))
            actions.append({"action": "wait_workers", "result": "idle" if not remote.workers_running() else "still running after grace (epoch checkpoints are on disk)"})
            ok = bool(self._act("manifest", remote.make_manifest, actions) and
                      self._act("pull", lambda: remote.pull(self.dest), actions))
            if ok:
                v, msg = self.verify(os.path.join(self.dest, "BACKUP_MANIFEST.json"), require_results=False)
                counts, _ = self.progress()
                n_res = sum(1 for k in json.load(open(os.path.join(self.dest, "BACKUP_MANIFEST.json")))["files"] if k.startswith("results"))
                if v and n_res < counts.get("completed", 0):
                    v, msg = False, f"{counts.get('completed')} completed jobs but only {n_res} result files in the backup"
                actions.append({"action": "verify_backup", "result": "ok" if v else "FAILED", "detail": msg})
                st["backup_verified"] = bool(v)
            if not st["backup_verified"]:
                st["backup_attempts"] += 1
        if not self.execute:
            actions.append({"action": "backup+verify+destroy", "result": "dry-run (not executed)"})
            return
        if st["backup_verified"]:
            ok_auth, why = self.authorized_instance(inst)
            if not ok_auth:
                actions.append({"action": "destroy", "result": f"REFUSED: {why}"})
                if self._act("stop", lambda: self.api.stop(self.iid), actions):
                    st["phase"] = "stopped"
                return
            if self._act("destroy", lambda: self.api.destroy(self.iid), actions):
                st["phase"] = "done"
        elif st["backup_attempts"] >= int(cfg["max_backup_attempts"]):
            actions.append({"action": "fallback", "result": "backup could not be verified: instance STOPPED, NOT destroyed"})
            if self._act("stop", lambda: self.api.stop(self.iid), actions):
                st["phase"] = "stopped"

    def run(self):
        while True:
            d = self.cycle()
            if self.st["phase"] in ("done", "stopped"):
                return d
            self.sleep(60 if self.st["phase"] == "shutting_down" else float(self.cfg["poll_interval_s"]))


def make_remote_factory(cfg):
    return lambda inst: SshRemote(cfg, inst["ssh_host"], inst["ssh_port"])


def watchdog_plan(balance_usd, dph, cfg, start_ts, store=None, instance_id=None, spent_before_usd=0.0):
    """Configuration of the instance-side guardian (instance_watchdog.py), computed ONCE at creation with the real balance.
    t_end is the earliest of: max duration, balance down to reserve+margin, campaign limit minus margin. The guardian also
    keeps its own spend estimate against spend_cap_usd = min(campaign limit, balance - reserve)."""
    if dph <= 0:
        raise ValueError("dph must be positive")
    h_balance = (balance_usd - cfg["reserve_usd"] - cfg["preventive_margin_usd"]) / dph
    h_campaign = (cfg["campaign_limit_usd"] - spent_before_usd - cfg["preventive_margin_usd"]) / dph
    hours = min(float(cfg["max_duration_h"]), h_balance, h_campaign)
    if hours * 3600 <= cfg["shutdown_budget_min"] * 60:
        raise ValueError(f"no budget for a run: {hours:.2f} h available, the shutdown alone needs {cfg['shutdown_budget_min']} min")
    return {"instance_id": instance_id, "campaign": cfg["campaign"], "start_ts": start_ts, "dph": dph,
            "t_end": start_ts + hours * 3600, "hours_planned": hours,
            "limiting": min((("max_duration", float(cfg["max_duration_h"])), ("balance", h_balance), ("campaign_limit", h_campaign)),
                            key=lambda x: x[1])[0],
            "spend_cap_usd": min(cfg["campaign_limit_usd"] - spent_before_usd, balance_usd - cfg["reserve_usd"]),
            "spent_before_usd": spent_before_usd, "reserve_usd": cfg["reserve_usd"],
            "shutdown_budget_min": cfg["shutdown_budget_min"], "idle_stop_min": cfg.get("idle_stop_min", 15),
            "backup_interval_min": cfg.get("backup_interval_min", 15), "grace_s": cfg.get("watchdog_grace_s", 600),
            "poll_s": 60, "release": cfg.get("release", "destroy"), "store": store or {},
            "push_checkpoints": bool(cfg.get("push_checkpoints", False)),
            **{k: cfg[k] for k in ("setup_stop_min", "hang_min") if k in cfg}}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("watchdog-config"); s.add_argument("--instance", required=True)
    s.add_argument("--out", required=True); s.add_argument("--bucket-prefix", default=None)
    s.add_argument("--no-store", action="store_true", help="no external storage (the Mac pulls; NOT unattended-safe)")
    for n in ("run", "once"):
        s = sub.add_parser(n); s.add_argument("--instance", required=True); s.add_argument("--execute", action="store_true")
    s = sub.add_parser("can-create"); s.add_argument("--estimate-usd", type=float, required=True)
    s = sub.add_parser("simulate"); s.add_argument("--balance", type=float, required=True); s.add_argument("--dph", type=float, default=0.35)
    s.add_argument("--hours", type=float, default=40); s.add_argument("--fail-api-after-h", type=float, default=None)
    a = ap.parse_args()
    cfg = load_cfg()
    if a.cmd == "watchdog-config":
        rec = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "factory", "vast",
                                          f"instance_{a.instance}.json")))
        dph = float(rec["offer"]["dph_total"])
        store = {} if a.no_store else {"kind": "b2", "prefix": a.bucket_prefix or f"{cfg['campaign']}/instance_{a.instance}"}
        plan = watchdog_plan(VastCli(cfg).available_usd(), dph, cfg, float(rec["created_at"]), store, a.instance)
        json.dump(plan, open(a.out, "w"), indent=1)
        print(json.dumps({k: plan[k] for k in ("hours_planned", "limiting", "spend_cap_usd", "t_end")}))
        return
    if a.cmd == "can-create":
        ok, why = check_can_create(VastCli(cfg).available_usd(), a.estimate_usd, cfg)
        print(("ALLOWED: " if ok else "REFUSED: ") + why)
        sys.exit(0 if ok else 2)
    if a.cmd == "simulate":
        from budget_sim import simulate
        simulate(cfg, a.balance, a.dph, a.hours, a.fail_api_after_h)
        return
    sup = Supervisor(cfg, VastCli(cfg), make_remote_factory(cfg), a.instance, execute=a.execute)
    sup.cycle() if a.cmd == "once" else sup.run()


if __name__ == "__main__":
    main()
