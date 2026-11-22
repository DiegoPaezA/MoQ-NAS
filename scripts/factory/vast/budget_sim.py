"""Scripted vast.ai for the budget supervisor: fake API, fake instance, fake clock. No network, no cost.

Shared by ``budget_supervisor.py simulate`` and tests/factory/test_vast_budget.py."""
import json
import os
import tempfile

import yaml

from budget_supervisor import ApiError, DEPLOY_FILE, Supervisor


class SimWorld:
    """Balance falls at ``dph`` per simulated hour while the instance runs; the API can be switched off."""

    def __init__(self, balance, dph, poll_s, jobs=100, job_h=0.25, api_down=lambda t_h: False, backup_ok=True, workers_stop=True):
        self.t, self.balance, self.dph, self.alive, self.stopped = 0.0, float(balance), float(dph), True, False
        self.start_balance, self.min_balance, self.api_down, self.backup_ok = float(balance), float(balance), api_down, backup_ok
        self.queued, self.running, self.completed, self.job_h, self.calls = jobs, 0, 0, job_h, []
        self.flags, self.workers_stop, self.heartbeats = set(), workers_stop, 0
        self.label = yaml.safe_load(open(DEPLOY_FILE))["label"]

    # fake clock + physics
    def clock(self):
        return 1_000_000 + self.t

    def sleep(self, s):
        dt_h = s / 3600
        if self.alive and not self.stopped:
            self.balance -= self.dph * dt_h
            self._work(dt_h)
        elif self.alive and self.stopped:
            self.balance -= 0.002 * dt_h             # storage only
        self.min_balance = min(self.min_balance, self.balance)
        self.t += s

    def _work(self, dt_h):
        if "STOP_NEW" in self.flags:
            self.running = 0 if self.workers_stop else self.running
            return
        if self.running == 0 and self.queued:
            self.queued, self.running = self.queued - 1, 1
        self._acc = getattr(self, "_acc", 0) + dt_h
        if self.running and self._acc >= self.job_h:
            self._acc, self.running, self.completed = 0, 0, self.completed + 1

    def progress(self):
        return {"queued": self.queued, "running": self.running, "completed": self.completed}, self.job_h

    # API
    def available_usd(self):
        if self.api_down(self.t / 3600):
            raise ApiError("down")
        return round(self.balance, 6)

    def instance(self, iid):
        if self.api_down(self.t / 3600):
            raise ApiError("down")
        return {"id": iid, "actual_status": "running", "dph_total": self.dph, "label": self.label, "ssh_host": "sim", "ssh_port": 1} if self.alive else None

    def stop(self, iid):
        self.calls.append(("stop", self.t)); self.stopped = True

    def destroy(self, iid):
        if self.api_down(self.t / 3600):
            raise ApiError("down")
        self.calls.append(("destroy", self.t, round(self.balance, 4))); self.alive = False

    # remote
    def remote(self, inst):
        w = self

        class R:
            def set_stop_new(s): w.flags.add("STOP_NEW"); w.calls.append(("STOP_NEW", w.t)); return True
            def heartbeat(s): w.heartbeats += 1; return True
            def workers_running(s): return w.running > 0 and "STOP_NEW" not in w.flags or (w.running > 0 and not w.workers_stop)
            def make_manifest(s): w.calls.append(("manifest", w.t)); return w.backup_ok
            def pull(s, dest):
                w.calls.append(("pull", w.t))
                os.makedirs(dest, exist_ok=True)
                json.dump({"files": {f"results/{i}.json": {} for i in range(w.completed)} or {"queue/q.sqlite": {}}}, open(os.path.join(dest, "BACKUP_MANIFEST.json"), "w"))
                return w.backup_ok
        return R()


def make_supervisor(cfg, world, execute=True, state_dir=None, verify=None):
    d = state_dir or tempfile.mkdtemp()
    json.dump({"created_at": world.clock()}, open(os.path.join(d, "instance_7.json"), "w"))
    os.makedirs(os.path.join(d, "instance_7"), exist_ok=True)
    json.dump({"files": {"results/a.json": {}}}, open(os.path.join(d, "instance_7", "BACKUP_MANIFEST.json"), "w"))
    v = verify or (lambda path, require_results=True: (world.backup_ok, "simulated manifest"))
    return Supervisor(cfg, world, world.remote, 7, execute=execute, clock=world.clock, sleep=world.sleep, state_dir=d,
                      verify=v, progress_fn=world.progress)


def simulate(cfg, balance, dph, hours, fail_api_after_h=None):
    w = SimWorld(balance, dph, cfg["poll_interval_s"], api_down=(lambda h: fail_api_after_h is not None and h >= fail_api_after_h))
    sup = make_supervisor(cfg, w)
    end = w.t + hours * 3600
    while sup.st["phase"] not in ("done", "stopped") and w.t < end:
        sup.cycle()
        w.sleep(60 if sup.st["phase"] == "shutting_down" else cfg["poll_interval_s"])
    print(f"\nSIMULATION: start {w.start_balance:.2f} USD, dph {dph}, phase {sup.st['phase']}, final balance {w.balance:.2f}, "
          f"lowest balance {w.min_balance:.2f} (reserve {cfg['reserve_usd']}), jobs completed {w.completed}, t = {w.t / 3600:.2f} h")
    print("calls:", w.calls)
    print("decision log:", sup.log_path)
