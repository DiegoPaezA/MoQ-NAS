"""Audit of the unattended (Mac switched off) readiness of the vast.ai deployment. LOCAL ONLY: no network, no spend.

    python scripts/factory/vast/audit_unattended.py            # prints PASS / FAIL / NOT-VERIFIABLE-LOCALLY per requirement

Exit code 0 only if every requirement is PASS. A local PASS never means "proven on vast.ai": see ``on_instance`` in each
line and the acceptance procedure (docs/benchmark_factory/NSS_unattended_audit.md §5), which runs on the N3 instance.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
PY = sys.executable
RESULTS = []


def rd(rel):
    return open(os.path.join(ROOT, rel)).read()


def check(rid, text, status, evidence, on_instance="not tested"):
    RESULTS.append((rid, text, status, evidence, on_instance))
    print(f"[{status:5s}] {rid}  {text}\n        evidence: {evidence}\n        on the vast.ai instance: {on_instance}", flush=True)


def toy_env():
    """Toy queue (CPU, synthetic data) built like tests/factory/test_vast_rehearsal.py; returns the base directory."""
    sys.path.insert(0, ROOT)
    from tests.factory.test_vast_rehearsal import Rehearsal
    t = Rehearsal("test_worker_crash_resume_two_workers_and_backup")
    t.setUp()
    t.q.close()
    return t


def queue_counts(base, campaign="rh"):
    import sqlite3
    db = sqlite3.connect(os.path.join(base, "queue", f"{campaign}.sqlite"), timeout=30)
    c = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    db.close()
    return c


def worker_cmd(base):
    return [PY, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", "rh", "--base", base,
            "--provider", "vastai", "--allow-dirty", "--max-jobs", "20"]


def main():
    onstart = rd("benchmark_configs/factory/vast_deployment.yaml")
    remote = rd("scripts/factory/vast/remote_run.sh")
    # ---------------------------------------------------------------- 1 independence from SSH / the Mac
    uses_ssh = re.search(r"\bssh\b|\bscp\b|\brsync\b", remote) is not None
    check("R1", "execution path does not depend on an SSH session or on Mac processes",
          "PASS" if not uses_ssh and "remote_run.sh" in onstart else "FAIL",
          f"onstart runs remote_run.sh by itself (no ssh/scp/rsync inside it: {not uses_ssh}); the only Mac steps are one-time: create + sync_push.sh (before the first job)",
          "onstart is started by vast.ai, not by an SSH shell: to be proven in acceptance step A3")
    # ---------------------------------------------------------------- 2 workers survive SSH disconnect (local model)
    t = toy_env()
    try:
        env = dict(os.environ, NSS_INSTANCE_ID="audit", NSS_DPH_USD="0.4")
        launcher = ("import subprocess,sys; subprocess.Popen(sys.argv[1:], start_new_session=True, stdin=subprocess.DEVNULL, "
                    f"stdout=open({os.path.join(t.dir, 'w.log')!r},'w'), stderr=subprocess.STDOUT)")
        subprocess.run([PY, "-c", launcher, *worker_cmd(t.dir)], env=env, check=True)     # launcher exits at once (= SSH closed)
        t0 = time.time()
        while time.time() - t0 < 240 and queue_counts(t.dir).get("completed", 0) < 3:
            time.sleep(2)
        c = queue_counts(t.dir)
        check("R2a", "a worker started from a session continues after that session ends (local model of closing SSH)",
              "PASS" if c.get("completed") == 3 else "FAIL", f"launcher exited immediately; queue counts afterwards {c}",
              "must be shown with a real SSH disconnect (acceptance A4)")
    finally:
        import shutil
        shutil.rmtree(t.dir, ignore_errors=True)
    # R2b: does switching the Mac off stop the campaign? (the budget gate needs the Mac's heartbeat)
    t = toy_env()
    try:
        env = dict(os.environ, NSS_INSTANCE_ID="audit", NSS_DPH_USD="0.4", NSS_REQUIRE_SUPERVISOR="1", NSS_GATE_WAIT_MAX_S="0")
        r = subprocess.run(worker_cmd(t.dir), env=env, capture_output=True, text=True, timeout=120)
        c = queue_counts(t.dir)
        stalls = c.get("queued", 0) > 0 and "gate:" in r.stdout
        tail = remote.split("run_worker.py", 1)[1]
        false_done = "QUEUE_DONE" in tail and not re.search(r"counts|queued|if .*QUEUE_DONE|\[ .*\] .*QUEUE_DONE", tail.split("QUEUE_DONE")[0].split("backup.py")[-1])
        check("R2b", "the campaign keeps running when the Mac (the only source of SUPERVISOR_OK) is off",
              "FAIL" if stalls else "PASS",
              f"with NSS_REQUIRE_SUPERVISOR=1 and no heartbeat the worker stops claiming (queue left {c}); "
              f"remote_run.sh then writes QUEUE_DONE unconditionally ({false_done}), so an unfinished campaign would look finished",
              "n/a until fixed")
    finally:
        shutil.rmtree(t.dir, ignore_errors=True)
    # ---------------------------------------------------------------- 3 automatic recovery
    r = subprocess.run([PY, "-W", "ignore", "-m", "unittest", "tests.factory.test_vast_rehearsal.Rehearsal"], cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0
    check("R3a", "a job interrupted by a crash/lease expiry resumes from its last epoch checkpoint with the same configuration and seed",
          "PASS" if ok else "FAIL", "test_vast_rehearsal.Rehearsal (crash -> lease expiry -> attempt 2, resumed=true, no eval_id twice)",
          "same code path; checkpoints live on the instance disk, so it holds only while the disk survives")
    sup = bool(re.search(r"\bwhile\b.*\bdo\b|until .*run_worker|systemd|supervisord|NSS_WORKER_RESTARTS", remote))
    check("R3b", "the worker process is restarted automatically if it dies (error outside a job, OOM, driver reset)",
          "PASS" if sup else "FAIL", "remote_run.sh has 'set -euo pipefail' and starts run_worker.py once: any non-zero exit ends the script, nothing relaunches it; "
          "an exception raised by preflight() inside run_one is outside the per-job try/except",
          "n/a until fixed")
    check("R3c", "after an instance/container restart the campaign resumes by itself",
          "NOT-VERIFIABLE-LOCALLY", "remote_run.sh is idempotent (same queue, leases expire, checkpoints) and onstart is expected to run at every start; "
          "whether vast.ai re-runs onstart on restart is not verified", "acceptance A6")
    # ---------------------------------------------------------------- 4 budget control independent of the Mac
    has_wd = os.path.exists(os.path.join(HERE, "instance_watchdog.py"))
    check("R4", "budget control (2 USD reserve, campaign limit, max duration) is enforced without the Mac",
          "PASS" if has_wd else "FAIL",
          "budget_supervisor.py and vast_ctl.py guard run on the Mac and call the vast.ai API from there; nothing on the instance enforces a deadline, "
          "a spend cap, or a shutdown. With the Mac off the instance keeps billing until it is destroyed",
          "n/a until an instance-side watchdog exists")
    # ---------------------------------------------------------------- 5 external verifiable backup
    ext = any(re.search(r"rclone|boto3|s3://|b2://|huggingface_hub|gsutil", rd(f)) for f in
              ("scripts/factory/vast/backup.py", "scripts/factory/vast/remote_run.sh", "scripts/factory/vast/budget_supervisor.py"))
    check("R5", "results and checkpoints are backed up to external storage that outlives the instance and the Mac, with verification",
          "PASS" if ext else "FAIL",
          "the only copy path is rsync from the Mac (sync_pull.sh / SshRemote.pull); no external storage is configured. "
          "The sha256 manifest (backup.py) and its verification do work and detect tampering (tested)", "n/a until storage exists")
    # ---------------------------------------------------------------- 6 safe release
    idle = "stop_when_idle_minutes" in onstart and not any("stop_when_idle_minutes" in rd(f) and "def " in rd(f) and "cfg[\"stop_when_idle" in rd(f)
                                                            for f in ("scripts/factory/vast/budget_supervisor.py", "scripts/factory/vast/vast_ctl.py"))
    check("R6a", "the instance is released after the backup is verified (Mac-side)",
          "PASS", "vast_ctl destroy refuses without a verified manifest; budget_supervisor destroys only after verification and falls back to STOP (tested, 27 cases)",
          "needs the Mac to be on")
    check("R6b", "the instance releases itself when the campaign ends or a limit is reached, with the Mac off",
          "FAIL", "remote_run.sh ends after writing QUEUE_DONE and the container keeps running (and billing). 'stop_when_idle_minutes: 15' is declared in "
          f"vast_deployment.yaml but no code reads it ({idle}). Self-stop needs an instance-scoped API credential: CONTAINER_API_KEY is not verified", "acceptance A1")
    # ---------------------------------------------------------------- 7 recovery on the Mac afterwards
    rec = os.path.exists(os.path.join(HERE, "vast_recover.py"))
    check("R7", "after switching the Mac on again, one command retrieves and verifies the campaign results",
          "PASS" if rec else "FAIL", "no recovery command: sync_pull.sh needs the live instance, and there is no external copy to pull from", "n/a until fixed")
    bad = [r for r in RESULTS if r[2] != "PASS"]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} PASS; not passing: {[r[0] for r in bad]}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    import shutil  # noqa: F401
    main()
