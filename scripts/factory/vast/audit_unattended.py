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
    # R2b: the campaign must keep running with NO Mac heartbeat: the instance-side guardian renews SUPERVISOR_OK itself
    t = toy_env()
    try:
        cfg = {"t_end": time.time() + 6 * 3600, "start_ts": time.time(), "dph": 0.4, "spend_cap_usd": 99, "campaign": "rh", "poll_s": 1,
               "shutdown_budget_min": 25, "idle_stop_min": 15, "backup_interval_min": 60, "grace_s": 5, "release": "none",
               "store": {"dir": os.path.join(t.dir, "bucket"), "prefix": "rh/audit"}}
        json.dump(cfg, open(os.path.join(t.dir, "WATCHDOG.json"), "w"))
        gp = subprocess.Popen([PY, os.path.join(HERE, "instance_watchdog.py"), "run", "--base", t.dir], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True)
        env = dict(os.environ, NSS_INSTANCE_ID="audit", NSS_DPH_USD="0.4", NSS_REQUIRE_SUPERVISOR="1", NSS_GATE_WAIT_MAX_S="120")
        r = subprocess.run(worker_cmd(t.dir), env=env, capture_output=True, text=True, timeout=300)
        c = queue_counts(t.dir)
        gp.terminate()
        check("R2b", "the campaign keeps running when the Mac (the former source of SUPERVISOR_OK) is off",
              "PASS" if c.get("completed") == 3 else "FAIL",
              f"worker behind the real gate (NSS_REQUIRE_SUPERVISOR=1) with the guardian as the only heartbeat source: queue {c}; "
              "remote_run.sh writes QUEUE_DONE only with no job left (else QUEUE_INCOMPLETE)",
              "guardian started by remote_run.sh must be shown alive after SSH closes (acceptance A3-A4)")
    finally:
        import shutil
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
    # ---------------------------------------------------------------- 4-7 simulated: unit scenarios of the unattended module
    u = subprocess.run([PY, "-W", "ignore", "-m", "unittest", "-v", "tests.factory.test_unattended"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    out = u.stderr + u.stdout
    def grp(prefix):
        names = [l for l in out.splitlines() if prefix in l and "..." in l]
        return bool(names) and all(l.rstrip().endswith("ok") for l in names), len(names)
    ok_all = u.returncode == 0
    d_ok, nd = grp("Decide"); p_ok, np_ = grp("Plan"); s_ok, ns = grp("Store"); g_ok, ng = grp("Guardian"); r_ok, nr = grp("Recover"); e_ok, ne = grp("EndToEnd")
    check("R4", "budget control (2 USD reserve, campaign limit, max duration) is enforced without the Mac",
          "PASS" if ok_all and d_ok and p_ok else "FAIL",
          f"instance_watchdog.py decides from an absolute t_end and a spend cap computed at creation (balance, 2 USD reserve, campaign limit): "
          f"{nd} decision + {np_} plan scenarios (each limit can bind; reserve never planned away; restart past t_end shuts down at once)",
          "the instance clock and billing must agree with the plan: acceptance A7/A8")
    check("R5", "results and checkpoints are backed up to external storage that outlives the instance and the Mac, with verification",
          "PASS" if ok_all and s_ok else "FAIL",
          f"external_store.py (B2 CLI; directory in tests): incremental, server sha1 checked at upload, manifest uploaded last, sha256 verified at "
          f"recovery; {ns} scenarios incl. tampering and partial push; B2Store exercised once against the real bucket from the Mac (6 files, verified)",
          "the instance needs its own write-capable key and the b2 CLI: acceptance A1")
    check("R6b", "the instance releases itself when the campaign ends or a limit is reached, with the Mac off",
          "PASS" if ok_all and g_ok else "FAIL",
          f"guardian sequence STOP_NEW -> worker grace -> final verified push -> destroy (stop if the push is unverified) -> retry release: {ng} scenarios",
          "CONTAINER_API_KEY / CONTAINER_ID are NOT verified: acceptance A1; until then release may fail and the instance keep billing")
    check("R7", "after switching the Mac on again, one command retrieves and verifies the campaign results",
          "PASS" if ok_all and r_ok and e_ok else "FAIL",
          f"vast_recover.py: RECOVERED / PARTIAL / FAILED verdicts ({nr} scenarios) and an end-to-end toy campaign with no Mac heartbeat "
          f"(worker -> guardian push -> release -> recovery from the bucket alone: {ne} scenario)",
          "acceptance A9 with the real bucket and a real instance")
    bad = [r for r in RESULTS if r[2] != "PASS"]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} PASS; not passing: {[r[0] for r in bad]}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    import shutil  # noqa: F401
    main()
