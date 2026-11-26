"""Recover a campaign after the Mac was switched off: one command, read-only unless --destroy is given.

    python scripts/factory/vast/vast_recover.py --campaign n3_pilot_c10 --instance 62023119 [--b2 | --dir PATH] [--destroy]

1. downloads everything under <campaign>/instance_<id>/ from the external store and verifies it against the manifest
   (sha256 of every file, manifest uploaded last);
2. reads the recovered queue: completed / pending / failed jobs and the result files present;
3. asks vast.ai whether the instance still exists (and bills) and what the account balance is;
4. writes data/factory/vast/recovery_<campaign>_<id>.json and prints a verdict:
   RECOVERED (all jobs, verified), PARTIAL (what is missing), or FAILED.
--destroy only acts on an instance that still exists AND only after a verified recovery (same rule as vast_ctl destroy).
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def queue_report(dest, campaign):
    qp = os.path.join(dest, "queue", f"{campaign}.sqlite")
    if not os.path.exists(qp):
        return None
    db = sqlite3.connect(f"file:{qp}?mode=ro", uri=True)
    c = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    pending = [r[0] for r in db.execute("SELECT job_id FROM jobs WHERE status != 'completed' ORDER BY job_id")]
    total = sum(c.values())
    db.close()
    return {"counts": c, "total": total, "pending_jobs": pending}


def set_aside_wal(dest, manifest):
    """The stored queue is a consistent snapshot: a -wal / -shm left in dest by an earlier sync_pull belongs to another copy
    and makes SQLite report a malformed image. Those not listed in the manifest are moved to dest/stale_wal."""
    qdir, moved = os.path.join(dest, "queue"), []
    for n in sorted(os.listdir(qdir)) if os.path.isdir(qdir) else []:
        if n.endswith(("-wal", "-shm")) and f"queue/{n}" not in manifest["files"]:
            os.makedirs(os.path.join(dest, "stale_wal"), exist_ok=True)
            shutil.move(os.path.join(qdir, n), os.path.join(dest, "stale_wal", n))
            moved.append(n)
    return moved


def vast_state(instance, vastai):
    """(exists, balance) from the CLI; (None, None) when it cannot be asked (never guesses)."""
    try:
        r = subprocess.run([vastai, "show", "instances", "--raw"], capture_output=True, text=True, timeout=60)
        inst = json.loads(r.stdout or "[]")
        exists = any(int(i["id"]) == int(instance) for i in inst)
        u = json.loads(subprocess.run([vastai, "show", "user", "--raw"], capture_output=True, text=True, timeout=60).stdout)
        return exists, round(float(u.get("credit") or 0) + float(u.get("balance") or 0), 2)
    except Exception:  # noqa: BLE001
        return None, None


def recover(campaign, instance, store, dest, vastai, now=None, skip=()):
    from external_store import pull
    ok, msg, man = pull(store, f"{campaign}/instance_{instance}", dest, skip=skip)
    rep = {"campaign": campaign, "instance": instance, "at": now or time.time(), "backup_verified": ok, "backup": msg}
    if man:
        set_aside_wal(dest, man)
    q = queue_report(dest, campaign) if man else None
    rep["queue"] = q
    n_res = sum(r.startswith("results/") and r.endswith(".json") for r in (man or {}).get("files", {}))
    rep["skipped"] = list(skip)
    rep["result_files"] = n_res
    rep["instance_exists"], rep["balance_usd"] = vast_state(instance, vastai)
    done = os.path.join(dest, "WATCHDOG_DONE.json")
    rep["watchdog_done"] = json.load(open(done)) if os.path.exists(done) else None
    if not ok or q is None:
        rep["verdict"] = "FAILED"
    elif q["counts"].get("completed", 0) == q["total"] and n_res >= q["total"]:
        rep["verdict"] = "RECOVERED"
    else:
        rep["verdict"] = "PARTIAL"
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--dir", default=None, help="directory standing in for the bucket (tests)")
    ap.add_argument("--creds", default="~/.config/b2/credentials")
    ap.add_argument("--account-info", default="~/.config/b2/account_info")
    ap.add_argument("--vastai", default=os.path.expanduser("~/.venvs/vastai/bin/vastai"))
    ap.add_argument("--destroy", action="store_true")
    ap.add_argument("--with-checkpoints", action="store_true", help="also download the checkpoints (GBs; only needed to resume jobs); the default skips them")
    a = ap.parse_args()
    from external_store import B2Store, DirStore, load_creds
    store = DirStore(a.dir) if a.dir else B2Store(load_creds(a.creds), account_info=a.account_info)
    dest = os.path.join(ROOT, "data", "factory", "vast", f"instance_{a.instance}")
    rep = recover(a.campaign, a.instance, store, dest, a.vastai, skip=() if a.with_checkpoints else ("checkpoints/",))
    if a.destroy and rep["instance_exists"] and rep["verdict"] in ("RECOVERED", "PARTIAL") and rep["backup_verified"]:
        r = subprocess.run([sys.executable, os.path.join(HERE, "vast_ctl.py"), "destroy", "--instance", str(a.instance),
                            "--backup-verified", os.path.join(dest, "BACKUP_MANIFEST.json"), "--execute"], capture_output=True, text=True)
        rep["destroy"] = (r.stdout + r.stderr).strip()[-300:]
    out = os.path.join(ROOT, "data", "factory", "vast", f"recovery_{a.campaign}_{a.instance}.json")
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("verdict", "backup_verified", "backup", "result_files", "instance_exists", "balance_usd")}))
    if rep["queue"]:
        print("queue:", rep["queue"]["counts"], "pending:", rep["queue"]["pending_jobs"][:5])
    if rep["instance_exists"]:
        print("WARNING: the instance still exists (and may be billing). Re-run with --destroy once the backup is verified.")
    sys.exit(0 if rep["verdict"] == "RECOVERED" else 1)


if __name__ == "__main__":
    main()
