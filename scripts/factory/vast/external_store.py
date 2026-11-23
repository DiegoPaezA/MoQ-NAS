"""External, verifiable storage for a campaign (Backblaze B2 through the official `b2` CLI, or a directory for tests).

Used on the instance (push, by the watchdog) and on the Mac (pull + verify, by vast_recover.py). The instance only needs a
write-capable key; verification of what is stored happens at recovery against the manifest that is uploaded last.

    python external_store.py push --root data/factory --prefix n3_pilot_c10/instance_123 [--dir /path | --b2]
    python external_store.py pull --dest data/factory/vast/instance_123 --prefix n3_pilot_c10/instance_123 [--dir /path | --b2]

B2 credentials: KEY=VALUE file (B2_KEY_ID, B2_APP_KEY, B2_BUCKET) read from --creds, never printed, never in argv.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

KEEP_DIRS = ("results", "queue", "probes")
EXTRA_FILES = ("PREFLIGHT.json", "WATCHDOG.json", "WATCHDOG_DONE.json", "watchdog.jsonl", "BACKUP_MANIFEST.json")
MANIFEST_KEY = "EXTERNAL_MANIFEST.json"


def _hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256(path):
    return _hash(path, "sha256")


def sha1(path):
    return _hash(path, "sha1")


# ------------------------------------------------------------------ stores
class StoreError(RuntimeError):
    pass


class DirStore:
    """A directory standing in for the bucket (tests, rehearsals)."""

    def __init__(self, root):
        self.root = root

    def put(self, local, key):
        dest = os.path.join(self.root, key)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(local, dest)
        return sha1(dest)               # what the server reports for the stored object

    def get(self, key, local):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        shutil.copyfile(os.path.join(self.root, key), local)

    def list(self, prefix):
        base = os.path.join(self.root, prefix)
        return sorted(os.path.relpath(os.path.join(d, n), self.root) for d, _, ns in os.walk(base) for n in ns)


def load_creds(path):
    out = {}
    for line in open(os.path.expanduser(path)):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    missing = [k for k in ("B2_KEY_ID", "B2_APP_KEY", "B2_BUCKET") if not out.get(k)]
    if missing:
        raise StoreError(f"credentials file lacks {missing}")
    return out


class B2Store:
    def __init__(self, creds, cli=None, account_info=None):
        self.bucket = creds["B2_BUCKET"]
        self.cli = cli or shutil.which("b2") or os.path.expanduser("~/.venvs/b2/bin/b2")
        self.env = dict(os.environ, B2_APPLICATION_KEY_ID=creds["B2_KEY_ID"], B2_APPLICATION_KEY=creds["B2_APP_KEY"])
        if account_info:
            self.env["B2_ACCOUNT_INFO"] = os.path.expanduser(account_info)

    def _run(self, *args, timeout=600):
        r = subprocess.run([self.cli, *args], env=self.env, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise StoreError(f"b2 {' '.join(args[:2])} failed (rc {r.returncode}): {r.stderr.strip()[-200:]}")
        return r.stdout

    def put(self, local, key):
        out = self._run("file", "upload", "--no-progress", "--quiet", self.bucket, local, key)
        try:
            info = json.loads(out[out.index("{"):])
        except (ValueError, json.JSONDecodeError):
            raise StoreError("b2 upload gave no JSON answer") from None
        return info.get("contentSha1")

    def get(self, key, local):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        self._run("file", "download", "--no-progress", "--quiet", f"b2://{self.bucket}/{key}", local)

    def list(self, prefix):
        out = self._run("ls", "--recursive", "--json", f"b2://{self.bucket}/{prefix}/")
        return sorted(f["fileName"] for f in json.loads(out or "[]"))


# ------------------------------------------------------------------ what is stored
def snapshot_queue(root, tmp):
    """Consistent copies of the live SQLite queues (WAL) via the backup API."""
    out = {}
    qdir = os.path.join(root, "queue")
    for n in sorted(os.listdir(qdir)) if os.path.isdir(qdir) else []:
        p = os.path.join(qdir, n)
        if n.endswith(".sqlite"):
            dst = os.path.join(tmp, "queue", n)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            src, db = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30), None
            db = sqlite3.connect(dst)
            src.backup(db)
            db.close(); src.close()
            out[f"queue/{n}"] = dst
        elif os.path.isfile(p) and not n.endswith(("-wal", "-shm")):
            out[f"queue/{n}"] = p
    return out


def select_files(root, tmp, checkpoints=True):
    """relative path -> absolute path. Results, queue (snapshot), probes, provenance/logs and the last checkpoint of every
    job that has no result yet (what is needed to resume elsewhere). Checkpoints of finished jobs are not deliverables."""
    files = {}
    for sub in ("results", "probes"):
        for d, _, names in os.walk(os.path.join(root, sub)):
            for n in sorted(names):
                files[os.path.relpath(os.path.join(d, n), root)] = os.path.join(d, n)
    files.update(snapshot_queue(root, tmp))
    for n in EXTRA_FILES:
        if os.path.isfile(os.path.join(root, n)):
            files[n] = os.path.join(root, n)
    for log in (os.path.join(root, "..", "..", "..", "remote_run.log"), "/workspace/remote_run.log"):
        if os.path.isfile(log):
            files["remote_run.log"] = os.path.abspath(log)
            break
    # real layout: results/<job_id>/<attempt>/result.json -> a job has a result when its folder holds a result.json
    done = {j for j in (os.listdir(os.path.join(root, "results")) if os.path.isdir(os.path.join(root, "results")) else [])
            if any("result.json" in ns for _, _, ns in os.walk(os.path.join(root, "results", j)))}
    cdir = os.path.join(root, "checkpoints")
    for job in sorted(os.listdir(cdir)) if (checkpoints and os.path.isdir(cdir)) else []:
        last = os.path.join(cdir, job, "last.pt")
        if job not in done and os.path.isfile(last):
            files[f"checkpoints/{job}/last.pt"] = last
    return files


def push(root, store, prefix, state_path=None, now=None, checkpoints=True):
    """Incremental upload. Returns {"ok": bool, "uploaded": n, "skipped": n, "failed": [...], "n_files": n}.
    ok means: every selected file is stored AND the server-reported sha1 equals the local sha1, and the manifest (uploaded
    last) is stored too. Files already pushed with the same sha256 are skipped (state_path)."""
    state = {}
    if state_path and os.path.exists(state_path):
        state = json.load(open(state_path))
    failed, up, skip, manifest = [], 0, 0, {}
    with tempfile.TemporaryDirectory() as tmp:
        files = select_files(root, tmp, checkpoints=checkpoints)
        for rel, path in sorted(files.items()):
            s256, s1 = sha256(path), sha1(path)
            manifest[rel] = {"sha256": s256, "sha1": s1, "bytes": os.path.getsize(path)}
            if state.get(rel) == s256:
                skip += 1
                continue
            try:
                got = store.put(path, f"{prefix}/{rel}")
            except Exception as e:  # noqa: BLE001
                failed.append({"file": rel, "error": str(e)[:200]})
                continue
            if got != s1:
                failed.append({"file": rel, "error": f"server sha1 {got} != local {s1}"})
                continue
            state[rel] = s256
            up += 1
        man = {"pushed_at": now or time.time(), "prefix": prefix, "files": manifest, "complete": not failed}
        mp = os.path.join(tmp, MANIFEST_KEY)
        json.dump(man, open(mp, "w"), indent=1)
        try:
            if store.put(mp, f"{prefix}/{MANIFEST_KEY}") != sha1(mp):
                failed.append({"file": MANIFEST_KEY, "error": "server sha1 differs"})
        except Exception as e:  # noqa: BLE001
            failed.append({"file": MANIFEST_KEY, "error": str(e)[:200]})
    if state_path:
        json.dump(state, open(state_path, "w"))
    return {"ok": not failed, "uploaded": up, "skipped": skip, "failed": failed, "n_files": len(manifest)}


def pull(store, prefix, dest, skip=()):
    """Download what is under prefix and verify it against the manifest. Returns (ok, message, manifest).

    ``skip``: relative prefixes not downloaded (e.g. ("checkpoints/",): the weights are only needed to resume a job and
    can weigh GBs, while the results weigh MBs). A file already in ``dest`` whose sha256 matches the manifest is not
    downloaded again, so an interrupted pull resumes. Skipped files are reported, never silently counted as verified."""
    keys = store.list(prefix)
    mk = f"{prefix}/{MANIFEST_KEY}"
    if mk not in keys:
        return False, f"no {MANIFEST_KEY} under {prefix} (nothing was ever fully pushed)", None
    store.get(mk, os.path.join(dest, MANIFEST_KEY))
    man = json.load(open(os.path.join(dest, MANIFEST_KEY)))
    skipped = 0
    for k in keys:
        rel = os.path.relpath(k, prefix)
        if rel == MANIFEST_KEY:
            continue
        if rel not in man["files"]:            # stale object of an earlier push (e.g. the checkpoint of a job finished since)
            continue
        if any(rel.startswith(x) for x in skip):
            skipped += 1
            continue
        loc = os.path.join(dest, rel)
        if rel in man["files"] and os.path.isfile(loc) and sha256(loc) == man["files"][rel]["sha256"]:
            continue
        store.get(k, loc)
    want = {rel: v for rel, v in man["files"].items() if not any(rel.startswith(x) for x in skip)}
    bad = [rel for rel, v in want.items() if not os.path.isfile(os.path.join(dest, rel)) or sha256(os.path.join(dest, rel)) != v["sha256"]]
    n_res = sum(r.startswith("results/") and r.endswith(".json") for r in want)
    ok = not bad and man.get("complete", False)
    note = f", {skipped} files NOT downloaded ({'/'.join(skip)})" if skipped else ""
    return ok, f"{len(want)} files verified, {n_res} result files, {len(bad)} missing/different{'' if man.get('complete') else ', manifest INCOMPLETE'}{note}", man


def make_store(args):
    if args.dir:
        return DirStore(args.dir)
    return B2Store(load_creds(args.creds), account_info=args.account_info)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("push", "pull"):
        s = sub.add_parser(n)
        s.add_argument("--prefix", required=True)
        s.add_argument("--dir")
        s.add_argument("--creds", default="~/.config/b2/credentials")
        s.add_argument("--account-info", default=None)
    sub.choices["push"].add_argument("--root", required=True)
    sub.choices["push"].add_argument("--state", default=None)
    sub.choices["pull"].add_argument("--dest", required=True)
    a = ap.parse_args()
    store = make_store(a)
    if a.cmd == "push":
        r = push(a.root, store, a.prefix, a.state)
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)
    ok, msg, _ = pull(store, a.prefix, a.dest)
    print(("OK " if ok else "FAIL ") + msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
