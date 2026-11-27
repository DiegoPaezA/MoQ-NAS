"""Local job queue: SQLite in WAL mode, one writer per database (evaluation_manifest_schema.md §3).

job_id = eval_id, so enqueueing is idempotent by contract. Every status change is appended to ``events``
(traceability). A running job whose heartbeat is older than its lease returns to ``queued``; its checkpoint is
kept. A completed job runs again only with ``force``, which is recorded.
"""
import json
import sqlite3
import time

from .. import ids, schemas

CAMPAIGN_KINDS = ("labeling", "dry_run")


class QueueError(Exception):
    pass


class Queue:
    def __init__(self, path, lease_s=600, max_attempts=3):
        self.path, self.lease_s, self.max_attempts = path, int(lease_s), int(max_attempts)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS campaigns(name TEXT PRIMARY KEY, role TEXT NOT NULL, kind TEXT NOT NULL,
                                                 created_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, campaign TEXT NOT NULL, status TEXT NOT NULL,
                attempt INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL, priority INTEGER NOT NULL,
                job_json TEXT NOT NULL, job_hash TEXT NOT NULL, worker_id TEXT, heartbeat_at REAL,
                result_path TEXT, cause TEXT, force_requested INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, updated_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, ts REAL,
                from_status TEXT, to_status TEXT, worker_id TEXT, attempt INTEGER, detail TEXT);
        """)

    # ------------------------------------------------------------------ helpers
    def _tx(self):
        self.db.execute("BEGIN IMMEDIATE")

    def _event(self, job_id, frm, to, worker=None, attempt=None, detail="", now=None):
        self.db.execute("INSERT INTO events(job_id, ts, from_status, to_status, worker_id, attempt, detail) "
                        "VALUES (?,?,?,?,?,?,?)", (job_id, now or time.time(), frm, to, worker, attempt, detail))

    def _row(self, job_id):
        cur = self.db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,))
        r = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], r)) if r else None

    # ------------------------------------------------------------------ campaigns and jobs
    def create_campaign(self, name, role, kind):
        if role not in schemas.SPLIT_ROLES or kind not in CAMPAIGN_KINDS:
            raise QueueError("campaign role must be D or C and kind labeling or dry_run")
        r = self.db.execute("SELECT role, kind FROM campaigns WHERE name=?", (name,)).fetchone()
        if r is None:
            self.db.execute("INSERT INTO campaigns VALUES (?,?,?,?)", (name, role, kind, time.time()))
        elif tuple(r) != (role, kind):
            raise QueueError(f"campaign {name} exists with role/kind {tuple(r)}")

    def campaign(self, name):
        r = self.db.execute("SELECT role, kind FROM campaigns WHERE name=?", (name,)).fetchone()
        if r is None:
            raise QueueError(f"unknown campaign {name}")
        return {"role": r[0], "kind": r[1]}

    def enqueue(self, job, protocol_status, synthetic, priority=0, now=None):
        schemas.require(schemas.validate_job(job), "job")
        c = self.campaign(job["campaign"])
        if c["role"] != job["campaign_role"]:
            raise QueueError("job campaign_role differs from the campaign")
        if c["kind"] == "labeling" and (protocol_status != "frozen" or synthetic):
            raise QueueError("labeling campaigns accept only frozen protocols and real datasets")
        now = now or time.time()
        h = ids.sha256_hex(ids.canonical_json(job))[:16]
        self._tx()
        try:
            old = self._row(job["job_id"])
            if old is not None:
                self.db.execute("COMMIT")
                if old["job_hash"] != h:
                    raise QueueError(f"job {job['job_id']} already queued with a different content")
                return False
            self.db.execute("INSERT INTO jobs(job_id, campaign, status, max_attempts, priority, job_json, job_hash, "
                            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                            (job["job_id"], job["campaign"], "queued", self.max_attempts, int(priority),
                             ids.canonical_json(job), h, now, now))
            self._event(job["job_id"], "planned", "queued", now=now)
            self.db.execute("COMMIT")
            return True
        except Exception:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def expire_leases(self, now=None):
        now = now or time.time()
        self._tx()
        rows = self.db.execute("SELECT job_id, worker_id, attempt FROM jobs WHERE status='running' AND "
                               "heartbeat_at < ?", (now - self.lease_s,)).fetchall()
        for jid, w, a in rows:
            self.db.execute("UPDATE jobs SET status='queued', worker_id=NULL, updated_at=? WHERE job_id=?", (now, jid))
            self._event(jid, "running", "queued", w, a, "lease_expired", now)
        self.db.execute("COMMIT")
        return [r[0] for r in rows]

    def release_running(self, campaign, reason, now=None):
        """Return every running job of ``campaign`` to the queue without waiting for its lease. Only for a caller that
        knows no worker is alive (e.g. the single runner of a machine after a restart); checkpoints are kept."""
        now = now or time.time()
        self._tx()
        rows = self.db.execute("SELECT job_id, worker_id, attempt FROM jobs WHERE status='running' AND campaign=?",
                               (campaign,)).fetchall()
        for jid, w, a in rows:
            self.db.execute("UPDATE jobs SET status='queued', worker_id=NULL, updated_at=? WHERE job_id=?", (now, jid))
            self._event(jid, "running", "queued", w, a, reason, now)
        self.db.execute("COMMIT")
        return [r[0] for r in rows]

    def claim(self, worker_id, now=None):
        now = now or time.time()
        self.expire_leases(now)
        self._tx()
        r = self.db.execute("SELECT job_id, attempt FROM jobs WHERE status='queued' "
                            "ORDER BY priority DESC, created_at, job_id LIMIT 1").fetchone()
        if r is None:
            self.db.execute("COMMIT")
            return None
        jid, att = r[0], r[1] + 1
        self.db.execute("UPDATE jobs SET status='running', worker_id=?, heartbeat_at=?, attempt=?, updated_at=? "
                        "WHERE job_id=?", (worker_id, now, att, now, jid))
        self._event(jid, "queued", "running", worker_id, att, now=now)
        self.db.execute("COMMIT")
        row = self._row(jid)
        job = json.loads(row["job_json"])
        return {"job": job, "attempt": att, "force": bool(row["force_requested"])}

    def _owned(self, job_id, worker_id):
        row = self._row(job_id)
        if row is None or row["status"] != "running" or row["worker_id"] != worker_id:
            raise QueueError(f"job {job_id} is not running under worker {worker_id}")
        return row

    def heartbeat(self, job_id, worker_id, now=None):
        self._owned(job_id, worker_id)
        self.db.execute("UPDATE jobs SET heartbeat_at=? WHERE job_id=?", (now or time.time(), job_id))

    def complete(self, job_id, worker_id, result_path, now=None):
        now = now or time.time()
        self._tx()
        row = self._owned(job_id, worker_id)
        self.db.execute("UPDATE jobs SET status='completed', result_path=?, cause=NULL, force_requested=0, "
                        "updated_at=? WHERE job_id=?", (result_path, now, job_id))
        self._event(job_id, "running", "completed", worker_id, row["attempt"], result_path, now)
        self.db.execute("COMMIT")

    def fail(self, job_id, worker_id, cause, final, detail="", now=None):
        now = now or time.time()
        self._tx()
        row = self._owned(job_id, worker_id)
        if final or row["attempt"] >= row["max_attempts"]:
            to = "failed_final"
        else:
            to = "queued"
            self._event(job_id, "running", "failed_retryable", worker_id, row["attempt"], f"{cause}: {detail}", now)
        self.db.execute("UPDATE jobs SET status=?, cause=?, worker_id=NULL, updated_at=? WHERE job_id=?",
                        (to, cause, now, job_id))
        self._event(job_id, "running" if to == "failed_final" else "failed_retryable", to, worker_id,
                    row["attempt"], f"{cause}: {detail}", now)
        self.db.execute("COMMIT")
        return to

    def force(self, job_id, reason, now=None):
        now = now or time.time()
        row = self._row(job_id)
        if row is None or row["status"] not in ("completed", "failed_final"):
            raise QueueError("only completed or failed_final jobs can be forced")
        self.db.execute("UPDATE jobs SET status='queued', force_requested=1, updated_at=? WHERE job_id=?",
                        (now, job_id))
        self._event(job_id, row["status"], "queued", None, row["attempt"], f"force: {reason}", now)

    def status(self, job_id):
        return self._row(job_id)

    def counts(self, campaign=None):
        q = "SELECT status, COUNT(*) FROM jobs" + (" WHERE campaign=?" if campaign else "") + " GROUP BY status"
        return dict(self.db.execute(q, (campaign,) if campaign else ()).fetchall())

    def events(self, job_id):
        return self.db.execute("SELECT from_status, to_status, worker_id, attempt, detail FROM events "
                               "WHERE job_id=? ORDER BY id", (job_id,)).fetchall()

    def jobs(self, campaign=None, status=None):
        q, a = "SELECT job_json, status, attempt, result_path FROM jobs WHERE 1=1", []
        if campaign:
            q, a = q + " AND campaign=?", a + [campaign]
        if status:
            q, a = q + " AND status=?", a + [status]
        return [(json.loads(j), s, at, rp) for j, s, at, rp in self.db.execute(q + " ORDER BY job_id", a)]

    def close(self):
        self.db.close()
