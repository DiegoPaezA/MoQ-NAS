"""Unattended execution of one queue on a shared server with one GPU, able to resume after power cuts.

    python scripts/factory/server/unattended_runner.py start  --campaign C --gpu 0     # install the autostart and launch
    python scripts/factory/server/unattended_runner.py status --campaign C
    python scripts/factory/server/unattended_runner.py stop   --campaign C             # no new job; autostart removed
    python scripts/factory/server/unattended_runner.py run    --campaign C --gpu 0     # the loop itself (used by cron)

Recovery: cron launches ``run`` at boot and every 10 minutes; a file lock keeps a single copy. On start the loop removes
interrupted temporary files, sets unreadable checkpoints aside and returns orphaned jobs to the queue; a job then
continues from its last epoch checkpoint. One worker process per job; it starts only when the GPU is free and there is disk
space, so a busy GPU costs waiting time and never an attempt. When the queue is finished the autostart removes itself.
"""
import argparse
import fcntl
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _common import FACTORY, ROOT  # noqa: E402

from benchmark_factory.io import atomic_write_json  # noqa: E402
from benchmark_factory.scheduler.queue import Queue  # noqa: E402

GPU_BUSY_MIB = 2000          # memory used by others above which no job starts
MIN_FREE_GB = 3.0
HUNG_S = 1800                # a running job without an epoch heartbeat for this long is killed and resumed
WAIT_S = 120
CRON_MINUTES = 10


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def files(base, campaign):
    d = os.path.join(base, "runner")
    return {"queue": os.path.join(base, "queue", f"{campaign}.sqlite"), "dir": d,
            "lock": os.path.join(d, f"{campaign}.lock"), "log": os.path.join(d, f"{campaign}.log"),
            "status": os.path.join(d, f"{campaign}.status.json"), "done": os.path.join(d, f"{campaign}.done"),
            "stop": os.path.join(base, "STOP_NEW")}


def pending(counts):
    return counts.get("queued", 0) + counts.get("running", 0)


def decide(counts, stop, free_gb, gpu_used_mib):
    """-> (action, reason), action in {"done", "stop", "wait", "run"}."""
    if not pending(counts):
        return "done", "no queued or running job"
    if stop:
        return "stop", "STOP_NEW present"
    if free_gb < MIN_FREE_GB:
        return "wait", f"only {free_gb:.1f} GB free"
    if gpu_used_mib is None:
        return "wait", "the GPU does not answer"
    if gpu_used_mib > GPU_BUSY_MIB:
        return "wait", f"GPU in use by others ({gpu_used_mib} MiB)"
    return "run", ""


def gpu_used_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60)
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def clean_temporaries(base):
    """Temporary files left by a power cut in the middle of an atomic write (the previous version is intact)."""
    found = glob.glob(os.path.join(base, "checkpoints", "*", ".tmp-*")) + glob.glob(os.path.join(base, "results", "*", "*", ".tmp-*"))
    for f in found:
        os.unlink(f)
    return len(found)


def set_aside_unreadable(base, job_ids, loader):
    """A checkpoint that cannot be read is renamed (never deleted); that job restarts from zero instead of failing."""
    bad = []
    for j in job_ids:
        path = os.path.join(base, "checkpoints", j, "last.pt")
        if os.path.exists(path):
            try:
                loader(path)
            except Exception as e:  # noqa: BLE001
                os.replace(path, f"{path}.unreadable-{int(time.time())}")
                bad.append((j, f"{type(e).__name__}: {e}"))
    return bad


def _torch_load(path):
    import torch
    torch.load(path, map_location="cpu", weights_only=False)


def worker_command(base, campaign):
    return [sys.executable, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", campaign, "--device",
            "cuda", "--max-jobs", "1", "--gpu-loader", "--base", base]


def parity_command(base, protocol, dataset):
    return [sys.executable, os.path.join(ROOT, "scripts", "factory", "loader_parity.py"), "--device", "cuda", "--protocol",
            protocol, "--dataset", dataset, "--base", base]


def hung(queue, campaign, now):
    rows = queue.db.execute("SELECT job_id, heartbeat_at FROM jobs WHERE campaign=? AND status='running'", (campaign,)).fetchall()
    return [j for j, h in rows if h is not None and now - h > HUNG_S]


def write_status(f, queue, campaign, state, reason):
    c = queue.counts(campaign)
    atomic_write_json(f["status"], {"campaign": campaign, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "state": state,
                                    "reason": reason, "counts": c})


def run_loop(base, campaign, gpu, launch=None, gpu_probe=gpu_used_mib, sleep=time.sleep, free_gb=None,
             checkpoint_loader=_torch_load, prepare=None, max_cycles=None, poll_s=30):
    """Returns the final action ("done" / "stop" / "wait" when ``max_cycles`` ran out), or "locked"."""
    f = files(base, campaign)
    os.makedirs(f["dir"], exist_ok=True)
    lock = open(f["lock"], "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return "locked"
    try:
        q = Queue(f["queue"])
        free_gb = free_gb or (lambda: shutil.disk_usage(base).free / 1e9)
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
               "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"), "PYTHONDONTWRITEBYTECODE": "1"}
        launch = launch or (lambda: subprocess.Popen(worker_command(base, campaign), env=env))
        orphans = q.release_running(campaign, "runner restart")           # we hold the lock: no worker of ours is alive
        pend = [j["job_id"] for j, s, _, _ in q.jobs(campaign) if s == "queued"]
        log("start:", q.counts(campaign), "| orphaned jobs re-queued:", len(orphans), "| temporaries removed:", clean_temporaries(base))
        for j, why in set_aside_unreadable(base, pend, checkpoint_loader):
            log("unreadable checkpoint set aside, job restarts from zero:", j, why)
        prepared, failures, cycle, last_reason = False, 0, 0, None
        while True:
            action, why = decide(q.counts(campaign), os.path.exists(f["stop"]), free_gb(), gpu_probe(gpu))
            write_status(f, q, campaign, action, why)
            if action == "done":
                atomic_write_json(f["done"], {"counts": q.counts(campaign), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                log("finished:", q.counts(campaign))
                return action
            if action == "stop":
                log(why)
                return action
            cycle += 1
            if max_cycles is not None and cycle > max_cycles:
                return "wait"
            if action == "wait":
                if why.split(" (")[0] != last_reason:
                    log("waiting:", why)
                    last_reason = why.split(" (")[0]
                sleep(WAIT_S)
                continue
            last_reason = None
            if not prepared:                                              # once per start, with the GPU free
                if prepare is not None:
                    prepare(env)
                else:
                    first = q.jobs(campaign)[0][0]
                    ok = os.path.join(base, "GPU_LOADER_OK")
                    if os.path.exists(ok):
                        os.unlink(ok)
                    subprocess.run(parity_command(base, first["train_protocol_version"], first["dataset_id"]), env=env)
                prepared = True
            done_before = q.counts(campaign).get("completed", 0)
            proc = launch()
            while proc.poll() is None:
                sleep(poll_s)
                if hung(q, campaign, time.time()):
                    log("no progress for", HUNG_S, "s: worker killed")
                    proc.kill()
                    proc.wait()
            q.release_running(campaign, f"worker ended with status {proc.returncode}")
            done = q.counts(campaign).get("completed", 0)
            failures = 0 if done > done_before else failures + 1
            log("worker ended, status", proc.returncode, "|", q.counts(campaign))
            if failures:
                sleep(min(60 * failures, 900))
    finally:
        lock.close()


# --------------------------------------------------------------------------- autostart

def marker(campaign):
    return f"# moqnas-runner:{campaign}"


def crontab_without(text, campaign):
    return "".join(line + "\n" for line in text.splitlines() if not line.endswith(marker(campaign)))


def crontab_with(text, campaign, command):
    t = crontab_without(text, campaign)
    return t + f"@reboot {command} {marker(campaign)}\n*/{CRON_MINUTES} * * * * {command} {marker(campaign)}\n"


def read_crontab():
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    if r.returncode and "no crontab" not in r.stderr:
        raise SystemExit("crontab -l failed, nothing changed: " + r.stderr.strip())
    return r.stdout if r.returncode == 0 else ""


def write_crontab(text):
    subprocess.run(["crontab", "-"], input=text, text=True, check=True)


def launch_line(base, campaign, gpu):
    run = [sys.executable, os.path.abspath(__file__), "run", "--campaign", campaign, "--gpu", str(gpu), "--base", base]
    return " ".join(shlex.quote(x) for x in run) + f" >> {shlex.quote(files(base, campaign)['log'])} 2>&1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("start", "run", "status", "stop"))
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--base", default=FACTORY)
    a = ap.parse_args()
    a.base = os.path.abspath(a.base)
    f = files(a.base, a.campaign)
    if a.command in ("start", "run") and a.gpu is None:
        ap.error("--gpu is required: no GPU is chosen by default")
    if a.command in ("start", "run", "status") and not os.path.exists(f["queue"]):
        sys.exit("no queue: " + f["queue"])
    if a.command == "run":
        if run_loop(a.base, a.campaign, a.gpu) == "done":
            write_crontab(crontab_without(read_crontab(), a.campaign))
            log("autostart removed")
    elif a.command == "start":
        os.makedirs(f["dir"], exist_ok=True)
        if os.path.exists(f["stop"]):
            os.unlink(f["stop"])
        line = launch_line(a.base, a.campaign, a.gpu)
        write_crontab(crontab_with(read_crontab(), a.campaign, line))
        subprocess.Popen(["/bin/sh", "-c", line], start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("started; autostart installed (boot and every", CRON_MINUTES, "min). Log:", f["log"])
    elif a.command == "stop":
        os.makedirs(a.base, exist_ok=True)
        open(f["stop"], "w").close()
        write_crontab(crontab_without(read_crontab(), a.campaign))
        print("no new job will start (the one in progress finishes); autostart removed")
    else:
        q = Queue(f["queue"])
        alive = False
        if os.path.exists(f["lock"]):
            with open(f["lock"], "a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lock, fcntl.LOCK_UN)
                except OSError:
                    alive = True
        last = json.load(open(f["status"])) if os.path.exists(f["status"]) else {}
        walls = []
        for _, s, _, path in q.jobs(a.campaign, "completed"):
            if path and os.path.exists(path):
                walls.append(json.load(open(path))["cost"]["wall_s"])
        c = q.counts(a.campaign)
        print("runner alive:", alive, "| last state:", last.get("state"), last.get("reason"), "| at", last.get("time"))
        print("jobs:", c)
        for j, h, at in q.db.execute("SELECT job_id, heartbeat_at, attempt FROM jobs WHERE status='running'"):
            print(f"running {j}: attempt {at}, last epoch {time.time() - h:.0f} s ago")
        if walls:
            print(f"mean {sum(walls) / len(walls) / 60:.1f} min per job; about {pending(c) * sum(walls) / len(walls) / 3600:.1f} GPU hours left")


if __name__ == "__main__":
    main()
