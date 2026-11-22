"""Portable worker: --provider local | vastai (the provider only supplies paths and the instance identity).

    python scripts/factory/run_worker.py --campaign dry0 --device cpu --max-jobs 3 [--allow-dirty]
"""
import argparse
import os
import socket
import time

from _common import paths

from benchmark_factory.scheduler.gate import gate_state
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.worker import run_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--provider", choices=("local", "vastai"), default="local")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-jobs", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="test hook: simulate a crash")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    worker = f"{socket.gethostname()}:{os.getpid()}"
    t0, n = time.time(), 0
    base = os.path.dirname(p["queue"])
    waited = 0.0
    while n < a.max_jobs and (a.max_hours is None or time.time() - t0 < 3600 * a.max_hours):
        state, why = gate_state(base)             # budget gate: only decides about CLAIMING a new job
        if state == "stop":
            print("gate: stop,", why, flush=True)
            break
        if state == "wait":
            if waited >= float(os.environ.get("NSS_GATE_WAIT_MAX_S", 3600)):
                print("gate: waited too long,", why, flush=True)
                break
            print("gate: waiting,", why, flush=True)
            time.sleep(30)
            waited += 30
            continue
        waited = 0.0
        out = run_one(q, worker, p, device=a.device, allow_dirty=a.allow_dirty, stop_after_epoch=a.stop_after_epoch,
                      provider=a.provider)
        if out is None:
            break
        print(*out, flush=True)
        n += 1
    print("counts", q.counts(a.campaign))


if __name__ == "__main__":
    main()
