"""Gate that decides whether a worker may CLAIM A NEW JOB (never interrupts a running one).

Files live in the factory data root (``data/factory`` locally, ``/workspace/moqnas/data/factory`` on vast.ai):

- ``STOP_NEW``: written by the budget supervisor (or the author). Present -> "stop": no new job is claimed.
- ``SUPERVISOR_OK``: touched by the supervisor after every cycle in which the vast.ai API answered and every budget
  limit holds. It is only required when ``NSS_REQUIRE_SUPERVISOR=1`` (set for vast.ai runs): if it is missing or
  older than ``NSS_SUPERVISOR_TTL_S`` (default 1800 s) the gate answers "wait", i.e. nobody can verify the budget
  (API down, supervisor not running) and no new training starts. The mtime is read on the same machine, so there is
  no clock skew between the Mac and the instance.
"""
import os
import time

STOP_FILE = "STOP_NEW"
OK_FILE = "SUPERVISOR_OK"


def gate_state(base, env=None, now=None):
    """-> (state, reason) with state in {"open", "stop", "wait"}."""
    env = os.environ if env is None else env
    if os.path.exists(os.path.join(base, STOP_FILE)):
        return "stop", f"{STOP_FILE} present"
    if str(env.get("NSS_REQUIRE_SUPERVISOR", "0")) == "1":
        p = os.path.join(base, OK_FILE)
        ttl = float(env.get("NSS_SUPERVISOR_TTL_S", 1800))
        if not os.path.exists(p):
            return "wait", f"{OK_FILE} missing (budget not verified)"
        age = (now or time.time()) - os.path.getmtime(p)
        if age > ttl:
            return "wait", f"{OK_FILE} is {age:.0f} s old (> {ttl:.0f} s): budget not verified"
    return "open", ""
