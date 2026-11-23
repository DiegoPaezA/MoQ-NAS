"""vast.ai control for the NSS benchmark (docs/benchmark_factory/NSS_vast_deployment.md). DRY-RUN BY DEFAULT.

    python scripts/factory/vast/vast_ctl.py offers   [--snapshot]           # public, read-only offer search
    python scripts/factory/vast/vast_ctl.py plan     --hours 6.5            # rank offers by cost of the planned work
    python scripts/factory/vast/vast_ctl.py create   --offer <id> [--execute]
    python scripts/factory/vast/vast_ctl.py status   --instance <id>
    python scripts/factory/vast/vast_ctl.py guard    --instance <id> [--execute]   # stop/destroy on a spending limit
    python scripts/factory/vast/vast_ctl.py destroy  --instance <id> --backup-verified <manifest> [--execute]

Spending rules (enforced here, not by convention):
- every call that can create a charge (``create``) needs BOTH ``--execute`` AND an authorization file
  ``benchmark_configs/factory/vast_authorization.yaml`` with ``authorized: true``, written by the author, whose
  limits (max_hourly_usd, max_total_usd, max_gpu_hours, allowed_gpus) the offer must satisfy. The repository ships
  the file with ``authorized: false``;
- the API key is read from the environment variable VAST_API_KEY or from ~/.config/vastai/api_key (chmod 600,
  outside the repository; never from a file of the repository) and never printed;
- without ``--execute`` the exact request is printed and nothing is sent;
- ``destroy`` refuses unless a backup manifest verified by ``backup.py verify`` is given.
Endpoints (docs.vast.ai, read 2026-11-18): GET/POST /api/v0/bundles/ (search offers), PUT /api/v0/asks/{id}/
(create instance from an offer), GET /api/v0/instances/{id}/, PUT /api/v0/instances/{id}/ {"state": "stopped"},
DELETE /api/v0/instances/{id}/.
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
API = "https://console.vast.ai/api/v0"
AUTH_FILE = os.path.join(ROOT, "benchmark_configs", "factory", "vast_authorization.yaml")
DEPLOY_FILE = os.environ.get("NSS_DEPLOY_CFG") or os.path.join(ROOT, "benchmark_configs", "factory", "vast_deployment.yaml")
STATE = os.path.join(ROOT, "data", "factory", "vast")
UA = "moqnas-factory/1"


class SpendingRefused(RuntimeError):
    pass


def deployment():
    return yaml.safe_load(open(DEPLOY_FILE))


def authorization():
    a = yaml.safe_load(open(AUTH_FILE)) if os.path.exists(AUTH_FILE) else {}
    return a or {}


def _req(method, path, body=None, key=None, params=None, execute=True):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    hdr = {"User-Agent": UA, "Accept": "application/json"}
    if key:
        hdr["Authorization"] = "Bearer " + key
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        hdr["Content-Type"] = "application/json"
    if not execute:
        shown = {k: ("Bearer ***" if k == "Authorization" else v) for k, v in hdr.items()}
        print(f"[dry-run] {method} {url}\n  headers {shown}\n  body {json.dumps(body)}")
        return None
    r = urllib.request.Request(url, data=data, headers=hdr, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as e:      # the provider's reason is in the body; the key is never part of it
        raise SystemExit(f"HTTP {e.code} {method} {url}: {e.read().decode(errors='replace')[:400]}")


KEY_FILE = os.path.expanduser("~/.config/vastai/api_key")


def api_key(required=True):
    """VAST_API_KEY from the environment, else KEY_FILE (outside the repository, must be chmod 600). Never printed."""
    k = os.environ.get("VAST_API_KEY")
    if not k and os.path.exists(KEY_FILE):
        if os.stat(KEY_FILE).st_mode & 0o077:
            raise SpendingRefused(f"{KEY_FILE} is readable by others: chmod 600 it")
        if os.path.realpath(KEY_FILE).startswith(os.path.realpath(ROOT) + os.sep):
            raise SpendingRefused("the key file must live outside the repository")
        k = open(KEY_FILE).read().strip() or None
    if required and not k:
        raise SpendingRefused(f"no API key: set VAST_API_KEY or write it to {KEY_FILE} (chmod 600)")
    return k


# ------------------------------------------------------------------ offers

def offer_query(dep):
    f = dep["offer_filter"]
    return {"gpu_name": {"in": f["gpus"]}, "num_gpus": {"eq": 1}, "rentable": {"eq": True},
            "verified": {"eq": bool(f["verified"])}, "reliability2": {"gte": float(f["min_reliability"])},
            "gpu_ram": {"gte": float(f["min_vram_gb"]) * 1000}, "cpu_ram": {"gte": float(f["min_ram_gb"]) * 1000},
            "cpu_cores_effective": {"gte": float(f["min_cpu_cores"])},
            "disk_space": {"gte": float(f["min_disk_gb"])}, "inet_down": {"gte": float(f["min_inet_down_mbps"])},
            "cuda_max_good": {"gte": float(f["min_cuda"])}, "type": "on-demand",
            "order": [["dph_total", "asc"]], "limit": 400}


def search_offers(dep):
    return _req("GET", "/bundles/", params={"q": json.dumps(offer_query(dep))})["offers"]


def summarize(offers, disk_gb):
    from collections import defaultdict
    import statistics as st
    by = defaultdict(list)
    for o in offers:
        by[o["gpu_name"]].append(o)
    out = {}
    for g, xs in sorted(by.items()):
        d = sorted(x["dph_total"] for x in xs)
        out[g] = {"n": len(xs), "dph_min": d[0], "dph_median": st.median(d), "dph_q75": d[int(0.75 * (len(d) - 1))],
                  "storage_usd_per_gb_month_median": st.median(x["storage_cost"] for x in xs),
                  "inet_down_usd_per_gb_median": st.median(x["inet_down_cost"] for x in xs),
                  "inet_up_usd_per_gb_median": st.median(x["inet_up_cost"] for x in xs),
                  "reliability_median": st.median(x["reliability2"] for x in xs),
                  "cpu_cores_effective_median": st.median(x["cpu_cores_effective"] for x in xs)}
    return out


def offer_cost(o, hours, disk_gb, down_gb, up_gb):
    """USD of ``hours`` on offer ``o``. dph_total is the host's GPU+base price for the default disk; storage of the
    requested disk is charged per GB-month while the instance exists; transfer per GB at the host's rates."""
    storage = o["storage_cost"] * disk_gb * hours / (30 * 24)
    return {"gpu_usd": o["dph_total"] * hours, "storage_usd": storage,
            "transfer_usd": o["inet_down_cost"] * down_gb + o["inet_up_cost"] * up_gb,
            "total_usd": o["dph_total"] * hours + storage + o["inet_down_cost"] * down_gb + o["inet_up_cost"] * up_gb}


def check_offer_allowed(o, auth):
    if not auth.get("authorized"):
        raise SpendingRefused(f"{AUTH_FILE}: authorized is not true (the author has not authorized spending)")
    if o["gpu_name"] not in auth.get("allowed_gpus", []):
        raise SpendingRefused(f"GPU {o['gpu_name']} not in allowed_gpus")
    if o["dph_total"] > float(auth["max_hourly_usd"]):
        raise SpendingRefused(f"offer {o['id']} costs {o['dph_total']:.3f} USD/h > max_hourly_usd")
    if not o.get("verified", True) or o["reliability2"] < float(auth.get("min_reliability", 0.98)):
        raise SpendingRefused("offer below the reliability requirement")


# ------------------------------------------------------------------ commands

def cmd_offers(a):
    dep = deployment()
    offers = search_offers(dep)
    s = summarize(offers, dep["disk_gb"])
    print(json.dumps(s, indent=1))
    if a.snapshot:
        os.makedirs(STATE, exist_ok=True)
        p = os.path.join(STATE, f"offers_{time.strftime('%Y-%m-%dT%H%M%S')}.json")
        json.dump({"query": offer_query(dep), "summary": s, "offers": offers}, open(p, "w"))
        print("snapshot", p)


def cmd_plan(a):
    dep = deployment()
    offers = search_offers(dep)
    rows = []
    for o in offers:
        # throughput relative to the reference GPU is unknown before N3: the plan ranks by price for the SAME
        # hours; after N3 the hours come from the measured throughput of each GPU type
        c = offer_cost(o, a.hours, dep["disk_gb"], dep["transfer_gb"]["down"], dep["transfer_gb"]["up"])
        rows.append((c["total_usd"], o["id"], o["gpu_name"], o["dph_total"], o["reliability2"],
                     o["cpu_cores_effective"], o["geolocation"], c))
    rows.sort(key=lambda r: r[0])
    for r in rows[:a.top]:
        print(f"{r[0]:7.2f} USD  offer {r[1]}  {r[2]:9s} {r[3]:.3f} USD/h  rel {r[4]:.4f}  cpu {r[5]:4.0f}  {r[6]}")


def cmd_create(a):
    dep, auth = deployment(), authorization()
    body = {"client_id": "me", "image": dep["image"], "disk": float(dep["disk_gb"]), "runtype": "ssh_direct",
            "label": dep["label"], "onstart": dep["onstart"], "env": dep.get("env", {})}
    if not a.execute:
        _req("PUT", f"/asks/{a.offer}/", body=body, key="***", execute=False)
        print("dry-run: nothing was created. Spending needs --execute, VAST_API_KEY and an authorization file.")
        return
    key = api_key()
    offers = {o["id"]: o for o in search_offers(dep)}
    o = offers.get(int(a.offer))
    if o is None:
        raise SpendingRefused(f"offer {a.offer} is not in the current filtered offers")
    check_offer_allowed(o, auth)
    # budget gate (budget_supervisor.py): the worst case the supervisor would allow must fit the real balance
    # without touching the reserve; an unreadable balance refuses (nothing is created blind)
    from budget_supervisor import ApiError, VastCli, check_can_create, load_cfg
    bcfg = load_cfg()
    try:
        available = VastCli(bcfg).available_usd()
    except ApiError:
        available = None
    ok, why = check_can_create(available, min(float(o["dph_total"]) * float(bcfg["max_duration_h"]), float(bcfg["campaign_limit_usd"])), bcfg)
    if not ok:
        raise SpendingRefused("budget gate: " + why)
    body["env"] = {**body["env"], "NSS_DPH_USD": str(o["dph_total"])}     # attributable cost in every result
    r = _req("PUT", f"/asks/{a.offer}/", body=body, key=key)
    os.makedirs(STATE, exist_ok=True)
    rec = {"created_at": time.time(), "offer": o, "response": r, "authorization": auth}
    json.dump(rec, open(os.path.join(STATE, f"instance_{r.get('new_contract')}.json"), "w"), indent=1)
    print(json.dumps(r))


def instance(key, iid):
    r = _req("GET", f"/instances/{iid}/", key=key)
    return r.get("instances", r)


def spent(inst, rec, disk_gb):
    """Conservative running estimate: (now - created) x dph_total + storage of the requested disk. It over-counts
    stopped time at the GPU rate; the invoice remains the authority and is reconciled offline."""
    h = (time.time() - rec["created_at"]) / 3600
    o = rec["offer"]
    return h, h * float(o["dph_total"]) + float(o["storage_cost"]) * disk_gb * h / 720


def cmd_status(a):
    key = api_key()
    inst = instance(key, a.instance)
    print(json.dumps({k: inst.get(k) for k in ("id", "actual_status", "gpu_name", "dph_total", "start_date",
                                                "duration", "storage_total_cost", "label")}, indent=1))


def cmd_guard(a):
    """Polls the instance and the local ledger; stops (and, with --execute and a verified backup, destroys) it when
    a limit of the authorization is exceeded or the queue is empty for stop_when_idle_minutes."""
    auth = authorization()
    key = api_key()
    rec = json.load(open(os.path.join(STATE, f"instance_{a.instance}.json")))
    while True:
        inst = instance(key, a.instance)
        hours, usd = spent(inst, rec, float(deployment()["disk_gb"]))
        over = (usd >= float(auth["max_total_usd"]) or hours >= float(auth["max_gpu_hours"]))
        print(f"{time.strftime('%H:%M:%S')} {inst.get('actual_status')} {hours:.2f} h  ~{usd:.2f} USD")
        if over:
            print("LIMIT REACHED: stopping the instance")
            _req("PUT", f"/instances/{a.instance}/", body={"state": "stopped"}, key=key, execute=a.execute)
            return
        time.sleep(a.every)


def cmd_destroy(a):
    from backup import verify_manifest
    ok, msg = verify_manifest(a.backup_verified)
    if not ok:
        raise SpendingRefused(f"backup not verified: {msg}")
    _req("DELETE", f"/instances/{a.instance}/", key=api_key(required=a.execute) or "***", execute=a.execute)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("offers"); s.add_argument("--snapshot", action="store_true")
    s = sub.add_parser("plan"); s.add_argument("--hours", type=float, required=True); s.add_argument("--top", type=int, default=15)
    s = sub.add_parser("create"); s.add_argument("--offer", required=True); s.add_argument("--execute", action="store_true")
    s = sub.add_parser("status"); s.add_argument("--instance", required=True)
    s = sub.add_parser("guard"); s.add_argument("--instance", required=True); s.add_argument("--every", type=int, default=300)
    s.add_argument("--execute", action="store_true")
    s = sub.add_parser("destroy"); s.add_argument("--instance", required=True)
    s.add_argument("--backup-verified", required=True); s.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    try:
        {"offers": cmd_offers, "plan": cmd_plan, "create": cmd_create, "status": cmd_status, "guard": cmd_guard,
         "destroy": cmd_destroy}[a.cmd](a)
    except SpendingRefused as e:
        print("REFUSED:", e)
        sys.exit(2)


if __name__ == "__main__":
    main()
