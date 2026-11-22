"""Job construction and the portable worker (evaluation_manifest_schema.md §3 and §6).

The training code does not know the provider; a provider only supplies paths. Preflight records the code
commit and refuses a dirty tree unless ``allow_dirty`` (local tests), which is written into every result.
"""
import os
import platform
import socket
import subprocess
import time
import traceback

import torch

from . import SCHEMA_VERSION, ids
from .catalog.store import read_catalog, record_hash
from .datasets import loaders as L
from .datasets.splits import load_manifest
from .results.writer import write_result
from .search_space import get_space
from .trainer import checkpoint as ckpt
from .trainer import protocol as P
from .trainer.loop import Interrupted, TrainingFailure, train_and_validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ environment

def git_state(repo=ROOT):
    def run(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True).stdout.strip()
    if not os.path.isdir(os.path.join(repo, ".git")) and os.path.exists(os.path.join(repo, "CODE_SHA")):
        # remote bundle (scripts/factory/vast/sync_push.sh): `git archive` of one commit of a clean tree, so the
        # files are exactly that commit; there is no working tree that could be dirty
        sha = open(os.path.join(repo, "CODE_SHA")).read().strip()
        return {"code_sha": sha or None, "code_dirty": False, "dirty_digest": None, "code_source": "git_archive"}
    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    diff = run("diff", "HEAD")
    return {"code_sha": sha or None, "code_dirty": bool(status),
            "dirty_digest": ids.sha256_hex(status + "\n" + diff)[:16] if status else None}


def preflight(device, allow_dirty, repo=ROOT, provider="local"):
    g = git_state(repo)
    if g["code_sha"] is None:
        raise RuntimeError("preflight: not a git checkout; code_sha is mandatory")
    if g["code_dirty"] and not allow_dirty:
        raise RuntimeError("preflight: the working tree has uncommitted changes; commit first "
                           "(or --allow-dirty for local tests, which is recorded)")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("preflight: CUDA requested but not available")
    env = {**g, "allow_dirty": bool(allow_dirty), "torch": torch.__version__, "python": platform.python_version(),
           "cuda": torch.version.cuda, "device": str(dev), "host": socket.gethostname(), "provider": provider,
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}
    if provider == "vastai":                 # instance identity for the cost ledger (set by the onstart script)
        env["instance_id"] = os.environ.get("NSS_INSTANCE_ID")
        env["dph_usd"] = float(os.environ["NSS_DPH_USD"]) if os.environ.get("NSS_DPH_USD") else None
        import shutil
        env["driver"] = (subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout.strip() or None
                         if shutil.which("nvidia-smi") else None)
    return env


# ------------------------------------------------------------------ jobs

def make_job(record, manifest, protocol, training_seed, campaign, campaign_role, input_resolution):
    eid = ids.eval_id(record["arch_id"], manifest["dataset_id"], manifest["split_id"], input_resolution,
                      protocol["fidelity_id"], protocol["protocol_id"], training_seed)
    return {"job_id": eid, "eval_id": eid, "arch_id": record["arch_id"], "space_version": record["space_version"],
            "architecture_manifest_hash": record_hash(record), "dataset_id": manifest["dataset_id"],
            "dataset_version": manifest["dataset_version"], "split_id": manifest["split_id"],
            "split_role": manifest["role"], "input_resolution": [int(x) for x in input_resolution],
            "fidelity_id": protocol["fidelity_id"], "protocol_id": protocol["protocol_id"],
            "train_protocol_version": f"{protocol['name']}_v{protocol['version']}",
            "training_seed": int(training_seed), "metric_protocol": "validation_only", "campaign": campaign,
            "campaign_role": campaign_role, "num_classes": int(manifest["num_classes"]),
            "schema_version": SCHEMA_VERSION}


def protocol_path(protocols_dir, version_name):
    return os.path.join(protocols_dir, f"{version_name}.yaml")


_SOURCES = {}


def source_for(manifest, data_root):
    key = (manifest["dataset_id"], manifest["dataset_version"])
    if key not in _SOURCES:
        did = manifest["dataset_id"]
        if did == L.SYNTHETIC_ID:
            kv = dict(x.split("=") for x in manifest["dataset_version"].split(":", 1)[1].split(","))
            src = L.synthetic_source(n=int(kv["n"]), num_classes=int(kv["k"]), hw=int(kv["hw"]), seed=int(kv["seed"]))
        elif did in ("cifar10", "cifar100"):
            src = L.torchvision_source(did, data_root)
        else:
            src = L.medmnist_source(did, data_root)
        _SOURCES[key] = src
    return _SOURCES[key]


# ------------------------------------------------------------------ worker

def run_one(queue, worker_id, paths, device="cpu", allow_dirty=False, stop_after_epoch=None, now=None,
            provider="local", loader=None):
    """Claim and run one job. Returns (job_id, final_status) or None when the queue is empty.

    ``paths``: dict with catalog, splits, protocols, results, checkpoints, data.
    ``loader``: None = reference CPU loader (default); "gpu" = dataset resident on ``device`` (bit-identical batches,
    only the speed changes; the caller must have checked the parity on that device).
    """
    env = preflight(device, allow_dirty, provider=provider)
    claim = queue.claim(worker_id, now=now)
    if claim is None:
        return None
    job, attempt = claim["job"], claim["attempt"]
    jid = job["job_id"]
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        record = read_catalog(paths["catalog"], job["space_version"])[job["arch_id"]]
        if record_hash(record) != job["architecture_manifest_hash"]:
            raise TrainingFailure("contract_mismatch", detail="catalog record changed since enqueue")
        prot = P.load(protocol_path(paths["protocols"], job["train_protocol_version"]))
        if prot["protocol_id"] != job["protocol_id"]:
            raise TrainingFailure("contract_mismatch", detail="protocol file changed since enqueue")
        manifest = load_manifest(paths["splits"], job["split_id"])
        if manifest["role"] != job["split_role"]:
            raise TrainingFailure("contract_mismatch", detail="split role")
        if claim["force"]:
            ckpt.clear(paths["checkpoints"], jid)
        space = get_space(job["space_version"])
        R = job["input_resolution"]
        shape = (3, R[0], R[1])
        try:
            model = space.build(record["spec"], shape, job["num_classes"], seed=job["training_seed"])
        except Exception as e:                                  # construction error: final
            raise TrainingFailure("build_error", detail=str(e))
        static = space.static_metrics(record["spec"], shape, job["num_classes"])
        n_params = sum(p.numel() for p in model.parameters())
        if n_params != static["params"]:
            raise TrainingFailure("builder_drift", detail=f"built {n_params} != F0 {static['params']}")
        train_loader, val_loader = L.make_loaders(source_for(manifest, paths.get("data")), manifest, prot,
                                                  job["training_seed"], device=(device if loader == "gpu" else None))
        out = train_and_validate(model, train_loader, val_loader, prot, jid, device=device,
                                 ckpt_root=paths["checkpoints"], stop_after_epoch=stop_after_epoch,
                                 on_epoch_end=lambda e: queue.heartbeat(jid, worker_id, now=now))
    except Interrupted:
        return jid, "running"                                    # simulated crash: lease will expire
    except TrainingFailure as f:
        return jid, queue.fail(jid, worker_id, f.cause, final=f.final, detail=f.detail, now=now)
    except Exception as e:                                       # unexpected: retryable, with the trace
        return jid, queue.fail(jid, worker_id, "error", final=False,
                               detail=f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-400:]}", now=now)
    contract = {k: job[k] for k in ("arch_id", "space_version", "dataset_id", "split_id", "input_resolution",
                                     "fidelity_id", "protocol_id", "training_seed")}
    result = {"schema_version": SCHEMA_VERSION, "eval_id": jid, "job_id": jid, "attempt": attempt,
              "status": "completed", "fidelity_id": job["fidelity_id"], "contract": contract,
              "train_protocol_version": job["train_protocol_version"], "dataset_version": job["dataset_version"],
              "metrics": out["metrics"], "curves": out["curves"],
              "static": {"params": static["params"], "flops": static["flops"],
                         "flops_counter": static["flops_counter"]},
              "cost": {"wall_s": out["wall_s"], "segments_s": out["segments_s"], "resumed": out["resumed"],
                       "gpu_mem_peak_mb": out["gpu_mem_peak_mb"], "billable_s": None, "usd": None,
                       # attributable cost (wall x instance price); the invoice reconciliation happens offline
                       **({"attributable_usd": out["wall_s"] / 3600 * env["dph_usd"]} if env.get("dph_usd") else {})},
              "env": {**env, "precision": prot["precision"], "loader": "gpu_resident" if loader == "gpu" else "cpu"}, "started_at": started,
              "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    path = write_result(paths["results"], result)
    queue.complete(jid, worker_id, path, now=now)
    return jid, "completed"
