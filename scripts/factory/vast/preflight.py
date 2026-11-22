"""Instance preflight (evaluation_manifest_schema.md §6), run by remote_run.sh before the first job.

Refuses to start when: the code is not the bundled commit; CUDA is missing; the protocol precision (bf16) is not
native on the GPU; torch differs from the pinned version; CIFAR is missing or its hash differs; the queue is empty.
Writes data/factory/PREFLIGHT.json (kept in the backup)."""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = {"cifar10": ("cifar-10-python.tar.gz", "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
                    "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--dataset", default="cifar10")
    a = ap.parse_args()
    import torch
    rep, bad = {}, []
    pinned = open(os.path.join(ROOT, "docker", "requirements-nss-cuda.txt")).read().split("torch==")[1].split()[0]
    rep["torch"] = torch.__version__
    if torch.__version__.split("+")[0] != pinned:
        bad.append(f"torch {torch.__version__} != pinned {pinned}")
    rep["cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        bad.append("CUDA not available")
    else:
        rep["gpu"] = torch.cuda.get_device_name(0)
        rep["bf16_native"] = torch.cuda.is_bf16_supported()
        rep["vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        if not rep["bf16_native"]:
            bad.append("bf16 not native on this GPU (the protocol precision would change: refused)")
    rep["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    code_sha = open(os.path.join(ROOT, "CODE_SHA")).read().strip() if os.path.exists(os.path.join(ROOT, "CODE_SHA")) else None
    rep["code_sha"] = code_sha
    if not code_sha:
        bad.append("CODE_SHA missing: the code must arrive as a git archive of one commit (sync_push.sh)")
    name, url, digest = DATA[a.dataset]
    droot = os.path.join(ROOT, "datasets", f"{a.dataset}_data")
    os.makedirs(droot, exist_ok=True)
    tar = os.path.join(droot, name)
    if not os.path.exists(tar):
        subprocess.run(["curl", "-fsSL", "-o", tar, url], check=True)
    rep["dataset_sha256"] = sha(tar)
    if rep["dataset_sha256"] != digest:
        bad.append(f"{name}: sha256 {rep['dataset_sha256']} != {digest}")
    else:
        subprocess.run(["tar", "-xzf", tar, "-C", droot], check=True)
        # the loader looks for <datasets>/cifar-10-batches-py (torchvision's root); the archive is unpacked under <dataset>_data
        link = os.path.join(ROOT, "datasets", "cifar-10-batches-py")
        if not os.path.lexists(link):
            os.symlink(os.path.join(f"{a.dataset}_data", "cifar-10-batches-py"), link)
    sys.path.insert(0, ROOT)
    # smoke test of what the worker will do: import it and load the data source exactly as a job does, then compare
    # the dataset version with the one in the split manifests (a mismatch would fail every job in seconds)
    try:
        import benchmark_factory.worker  # noqa: F401  (missing packages show up here, not after 26 failed jobs)
        from benchmark_factory.datasets import loaders as L
        src = L.torchvision_source(a.dataset, os.path.join(ROOT, "datasets"))
        rep["dataset_version"] = src["dataset_version"]
        mans = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "data", "factory", "splits", "*.json"))]
        versions = {m["dataset_version"] for m in mans if m.get("dataset_id") == a.dataset}
        if versions and src["dataset_version"] not in versions:
            bad.append(f"dataset version {src['dataset_version']} not in the split manifests {sorted(versions)}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"worker smoke test failed: {type(e).__name__}: {e}")
    from benchmark_factory.scheduler.queue import Queue
    q = Queue(os.path.join(ROOT, "data", "factory", "queue", f"{a.campaign}.sqlite"))
    rep["queue_counts"] = q.counts(a.campaign)
    if not rep["queue_counts"].get("queued"):
        bad.append("queue has no queued job")
    rep["problems"] = bad
    json.dump(rep, open(os.path.join(ROOT, "data", "factory", "PREFLIGHT.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
