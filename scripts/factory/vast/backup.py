"""Backup manifests: sha256 of every file to keep, written remotely and verified on the local copy.

    python backup.py manifest --root data/factory --out data/factory/BACKUP_MANIFEST.json      # on the instance
    python backup.py verify   --manifest data/factory/vast/instance_<id>/BACKUP_MANIFEST.json  # locally, before destroy
"""
import argparse
import hashlib
import json
import os
import sys

KEEP = ("results", "queue", "probes")          # checkpoints are a convenience, not a deliverable


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(root):
    files = {}
    for sub in KEEP:
        for d, _, names in os.walk(os.path.join(root, sub)):
            for n in sorted(names):
                p = os.path.join(d, n)
                if n.endswith(("-wal", "-shm")):
                    continue
                files[os.path.relpath(p, root)] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    return {"root_layout": list(KEEP), "files": files, "n_files": len(files)}


def verify_manifest(path, require_results=True):
    if not os.path.exists(path):
        return False, f"{path} not found"
    m = json.load(open(path))
    base = os.path.dirname(path)
    bad = [k for k, v in m["files"].items()
           if not os.path.exists(os.path.join(base, k)) or sha(os.path.join(base, k)) != v["sha256"]]
    n_res = sum(k.startswith("results") and k.endswith(".json") for k in m["files"])
    return (not bad and (n_res > 0 or (not require_results and len(m['files']) > 0))), f"{len(m['files'])} files, {n_res} result files, {len(bad)} missing/different"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("manifest"); s.add_argument("--root", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("verify"); s.add_argument("--manifest", required=True)
    a = ap.parse_args()
    if a.cmd == "manifest":
        json.dump(manifest(a.root), open(a.out, "w"), indent=1)
        print("written", a.out)
    else:
        ok, msg = verify_manifest(a.manifest)
        print(("OK " if ok else "FAILED ") + msg)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
