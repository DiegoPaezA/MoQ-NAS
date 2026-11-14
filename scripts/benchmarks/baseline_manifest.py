"""Manifest of the benchmark data and base configuration (roadmap stage 0).

    python scripts/benchmarks/baseline_manifest.py write  [--out benchmark_configs/manifests/baseline.json]
    python scripts/benchmarks/baseline_manifest.py check  [--manifest benchmark_configs/manifests/baseline.json]

``write`` records size and sha256 of every benchmark data file, a digest of
the extracted NATS directory, the table structure, the hash of every
protocol/variant/matrix, the native regression fixture, the code state and
the environment. ``check`` recomputes everything and fails on any difference
in data, tables or configurations; code and environment differences are
reported but are not failures (they are expected after an approved change).
The manifest is small and meant to be versioned; the data it describes is not.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from benchmarks.provenance import code_state, environment  # noqa: E402

DEFAULT = os.path.join("benchmark_configs", "manifests", "baseline.json")
BASE_COMMIT = "2f265be"   # original code the native regression fixture was generated from
DATA_FILES = [
    "data/benchmarks/raw/NATS-tss-v1_0-3ffb9-simple.tar",
    "data/benchmarks/raw/HW-NAS-Bench-v1_0.pickle",
    "data/benchmarks/tables/nats_tss.npz",
    "data/benchmarks/tables/nats_tss.json",
    "data/benchmarks/tables/synthetic_tss.npz",
    "data/benchmarks/tables/synthetic_tss.json",
]
EXTRACTED_DIRS = ["data/benchmarks/raw/tss/NATS-tss-v1_0-3ffb9-simple"]
TABLES = ["data/benchmarks/tables/nats_tss.npz", "data/benchmarks/tables/synthetic_tss.npz"]
FIXTURES = ["tests/benchmarks/fixtures/native_regression_2f265be.json"]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_entry(rel):
    path = os.path.join(PROJECT_ROOT, rel)
    if not os.path.isfile(path):
        return {"present": False}
    return {"present": True, "bytes": os.path.getsize(path), "sha256": sha256_file(path)}


def dir_entry(rel):
    path = os.path.join(PROJECT_ROOT, rel)
    if not os.path.isdir(path):
        return {"present": False}
    names = sorted(os.listdir(path))
    h = hashlib.sha256()
    total = 0
    for n in names:
        p = os.path.join(path, n)
        total += os.path.getsize(p)
        h.update(n.encode() + b"\0" + bytes.fromhex(sha256_file(p)))
    return {"present": True, "files": len(names), "bytes": total, "digest": h.hexdigest()}


def table_entry(rel):
    from benchmarks.table import BenchmarkTable
    t = BenchmarkTable.load(os.path.join(PROJECT_ROOT, rel))
    cols = sorted(t.columns)
    return {"rows": len(t), "columns": len(cols), "complete": t.complete, "space": t.metadata.get("space"),
            "synthetic": bool(t.metadata.get("synthetic", False)),
            "columns_digest": hashlib.sha256("\n".join(cols).encode()).hexdigest(),
            "checks": t.metadata.get("checks"), "sha256_npz": t.sha256}


def config_entries():
    from benchmarks.variants import config_hash, load_yaml
    out = {}
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, "benchmark_configs", "*", "*.yaml"))):
        rel = os.path.relpath(path, PROJECT_ROOT)
        out[rel] = {"sha256": sha256_file(path), "config_hash": config_hash(load_yaml(path))}
    return out


def build():
    return {
        "manifest_version": 1,
        "base_commit": BASE_COMMIT,
        "data_files": {rel: file_entry(rel) for rel in DATA_FILES},
        "extracted_dirs": {rel: dir_entry(rel) for rel in EXTRACTED_DIRS},
        "tables": {rel: table_entry(rel) for rel in TABLES},
        "configs": config_entries(),
        "fixtures": {rel: file_entry(rel) for rel in FIXTURES},
        "code": code_state(),
        "environment": environment(),
    }


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}/{k}")
        return out
    return [] if a == b else [f"{path}: {a!r} -> {b!r}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["write", "check"])
    ap.add_argument("--out", default=DEFAULT)
    ap.add_argument("--manifest", default=DEFAULT)
    args = ap.parse_args()
    current = build()
    if args.action == "write":
        out = os.path.join(PROJECT_ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(current, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"wrote {args.out}")
        return
    with open(os.path.join(PROJECT_ROOT, args.manifest)) as f:
        saved = json.load(f)
    failures, notes = [], []
    for section in ("data_files", "extracted_dirs", "tables", "configs", "fixtures", "base_commit"):
        failures += diff(saved.get(section), current.get(section), section)
    for section in ("code", "environment"):
        notes += diff(saved.get(section), current.get(section), section)
    for n in notes:
        print("note:", n)
    for x in failures:
        print("MISMATCH:", x)
    print("manifest check:", "OK" if not failures else f"{len(failures)} mismatches")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
