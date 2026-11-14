"""Manifest of the benchmark data and configuration (roadmap stages 0 and 1).

    python scripts/benchmarks/baseline_manifest.py write  --out benchmark_configs/manifests/<stage>.json
    python scripts/benchmarks/baseline_manifest.py check  [--manifest <file>]   # default: every manifest

``write`` records size and sha256 of every benchmark data file, a digest of
the extracted NATS directory, the table structure, the hash of every
protocol/variant/matrix, the native regression fixture, the code state and
the environment. ``check`` recomputes everything a manifest lists and fails
if any listed item changed or disappeared; items added since the manifest
was written, and differences in code and environment, are reported but are
not failures (the stage-0 manifest stays verifiable after stage 1 adds data).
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

MANIFEST_DIR = os.path.join("benchmark_configs", "manifests")
DEFAULT = os.path.join(MANIFEST_DIR, "baseline.json")
BASE_COMMIT = "2f265be"   # original code the native regression fixture was generated from
DATA_FILES = [
    "data/benchmarks/raw/NATS-tss-v1_0-3ffb9-simple.tar",
    "data/benchmarks/raw/HW-NAS-Bench-v1_0.pickle",
    "data/benchmarks/raw/NATS-sss-v1_0-50262-simple.tar",
    "data/benchmarks/tables/nats_tss.npz",
    "data/benchmarks/tables/nats_tss.json",
    "data/benchmarks/tables/nats_sss.npz",
    "data/benchmarks/tables/nats_sss.json",
    "data/benchmarks/tables/synthetic_tss.npz",
    "data/benchmarks/tables/synthetic_tss.json",
]
EXTRACTED_DIRS = ["data/benchmarks/raw/tss/NATS-tss-v1_0-3ffb9-simple",
                  "data/benchmarks/raw/sss/NATS-sss-v1_0-50262-simple"]
TABLES = ["data/benchmarks/tables/nats_tss.npz", "data/benchmarks/tables/nats_sss.npz",
          "data/benchmarks/tables/synthetic_tss.npz"]
REFERENCE_DIR = "data/benchmarks/references"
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


def reference_entries():
    out = {}
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, REFERENCE_DIR, "*.json"))):
        rel = os.path.relpath(path, PROJECT_ROOT)
        with open(path) as f:
            ref = json.load(f)
        out[rel] = {"sha256": sha256_file(path), "table_sha256": ref["table_sha256"],
                    "front_size": len(ref["rows"]), "hv_star": ref["hv_star"],
                    "indicator_version": ref["indicator_version"]}
    return out


def build():
    return {
        "manifest_version": 2,
        "base_commit": BASE_COMMIT,
        "data_files": {rel: file_entry(rel) for rel in DATA_FILES},
        "extracted_dirs": {rel: dir_entry(rel) for rel in EXTRACTED_DIRS},
        "tables": {rel: table_entry(rel) for rel in TABLES
                   if os.path.isfile(os.path.join(PROJECT_ROOT, rel))},
        "references": reference_entries(),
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


def check_one(saved, current):
    """Failures: listed items changed or removed. Notes: additions, code, environment."""
    failures, notes = [], []
    for section in ("data_files", "extracted_dirs", "tables", "configs", "fixtures", "references"):
        old, new = saved.get(section, {}), current.get(section, {})
        for key in sorted(set(new) - set(old)):
            if new[key].get("present", True):
                notes.append(f"added since the manifest: {section}/{key}")
        for key in sorted(old):
            failures += diff(old[key], new.get(key, "<missing>"), f"{section}/{key}")
    failures += diff(saved.get("base_commit"), current.get("base_commit"), "base_commit")
    for section in ("code", "environment"):
        notes += diff(saved.get(section), current.get(section), section)
    return failures, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["write", "check"])
    ap.add_argument("--out", default=DEFAULT)
    ap.add_argument("--manifest", default=None, help="default: every manifest in benchmark_configs/manifests")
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
    paths = ([args.manifest] if args.manifest else
             sorted(glob.glob(os.path.join(PROJECT_ROOT, MANIFEST_DIR, "*.json"))))
    total = 0
    for path in paths:
        with open(os.path.join(PROJECT_ROOT, path)) as f:
            saved = json.load(f)
        failures, notes = check_one(saved, current)
        name = os.path.relpath(os.path.join(PROJECT_ROOT, path), PROJECT_ROOT)
        print(f"== {name}: {len(notes)} notes")
        for n in notes:
            print("  note:", n)
        for x in failures:
            print("  MISMATCH:", x)
        print(f"   check:", "OK" if not failures else f"{len(failures)} mismatches")
        total += len(failures)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
