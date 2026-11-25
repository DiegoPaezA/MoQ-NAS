"""Build and audit catalog C004 (200 new architectures, test set of the F2 surrogate; label-free, no training).

    python scripts/factory/nss_c004_build.py [--check-only]

Same steps as nss_c003_build.py: hashes of the previous batches before and after, rule of benchmark_factory.catalog.c004,
audit of every record (identity, canonical genotype, validity, F0, skip synonyms, disjointness, partition role S) and an
immutable C004.jsonl plus c004_test_v1.json.
"""
import argparse
import json
import os

from _common import paths
from nss_c003_build import audit

from benchmark_factory import ids
from benchmark_factory.catalog import c004 as C
from benchmark_factory.catalog import store
from benchmark_factory.catalog.selection import coverage
from benchmark_factory.io import atomic_write_json
from benchmark_factory.search_space.nss_v1a import NSSv1a

PREVIOUS = ("C000", "C001", "C002", "C003", "P012")
FROZEN = tuple(f"{b}.jsonl" for b in PREVIOUS) + ("catalog_c10_v1.json", "c002_subspaces_v1.json", "c003_extension_v1.json")


def build(p, space=None):
    space = space or NSSv1a()
    root = os.path.join(p["catalog"], space.version)
    previous = {r["arch_id"] for b in PREVIOUS for r in store.read_batch(os.path.join(root, f"{b}.jsonl"))}
    new, info = C.build_c004(previous, space)
    return space, root, previous, new, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--base", default=None)
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    root = os.path.join(p["catalog"], NSSv1a().version)
    before = {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}
    space, root, previous, new, info = build(p)
    bad = audit(space, new, previous)
    print(f"C004: {len(new)} new records, {len(bad)} problems {bad[:5]}; excluded {len(previous)} previous; "
          f"draws {info['draws']}, skipped {info['skipped']}")
    if bad:
        raise SystemExit("C004 does not pass the audit")
    path = os.path.join(root, f"{C.BATCH}.jsonl")
    if os.path.exists(path):
        if store.read_batch(path) != json.loads(json.dumps(new)):
            raise SystemExit(f"{path} exists and differs from the rule's output: batches are immutable")
        status = "verified"
    elif a.check_only:
        status = "not written (check-only)"
    else:
        store.write_batch(path, new, existing_ids=previous)
        status = "written"
    if before != {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}:
        raise SystemExit("a frozen file changed")
    print("C004.jsonl:", status)
    cov = coverage(new)
    print("flops Mflops quantiles", cov["mflops_q"], "| depth hist", cov["total_depth_hist"], "| families", cov["dominant_family"])
    if a.check_only:
        return
    atomic_write_json(os.path.join(root, "c004_test_v1.json"), {
        "name": "c004_test_v1", "space_version": space.version, "status": "frozen_label_free", "rule": info["rule"],
        "seed": info["seed"], "n_new": len(new), "info": info, "frozen_sha256": before, "c004_sha256": ids.file_sha256(path),
        "coverage": cov, "rows": [{"arch_id": r["arch_id"], "role": r["surrogate_role"], "cell": r["catalog_cell"]} for r in new]})


if __name__ == "__main__":
    main()
