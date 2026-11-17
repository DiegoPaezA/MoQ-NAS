"""Catalog batches as JSONL (one canonical record per line), deduplicated by arch_id, written atomically."""
import os

from .. import ids, schemas
from ..io import atomic_write_bytes


def record_hash(record: dict) -> str:
    """architecture_manifest_hash: hash of the canonical catalog record."""
    return ids.sha256_hex(ids.canonical_json(record))[:16]


def write_batch(path: str, records, existing_ids=()):
    seen, keep = set(existing_ids), []
    for r in records:
        schemas.require(schemas.validate_catalog_record(r), "catalog record")
        if r["arch_id"] in seen:
            continue
        seen.add(r["arch_id"])
        keep.append(r)
    atomic_write_bytes(path, "".join(ids.canonical_json(r) + "\n" for r in keep).encode("utf-8"))
    return keep


def read_batch(path: str):
    import json
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_catalog(root: str, space_version: str):
    d = os.path.join(root, space_version)
    out = {}
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        if name.endswith(".jsonl"):
            for r in read_batch(os.path.join(d, name)):
                out.setdefault(r["arch_id"], r)
    return out
