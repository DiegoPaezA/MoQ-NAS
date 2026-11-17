"""Canonical identities (evaluation_manifest_schema.md §1).

Every id is a prefix of the sha256 of a canonical JSON blob (sorted keys, compact separators, no NaN). An id
depends only on the content it names: arch_id on the space version and the canonical spec; eval_id on the full
evaluation contract. No id depends on dates, paths, queue order or metrics.
"""
import hashlib
import json

ARCH_ID_LEN = 16
SPLIT_ID_LEN = 16
PROTOCOL_ID_LEN = 16
EVAL_ID_LEN = 20
PARTITION_SALT = "nss-partition-v1:"


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arch_id(space_version: str, spec: dict) -> str:
    """sha256(space_version + canonical spec)[:16]. ``spec`` must be the canonical form of the space."""
    return sha256_hex(space_version + canonical_json(spec))[:ARCH_ID_LEN]


def split_id(dataset_id: str, dataset_version: str, train_indices, val_indices, normalization: dict,
             role: str) -> str:
    blob = {"dataset_id": dataset_id, "dataset_version": dataset_version,
            "train": sha256_hex(canonical_json([int(i) for i in train_indices])),
            "val": sha256_hex(canonical_json([int(i) for i in val_indices])),
            "normalization": normalization, "role": role}
    return sha256_hex(canonical_json(blob))[:SPLIT_ID_LEN]


def protocol_id(protocol: dict) -> str:
    """Hash of the normalised protocol content. Bookkeeping fields (``status``, ``notes``) are excluded so
    that freezing a draft does not change what it means."""
    content = {k: v for k, v in protocol.items() if k not in ("status", "notes")}
    return sha256_hex(canonical_json(content))[:PROTOCOL_ID_LEN]


def eval_id(arch_id_: str, dataset_id: str, split_id_: str, input_resolution, fidelity_id: str,
            protocol_id_: str, training_seed: int) -> str:
    blob = {"arch_id": arch_id_, "dataset_id": dataset_id, "split_id": split_id_,
            "input_resolution": [int(x) for x in input_resolution], "fidelity_id": fidelity_id,
            "protocol_id": protocol_id_, "training_seed": int(training_seed)}
    return sha256_hex(canonical_json(blob))[:EVAL_ID_LEN]


def partition_bucket(arch_id_: str) -> int:
    """data_partitions.md §2.1: int(sha256("nss-partition-v1:" + arch_id), 16) mod 100."""
    return int(sha256_hex(PARTITION_SALT + arch_id_), 16) % 100


def partition_role(arch_id_: str) -> str:
    """Architecture role by bucket (proposal P-1 (a), 70/15/15): S 0-69, T 70-84, V 85-99."""
    b = partition_bucket(arch_id_)
    return "S" if b < 70 else ("T" if b < 85 else "V")
