"""Compact benchmark table: ``<name>.npz`` (data) + ``<name>.json`` (metadata).

The ``.npz`` holds ``arch_str`` (one string per row), ``nats_index`` and one
float64 array per metric column. The ``.json`` describes every column
(source, dataset, split, fidelity, aggregation, unit, sense, kind) and the
provenance of the export. The search only ever reads these two files.
"""
import hashlib
import json
import os

import numpy as np

RESERVED = ("arch_str", "nats_index")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BenchmarkTable:
    """Read-only table of architectures and their tabulated metrics."""

    def __init__(self, arch_strs, columns: dict, metadata: dict, nats_index=None, sha256: str = ""):
        self.arch_strs = [str(s) for s in arch_strs]
        self.columns = {k: np.asarray(v, dtype=float) for k, v in columns.items()}
        self.metadata = metadata
        self.sha256 = sha256
        n = len(self.arch_strs)
        self.nats_index = (np.arange(n) if nats_index is None
                           else np.asarray(nats_index, dtype=int))
        for name, col in self.columns.items():
            if col.shape[0] != n:
                raise ValueError(f"column {name!r} has {col.shape[0]} rows, expected {n}")
        self._row_of = {s: i for i, s in enumerate(self.arch_strs)}
        if len(self._row_of) != n:
            raise ValueError("duplicated arch_str in table")

    def __len__(self) -> int:
        return len(self.arch_strs)

    @property
    def name(self) -> str:
        return self.metadata.get("name", "")

    @property
    def complete(self) -> bool:
        """True when the table covers the whole search space."""
        return bool(self.metadata.get("complete", False))

    def row_of(self, arch_str: str) -> int:
        """Row of an architecture. Never computed by formula: always a lookup."""
        try:
            return self._row_of[arch_str]
        except KeyError:
            raise KeyError(f"architecture not in table {self.name!r}: {arch_str}") from None

    def column(self, name: str) -> np.ndarray:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"column {name!r} not in table {self.name!r}; "
                           f"available: {sorted(self.columns)}") from None

    def column_info(self, name: str) -> dict:
        return self.metadata.get("columns", {}).get(name, {})

    # ---- persistence ----

    def save(self, path_npz: str) -> str:
        """Write ``path_npz`` and its sibling ``.json``; returns the sha256 of the npz."""
        os.makedirs(os.path.dirname(os.path.abspath(path_npz)), exist_ok=True)
        payload = {"arch_str": np.array(self.arch_strs), "nats_index": self.nats_index}
        payload.update(self.columns)
        np.savez_compressed(path_npz, **payload)
        self.sha256 = sha256_of(path_npz)
        meta = dict(self.metadata)
        meta["sha256_npz"] = self.sha256
        meta["num_rows"] = len(self)
        with open(os.path.splitext(path_npz)[0] + ".json", "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
        return self.sha256

    @classmethod
    def load(cls, path_npz: str, verify_hash: bool = True) -> "BenchmarkTable":
        meta_path = os.path.splitext(path_npz)[0] + ".json"
        with open(meta_path) as f:
            meta = json.load(f)
        digest = sha256_of(path_npz)
        if verify_hash and meta.get("sha256_npz") and meta["sha256_npz"] != digest:
            raise RuntimeError(
                f"{path_npz}: sha256 {digest} does not match its metadata ({meta['sha256_npz']})")
        with np.load(path_npz, allow_pickle=False) as data:
            arch = data["arch_str"]
            idx = data["nats_index"]
            cols = {k: data[k] for k in data.files if k not in RESERVED}
        return cls(arch, cols, meta, nats_index=idx, sha256=digest)
