"""Frozen measured table + manifest. Every row carries its full contract and the architecture role (S/T/V);
rows of different contracts are never averaged. The manifest pins the hashes of every catalog record, protocol
and split manifest used, the code SHAs of the results and the sha256 of the table itself."""
import csv
import io
import os
import time

from .. import ids
from ..catalog.store import record_hash
from ..io import atomic_write_bytes, atomic_write_json

COLUMNS = ("eval_id", "arch_id", "space_version", "dataset_id", "split_id", "input_resolution", "fidelity_id",
           "protocol_id", "training_seed", "val_accuracy", "val_loss", "selected_epoch", "aggregation", "params",
           "flops", "partition_role", "label_status", "attempt", "code_sha", "code_dirty", "device", "precision",
           "wall_s", "resumed")


def export(results: dict, catalog: dict, protocols: dict, splits: dict, out_dir: str, name: str,
           synthetic_datasets=("synthetic-v1",)):
    rows, used_arch, used_prot, used_split, shas = [], {}, {}, {}, set()
    for eid in sorted(results):
        r = results[eid]
        c = r["contract"]
        rec = catalog[c["arch_id"]]
        used_arch[c["arch_id"]] = record_hash(rec)
        used_prot[c["protocol_id"]] = protocols[c["protocol_id"]]
        used_split[c["split_id"]] = ids.sha256_hex(ids.canonical_json(splits[c["split_id"]]))[:16]
        shas.add((r["env"]["code_sha"], r["env"]["code_dirty"]))
        rows.append({"eval_id": eid, "arch_id": c["arch_id"], "space_version": c["space_version"],
                     "dataset_id": c["dataset_id"], "split_id": c["split_id"],
                     "input_resolution": "x".join(map(str, c["input_resolution"])), "fidelity_id": c["fidelity_id"],
                     "protocol_id": c["protocol_id"], "training_seed": c["training_seed"],
                     "val_accuracy": r["metrics"]["val_accuracy"], "val_loss": r["metrics"]["val_loss"],
                     "selected_epoch": r["metrics"]["selected_epoch"], "aggregation": r["metrics"]["aggregation"],
                     "params": r["static"]["params"], "flops": r["static"]["flops"],
                     "partition_role": rec["partition_role"],
                     "label_status": "synthetic_not_a_label" if c["dataset_id"] in synthetic_datasets else "measured",
                     "attempt": r["attempt"], "code_sha": r["env"]["code_sha"], "code_dirty": r["env"]["code_dirty"],
                     "device": r["env"]["device"], "precision": r["env"]["precision"], "wall_s": r["cost"]["wall_s"],
                     "resumed": r["cost"]["resumed"]})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    d = os.path.join(out_dir, name)
    atomic_write_bytes(os.path.join(d, "table.csv"), data)
    manifest = {"name": name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": len(rows),
                "table_sha256": ids.sha256_hex(data.decode("utf-8")), "columns": list(COLUMNS),
                "architecture_record_hashes": used_arch, "protocols": used_prot, "split_manifest_hashes": used_split,
                "code": sorted([{"code_sha": s, "code_dirty": dd} for s, dd in shas], key=lambda x: x["code_sha"]),
                "contracts": sorted({(r["dataset_id"], r["split_id"], r["fidelity_id"], r["protocol_id"])
                                     for r in rows}),
                "note": "Compare rows only within one (dataset_id, split_id, fidelity_id, protocol_id). "
                        "No test metric is present. label_status=synthetic_not_a_label rows are not labels."}
    atomic_write_json(os.path.join(d, "manifest.json"), manifest)
    return d, manifest
