"""Merge result trees from several workers: one row per eval_id (the latest completed attempt). Identical
duplicates collapse; different contents for the same (eval_id, attempt) are reported as conflicts and resolved
deterministically (lowest content hash), never silently."""
import json
import os

from .. import ids, schemas


def scan(root):
    for eval_id in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, eval_id)
        if not os.path.isdir(d):
            continue
        for att in sorted(os.listdir(d)):
            p = os.path.join(d, att, "result.json")
            if os.path.isfile(p):
                with open(p) as f:
                    yield p, json.load(f)


def merge(roots):
    by_key, conflicts, sources = {}, [], {}
    for root in roots:
        for path, r in scan(root):
            schemas.require(schemas.validate_result(r), f"result {path}")
            key = (r["eval_id"], int(r["attempt"]))
            h = ids.sha256_hex(ids.canonical_json(r))
            if key in by_key and by_key[key][0] != h:
                conflicts.append({"eval_id": key[0], "attempt": key[1], "paths": [sources[key], path]})
                if h < by_key[key][0]:
                    by_key[key], sources[key] = (h, r), path
            elif key not in by_key:
                by_key[key], sources[key] = (h, r), path
    out = {}
    for (eid, att), (_, r) in sorted(by_key.items()):
        if eid not in out or att > out[eid]["attempt"]:
            out[eid] = r
    return out, conflicts
