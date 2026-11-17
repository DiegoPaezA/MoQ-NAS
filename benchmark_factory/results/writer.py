"""Atomic, validated results. F0-F3 go to results/<eval_id>/<attempt>/result.json; F4 (official test, outside the
MVP) would only ever go to final_test/<eval_id>/<attempt>.json, never next to the labels."""
import os

from .. import schemas
from ..io import atomic_write_json


def result_path(root, eval_id, attempt):
    return os.path.join(root, eval_id, str(int(attempt)), "result.json")


class ResultExists(Exception):
    pass


def write_result(root, result, **kw):
    """Results are immutable: an existing (eval_id, attempt) is never overwritten (a re-run of the same contract
    must be a new attempt, e.g. via ``force``)."""
    schemas.require(schemas.validate_result(result), "result")
    path = result_path(root, result["eval_id"], result["attempt"])
    if os.path.exists(path):
        raise ResultExists(f"{path} exists; results are immutable")
    atomic_write_json(path, result, **kw)
    return path


def write_final_test(final_root, record):
    if record.get("fidelity_id") != "F4":
        raise ValueError("final_test/ holds F4 records only")
    bad = [k for k in record.get("metrics", {}) if not k.startswith("test_")]
    if bad:
        raise ValueError(f"final_test metrics must carry the test_ prefix: {bad}")
    path = os.path.join(final_root, record["eval_id"], f"{int(record['attempt'])}.json")
    atomic_write_json(path, record)
    return path
