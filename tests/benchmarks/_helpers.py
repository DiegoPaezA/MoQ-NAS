"""Shared fixtures for the benchmark tests: synthetic table, protocol and variants on disk."""
import copy
import os
import pickle
import shutil
import tempfile

import numpy as np
import yaml

from benchmarks.spaces import NATS_TSS
from benchmarks.synthetic import synthetic_table

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VARIANTS_DIR = os.path.join(ROOT, "benchmark_configs", "variants")

_TABLE_CACHE = {}


class Workspace:
    """Temporary directory with a synthetic complete TSS table and a protocol."""

    def __init__(self, budget=200):
        self.dir = tempfile.mkdtemp(prefix="bench_test_")
        key = "tss"
        if key not in _TABLE_CACHE:
            _TABLE_CACHE[key] = synthetic_table(NATS_TSS)
        self.table = _TABLE_CACHE[key]
        self.table_path = os.path.join(self.dir, "synthetic_tss.npz")
        self.table.save(self.table_path)
        self.protocol = {
            "name": "synthetic_test", "source": "test", "space": "nats_tss",
            "table": self.table_path,
            "objectives": [{"name": "val_accuracy", "column": "val_acc"},
                           {"name": "inference_ms", "column": "latency_ms"}],
            "budget": budget, "allow_test_in_search": False,
        }
        self.protocol_path = self.write("protocol.yaml", self.protocol)
        self.out = os.path.join(self.dir, "runs")

    def write(self, name, data):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        return path

    def variant_path(self, name, **overrides):
        with open(os.path.join(VARIANTS_DIR, name + ".yaml")) as f:
            v = yaml.safe_load(f)
        if overrides:
            v = copy.deepcopy(v)
            v.update(overrides)
            v["name"] = name + "__" + "_".join(f"{k}-{overrides[k]}" for k in sorted(overrides))
        return self.write(v["name"] + ".yaml", v)

    def run(self, variant, seed=1, out=None, **overrides):
        from run_benchmark_search import run_one
        return run_one(self.protocol_path, self.variant_path(variant, **overrides), seed,
                       out or self.out)

    def run_dir(self, meta, out=None):
        return os.path.join(out or self.out, meta["protocol"]["name"], meta["variant"]["name"],
                            f"seed_{meta['seed']:03d}")

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def load_trace(run_dir):
    with np.load(os.path.join(run_dir, "eval_trace.npz")) as d:
        return {k: d[k] for k in d.files}


def load_history(run_dir):
    with open(os.path.join(run_dir, "pareto_history.pkl"), "rb") as f:
        return pickle.load(f)


def load_qnas_data(run_dir):
    with open(os.path.join(run_dir, "data_QNAS.pkl"), "rb") as f:
        return pickle.load(f)


def trace_ids(trace):
    return [f"{g}_{p}" for g, p in zip(trace["generation"], trace["position"])]
