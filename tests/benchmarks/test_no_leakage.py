"""The search only sees the objective columns of the protocol: never the exact
front, the ideal/nadir, the indicators or the test values (roadmap stage 1)."""
import ast
import glob
import os
import unittest
from unittest import mock

import numpy as np

from benchmarks.table import BenchmarkTable
from tests.benchmarks._helpers import ROOT, Workspace, load_trace

ANALYSIS_MODULES = ("benchmarks.indicators", "benchmarks.diagnostics", "benchmarks.pareto_tools",
                    "scripts.benchmarks")
SEARCH_CODE = (["run_benchmark_search.py", "benchmarks/evaluator.py", "benchmarks/variants.py",
                "benchmarks/spaces.py", "benchmarks/table.py", "benchmarks/provenance.py"]
               + glob.glob("algorithms/**/*.py", root_dir=ROOT, recursive=True))
VARIANTS = ("moqnas_topk_directed_xover", "moqnas_frozen_xover", "nsga2", "nsga3", "random_search")


class NoLeakage(unittest.TestCase):
    def test_search_code_does_not_import_analysis_modules(self):
        for rel in SEARCH_CODE:
            with open(os.path.join(ROOT, rel)) as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level and rel.startswith("benchmarks/"):
                        mod = "benchmarks." + mod if mod else "benchmarks"
                    names = [mod] + [f"{mod}.{a.name}" for a in node.names]
                for n in names:
                    self.assertFalse(n.startswith(ANALYSIS_MODULES), f"{rel} imports {n}")

    def test_indicators_are_never_called_during_a_search(self):
        def boom(*a, **k):
            raise AssertionError("an analysis function was called during the search")
        ws = Workspace(budget=100)
        try:
            with mock.patch("benchmarks.pareto_tools.nondominated_mask", boom), \
                    mock.patch("benchmarks.pareto_tools.hypervolume", boom), \
                    mock.patch("benchmarks.indicators.build_reference", boom), \
                    mock.patch("benchmarks.diagnostics.reference_front", boom):
                for v in VARIANTS:
                    self.assertEqual(ws.run(v)["status"], "ok", v)
        finally:
            ws.cleanup()

    def test_non_objective_columns_do_not_influence_the_search(self):
        """Permuting every column the protocol does not use as an objective
        (test accuracy, other costs) leaves the whole search unchanged."""
        a, b = Workspace(budget=200), Workspace(budget=200)
        try:
            used = {o["column"] for o in b.protocol["objectives"]}
            rng = np.random.default_rng(3)
            cols = {k: (v if k in used else rng.permutation(v)) for k, v in b.table.columns.items()}
            self.assertFalse(np.array_equal(cols["test_acc"], b.table.columns["test_acc"]))
            BenchmarkTable(b.table.arch_strs, cols, b.table.metadata).save(b.table_path)
            for v in VARIANTS:
                ma, mb = a.run(v, seed=4), b.run(v, seed=4)
                ta, tb = load_trace(a.run_dir(ma)), load_trace(b.run_dir(mb))
                for k in ("row", "generation", "position", "objectives"):
                    self.assertTrue(np.array_equal(ta[k], tb[k]), (v, k))
                self.assertEqual(ma["final_archive"], mb["final_archive"], v)
                self.assertNotEqual(ma["table"]["sha256"], mb["table"]["sha256"])
        finally:
            a.cleanup()
            b.cleanup()

    def test_test_columns_are_rejected_as_objectives(self):
        ws = Workspace(budget=100)
        try:
            ws.protocol["objectives"][0]["column"] = "test_acc"
            ws.protocol_path = ws.write("protocol.yaml", ws.protocol)
            with self.assertRaises(ValueError):
                ws.run("nsga2")
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
