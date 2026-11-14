"""(2) No training, (4) genotype <-> architecture, evaluator contract and counters."""
import os
import subprocess
import sys
import unittest

import numpy as np

from benchmarks.evaluator import BenchmarkEvaluator
from benchmarks.spaces import NATS_SSS, NATS_TSS
from tests.benchmarks._helpers import ROOT, Workspace, load_trace


class GenotypeArchitecture(unittest.TestCase):
    def test_tss_bijection_exhaustive(self):
        genos = list(NATS_TSS.enumerate_genotypes())
        strs = [NATS_TSS.genotype_to_arch_str(g) for g in genos]
        self.assertEqual(len(genos), 15625)
        self.assertEqual(len(set(strs)), 15625)
        for g, s in zip(genos, strs):
            self.assertEqual(NATS_TSS.from_arch_str(s), g)

    def test_tss_reference_example(self):
        self.assertEqual(
            NATS_TSS.genotype_to_arch_str([3, 3, 4, 1, 3, 1]),
            "|nor_conv_3x3~0|+|nor_conv_3x3~0|avg_pool_3x3~1|+|skip_connect~0|nor_conv_3x3~1|skip_connect~2|")

    def test_tss_edge_order_matches_official_template(self):
        # gene k is the k-th edge of the string: 0->1, 0->2, 1->2, 0->3, 1->3, 2->3
        s = NATS_TSS.genotype_to_arch_str([0, 1, 2, 3, 4, 0])
        self.assertEqual(s, "|none~0|+|skip_connect~0|nor_conv_1x1~1|+|nor_conv_3x3~0|avg_pool_3x3~1|none~2|")

    def test_sss_bijection_exhaustive(self):
        strs = {NATS_SSS.genotype_to_arch_str(g): g for g in NATS_SSS.enumerate_genotypes()}
        self.assertEqual(len(strs), 32768)
        for s, g in strs.items():
            self.assertEqual(NATS_SSS.from_arch_str(s), g)

    def test_invalid_strings_rejected(self):
        for bad in ("|none~0|+|none~0|", "|conv~0|+|none~0|none~1|+|none~0|none~1|none~2|",
                    "|none~1|+|none~0|none~1|+|none~0|none~1|none~2|"):
            with self.assertRaises(ValueError):
                NATS_TSS.from_arch_str(bad)

    def test_none_is_an_ordinary_category(self):
        # TSS 'none' removes one edge; it is not a sequential NoOp and nothing is truncated.
        g = [0, 3, 3, 3, 3, 3]
        self.assertEqual(NATS_TSS.decode(g), ["none"] + ["nor_conv_3x3"] * 5)


class Evaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace()

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def make(self, **kw):
        return BenchmarkEvaluator(self.ws.table, NATS_TSS, self.ws.protocol["objectives"], **kw)

    def test_values_are_the_table_row_and_rng_is_untouched(self):
        ev = self.make()
        genos = [(0, 1, 2, 3, 4, 0), (3, 3, 3, 3, 3, 3)]
        nets = [NATS_TSS.decode(g) for g in genos]
        state = np.random.get_state()
        res = ev([{"candidate_id": 0}, {"candidate_id": 1}], nets, generation=0)
        after = np.random.get_state()
        self.assertTrue(all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
                            for a, b in zip(state, after)))
        for cid, g in enumerate(genos):
            row = self.ws.table.row_of(NATS_TSS.genotype_to_arch_str(g))
            self.assertEqual(res[cid]["val_accuracy"], self.ws.table.column("val_acc")[row])
            self.assertEqual(res[cid]["inference_ms"], self.ws.table.column("latency_ms")[row])

    def test_repeated_architectures_are_counted(self):
        ev = self.make()
        net = NATS_TSS.decode((1, 1, 1, 1, 1, 1))
        res = ev([{"candidate_id": 0}, {"candidate_id": 1}], [net, net], generation=0)
        self.assertEqual(res[0], res[1])
        self.assertEqual(ev.counters()["evaluation_requests"], 2)
        self.assertEqual(ev.counters()["unique_architectures"], 1)

    def test_missing_value_is_an_error_not_zero(self):
        from benchmarks.table import BenchmarkTable
        t = self.ws.table
        cols = {k: v.copy() for k, v in t.columns.items()}
        cols["latency_ms"][0] = np.nan
        broken = BenchmarkTable(t.arch_strs, cols, t.metadata)
        ev = BenchmarkEvaluator(broken, NATS_TSS, self.ws.protocol["objectives"])
        with self.assertRaises(ValueError):
            ev([{"candidate_id": 0}], [NATS_TSS.decode(NATS_TSS.from_arch_str(t.arch_strs[0]))])

    def test_test_split_rejected_in_search(self):
        objs = [{"name": "test_accuracy", "column": "test_acc"},
                {"name": "inference_ms", "column": "latency_ms"}]
        with self.assertRaises(ValueError):
            BenchmarkEvaluator(self.ws.table, NATS_TSS, objs)
        BenchmarkEvaluator(self.ws.table, NATS_TSS, objs, allow_test_in_search=True)

    def test_objective_names_must_match_one_sense_rule(self):
        for bad in ("latency_ms", "accuracy_params"):
            with self.assertRaises(ValueError):
                BenchmarkEvaluator(self.ws.table, NATS_TSS,
                                   [{"name": bad, "column": "latency_ms"}])

    def test_declared_sense_must_agree(self):
        with self.assertRaises(ValueError):   # a 'max' column used as a minimised objective
            BenchmarkEvaluator(self.ws.table, NATS_TSS, [{"name": "params_x", "column": "val_acc"}])


class NoTraining(unittest.TestCase):
    def test_search_never_builds_or_trains_a_network(self):
        """Runs a full search in a fresh interpreter in which building any
        torch module raises, then checks that no training module was imported."""
        code = f"""
import sys, torch
sys.path.insert(0, {ROOT!r})
def boom(*a, **k):
    raise RuntimeError('a network was built')
torch.nn.Module.__init__ = boom
from tests.benchmarks._helpers import Workspace
ws = Workspace(budget=100)
for v in ('moqnas_topk_directed_xover', 'nsga2', 'random_search'):
    m = ws.run(v)
    assert m['status'] == 'ok'
bad = [m for m in ('core.evaluation', 'core.cnn.master', 'core.cnn.model', 'core.eval_cache') if m in sys.modules]
assert not bad, bad
ws.cleanup()
print('OK')
"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn("OK", r.stdout)


class TraceAndBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=200)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def test_budget_is_exact_for_every_engine(self):
        for v in ("moqnas_topk_directed_xover", "moqnas_frozen_noxover", "nsga2", "nsga3", "random_search"):
            m = self.ws.run(v)
            t = load_trace(self.ws.run_dir(m))
            self.assertEqual(len(t["eval_no"]), 200, v)
            self.assertEqual(m["counters"]["engine_total_eval"], 200, v)
            self.assertEqual(list(t["eval_no"]), list(range(200)), v)

    def test_same_seed_same_trace_different_seed_different_trace(self):
        def trace(seed, tag):
            out = self.ws.out + tag
            return load_trace(self.ws.run_dir(self.ws.run("moqnas_topk_directed_xover", seed=seed, out=out), out))
        a, b, c = trace(3, "_a"), trace(3, "_b"), trace(4, "_c")
        self.assertTrue(np.array_equal(a["row"], b["row"]))
        self.assertTrue(np.array_equal(a["objectives"], b["objectives"]))
        self.assertFalse(np.array_equal(a["row"], c["row"]))


if __name__ == "__main__":
    unittest.main()
