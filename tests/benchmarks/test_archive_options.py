"""(5) identity/deduplication, (6) evaluated archive = ND of everything evaluated,
(7) no re-evaluation, (8) IDs, artefacts and checkpoints."""
import os
import unittest
from unittest import mock

import numpy as np

from algorithms.pareto.archive import genotype_key, id_age_key, oldest_per_genotype
from benchmarks.pareto_tools import nondominated_mask, to_min
from benchmarks.spaces import NATS_TSS
from tests.benchmarks._helpers import (Workspace, load_history, load_qnas_data, load_trace,
                                       trace_ids)

SENSES = ["max", "min"]


def trace_genotypes(ws, trace):
    return [NATS_TSS.from_arch_str(ws.table.arch_strs[r]) for r in trace["row"]]


class ArchiveHelpers(unittest.TestCase):
    def test_oldest_id_is_kept_per_genotype(self):
        ids = ["3_1", "1_4", "2_0", "1_2"]
        nets = np.array([[1, 2], [1, 2], [0, 0], [3, 3]])
        keep = oldest_per_genotype(ids, nets)
        self.assertEqual(sorted(ids[i] for i in keep), ["1_2", "1_4", "2_0"])

    def test_no_repetition_means_no_change(self):
        ids = ["0_0", "0_1", "1_0"]
        nets = np.array([[0, 1], [1, 0], [1, 1]])
        self.assertEqual(list(oldest_per_genotype(ids, nets)), [0, 1, 2])

    def test_genotype_keeps_noop_positions_and_continuous_genes(self):
        self.assertNotEqual(genotype_key([1, 6, 2]), genotype_key([1, 2, 6]))
        self.assertNotEqual(genotype_key([1, 2], [0.3]), genotype_key([1, 2], [0.4]))
        self.assertEqual(genotype_key([1, 2], np.zeros(0)), genotype_key([1, 2]))

    def test_id_age_is_numeric(self):
        self.assertLess(id_age_key("2_10"), id_age_key("10_2"))
        self.assertLess(id_age_key("2_3"), id_age_key("2_10"))


class ArchiveContents(unittest.TestCase):
    """Archive contents after every generation, checked against the trace."""

    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=400)
        cls.runs = {}
        for variant in ("moqnas_topk_directed_xover", "nsga2"):
            for src in ("evaluated", "survivors"):
                for ident in ("genotype", "id"):
                    m = cls.ws.run(variant, seed=2, archive_source=src, archive_identity=ident)
                    cls.runs[(variant, src, ident)] = cls.ws.run_dir(m)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def _per_generation(self, key):
        run_dir = self.runs[key]
        trace = load_trace(run_dir)
        ids = trace_ids(trace)
        genos = trace_genotypes(self.ws, trace)
        values = {i: v for i, v in zip(ids, trace["objectives"])}
        for gen, rec in sorted(load_history(run_dir).items()):
            members = rec[1]
            upto = trace["generation"] <= gen
            yield gen, members, trace, ids, genos, values, upto

    def test_evaluated_genotype_is_exact_nd_front_with_oldest_ids(self):
        for variant in ("moqnas_topk_directed_xover", "nsga2"):
            for gen, members, trace, ids, genos, values, upto in self._per_generation(
                    (variant, "evaluated", "genotype")):
                F = to_min(trace["objectives"][upto], SENSES)
                nd = nondominated_mask(F)
                cand_genos = [g for g, u in zip(genos, upto) if u]
                expected = {cand_genos[i] for i in np.flatnonzero(nd)}
                arch_genos = [genos[ids.index(m["id"])] for m in members]
                self.assertEqual(len(arch_genos), len(set(arch_genos)), f"{variant} g{gen}: repeated genotype")
                self.assertEqual(set(arch_genos), expected, f"{variant} g{gen}")
                first_id = {}
                for i, g in zip(ids, genos):
                    first_id.setdefault(g, i)
                for m, g in zip(members, arch_genos):
                    self.assertEqual(m["id"], first_id[g], f"{variant} g{gen}: not the oldest ID")

    def test_evaluated_id_contains_every_nd_evaluation(self):
        for variant in ("moqnas_topk_directed_xover", "nsga2"):
            for gen, members, trace, ids, genos, values, upto in self._per_generation(
                    (variant, "evaluated", "id")):
                F = to_min(trace["objectives"][upto], SENSES)
                nd = nondominated_mask(F)
                cand_ids = [i for i, u in zip(ids, upto) if u]
                self.assertEqual({m["id"] for m in members}, {cand_ids[i] for i in np.flatnonzero(nd)},
                                 f"{variant} g{gen}")

    def test_every_archive_is_mutually_nondominated_and_matches_the_trace(self):
        for key in self.runs:
            for gen, members, trace, ids, genos, values, upto in self._per_generation(key):
                vals = np.array([[m["val_accuracy"], m["inference_ms"]] for m in members])
                self.assertTrue(nondominated_mask(to_min(vals, SENSES)).all(), f"{key} g{gen}")
                for m, v in zip(members, vals):
                    self.assertIn(m["id"], values, f"{key}: archive ID never evaluated")
                    self.assertTrue(np.array_equal(values[m["id"]], v), f"{key}: values differ from trace")
                    g, _ = map(int, m["id"].split("_"))
                    self.assertLessEqual(g, gen)

    def test_genotype_identity_removes_repetitions(self):
        for variant in ("moqnas_topk_directed_xover", "nsga2"):
            for src in ("evaluated", "survivors"):
                for gen, members, trace, ids, genos, values, upto in self._per_generation(
                        (variant, src, "genotype")):
                    g = [genos[ids.index(m["id"])] for m in members]
                    self.assertEqual(len(g), len(set(g)), f"{variant}/{src} g{gen}")

    def test_no_extra_evaluations(self):
        for key, run_dir in self.runs.items():
            trace = load_trace(run_dir)
            self.assertEqual(len(trace["row"]), 400, key)
            pairs = list(zip(trace["generation"], trace["position"]))
            self.assertEqual(len(pairs), len(set(pairs)), key)
        # the archive option does not change what is evaluated before it acts
        a = load_trace(self.runs[("moqnas_topk_directed_xover", "evaluated", "genotype")])
        b = load_trace(self.runs[("moqnas_topk_directed_xover", "survivors", "id")])
        first = a["generation"] == 0
        self.assertTrue(np.array_equal(a["row"][first], b["row"][first]))


class Artefacts(unittest.TestCase):
    """Per-candidate artefact directories follow the archive (as with training)."""

    def _run(self, variant, src, ident):
        from benchmarks import variants as V
        from benchmarks.evaluator import BenchmarkEvaluator
        ws = Workspace(budget=200)
        try:
            v = V.load_yaml(ws.variant_path(variant, archive_source=src, archive_identity=ident))
            run_dir = os.path.join(ws.dir, "run")
            ev = BenchmarkEvaluator(ws.table, NATS_TSS, ws.protocol["objectives"])

            def eval_with_artefacts(params, nets, generation=None):
                for p in params:
                    d = os.path.join(run_dir, "results", f"gen_{generation}", f"{generation}_{p['candidate_id']}")
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, "id.txt"), "w") as f:
                        f.write(f"{generation}_{p['candidate_id']}")
                return ev(params, nets, generation=generation)

            np.random.seed(5)
            eng = V.build_engine(v, NATS_TSS, eval_with_artefacts, run_dir, 200,
                                 objective_names=ev.objective_names)
            eng.evolve()
            kept = sorted(os.listdir(os.path.join(run_dir, "archive")))
            self.assertEqual(kept, sorted(eng.pareto_global_ids), (variant, src, ident))
            for k in kept:
                with open(os.path.join(run_dir, "archive", k, "id.txt")) as f:
                    self.assertEqual(f.read(), k)
            self.assertEqual(os.listdir(os.path.join(run_dir, "results")), [])
        finally:
            ws.cleanup()

    def test_archive_dirs_match_archive_ids(self):
        for variant in ("moqnas_topk_directed_xover", "nsga2"):
            for src, ident in (("evaluated", "genotype"), ("survivors", "id")):
                self._run(variant, src, ident)


class CheckpointResume(unittest.TestCase):
    def _interrupted_vs_continuous(self, variant):
        from benchmarks.evaluator import BenchmarkEvaluator
        ws = Workspace(budget=240)
        try:
            full = ws.run(variant, seed=9, out=os.path.join(ws.dir, "full"))
            original = BenchmarkEvaluator.__call__
            state = {"crashed": False}

            def crash_at_6(self, params, nets, generation=None):
                if generation == 6 and not state["crashed"]:
                    state["crashed"] = True
                    raise KeyboardInterrupt("simulated crash")
                return original(self, params, nets, generation=generation)

            out = os.path.join(ws.dir, "resumed")
            with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
                with self.assertRaises(KeyboardInterrupt):
                    ws.run(variant, seed=9, out=out)
            from run_benchmark_search import run_one
            resumed = run_one(ws.protocol_path, ws.variant_path(variant), 9, out, resume=True)
            self.assertEqual(resumed["resumed_from_generation"], 5)
            a, b = load_trace(ws.run_dir(full, os.path.join(ws.dir, "full"))), load_trace(ws.run_dir(resumed, out))
            for k in ("row", "generation", "position", "objectives"):
                self.assertTrue(np.array_equal(a[k], b[k]), (variant, k))
            self.assertEqual(full["final_archive"], resumed["final_archive"])
            if variant.startswith("moqnas"):
                pa = load_qnas_data(ws.run_dir(full, os.path.join(ws.dir, "full")))
                pb = load_qnas_data(ws.run_dir(resumed, out))
                last = max(pa)
                self.assertTrue(np.array_equal(pa[last]["net_probs"], pb[last]["net_probs"]))
        finally:
            ws.cleanup()

    def test_moqnas_evaluated_genotype(self):
        self._interrupted_vs_continuous("moqnas_topk_directed_xover")

    def test_moqnas_survivors_id(self):
        self._interrupted_vs_continuous("moqnas_topk_directed_xover__archive_survivors_id")

    def test_nsga2(self):
        self._interrupted_vs_continuous("nsga2")

    def test_default_options_do_not_change_checkpoint_identity(self):
        """Checkpoints written before the archive options existed stay resumable."""
        from benchmarks import variants as V
        ws = Workspace(budget=100)
        try:
            for name, extra in (("moqnas_topk_directed_xover__archive_survivors_id", False),
                                ("moqnas_topk_directed_xover", True)):
                v = V.load_yaml(ws.variant_path(name))
                from benchmarks.evaluator import BenchmarkEvaluator
                ev = BenchmarkEvaluator(ws.table, NATS_TSS, ws.protocol["objectives"])
                eng = V.build_engine(v, NATS_TSS, ev, os.path.join(ws.dir, name), 100)
                block = eng._checkpoint_config_block()
                self.assertEqual("archive_source" in block, extra)
                self.assertEqual("archive_identity" in block, extra)
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
