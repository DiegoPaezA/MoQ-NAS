"""Symmetry test (after 4B): the X1 duplicate elimination applied to MOQNAS (benchmarks/dedup.py)."""
import os
import unittest

import numpy as np

from benchmarks import variants as V
from benchmarks.dedup import MOQNASDuplicateEliminationMixin, dedup_class
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_qnas_data, load_trace

PAIRS = {"moqnas_topk_directed_noxover_dedup": "moqnas_topk_directed_noxover",
         "moqnas_topk_directed_noxover_c4_dedup": "moqnas_topk_directed_noxover_c4",
         "moqnas_frozen_noxover_dedup": "moqnas_frozen_noxover"}


class _FakeSampler:
    """Base with the engine interface: each call draws a new iota and a fixed sequence of batches."""

    def __init__(self, batches):
        self._batches = list(batches)
        self.qpop_net = type("Q", (), {})()
        self.calls = 0

    def generate_classical(self):
        self.random = 100.0 + self.calls
        nets = np.asarray(self._batches[min(self.calls, len(self._batches) - 1)], dtype=int)
        self.qpop_net._parent_map = np.tile(np.arange(2), len(nets) // 2)
        self.calls += 1
        return np.zeros((len(nets), 0)), nets

    def multiobjective_fitness(self):
        return np.zeros((len(self.classical_nets), 2))


class Fake(MOQNASDuplicateEliminationMixin, _FakeSampler):
    pass


class MixinSemantics(unittest.TestCase):
    def test_rejects_history_and_batch_repeats_and_keeps_the_first_intensity(self):
        a, b, c, d = [0, 0], [1, 1], [2, 2], [3, 3]
        e = Fake([[a, a, b, a], [c, b, a, d]])
        e.setup_duplicate_elimination(5)
        e._evaluated_genotypes = {tuple(b)}
        params, nets = e.generate_classical()
        self.assertEqual([tuple(x) for x in nets[:3]], [tuple(a), tuple(c), tuple(d)])
        self.assertEqual(e.random, 100.0)                          # iota of the first round
        self.assertEqual(e.qpop_net._parent_map.tolist()[:3], [0, 0, 1])
        self.assertEqual(params.shape, (4, 0))
        s = e.dedup_stats
        self.assertEqual(s["forced_duplicates"], 1)                # second round repeats -> limit 5 rounds
        self.assertEqual(s["sampling_rounds"], 5)
        self.assertEqual(s["candidate_samples"], 4 + 4 * 4)

    def test_history_is_updated_by_evaluation(self):
        e = Fake([[[0, 1], [1, 0]]])
        e.setup_duplicate_elimination(3)
        _, e.classical_nets = e.generate_classical()
        e.multiobjective_fitness()
        self.assertEqual(e._evaluated_genotypes, {(0, 1), (1, 0)})

    def test_dedup_class_picks_the_moqnas_mixin(self):
        from algorithms.qnas.moqnas import MOQNAS
        cls = dedup_class(MOQNAS)
        self.assertTrue(issubclass(cls, MOQNASDuplicateEliminationMixin))
        self.assertEqual(cls.__name__, "MOQNAS")


class VariantsAreConfigurationOnly(unittest.TestCase):
    def test_only_the_dedup_keys_are_added(self):
        for new, base in PAIRS.items():
            v = V.load_yaml(os.path.join(VARIANTS_DIR, new + ".yaml"))
            b = V.load_yaml(os.path.join(VARIANTS_DIR, base + ".yaml"))
            V.validate_variant(v)
            self.assertEqual({k for k in set(v) | set(b) if k != "name" and v.get(k) != b.get(k)},
                             {"eliminate_duplicates", "duplicate_retry_limit"}, new)

    def test_retry_limit_is_required(self):
        b = V.load_yaml(os.path.join(VARIANTS_DIR, "moqnas_topk_directed_noxover.yaml"))
        with self.assertRaises(ValueError):
            V.validate_variant({**b, "eliminate_duplicates": True})
        with self.assertRaises(ValueError):
            V.validate_variant({**b, "duplicate_retry_limit": 50})


class RunsWithDedup(unittest.TestCase):
    def test_runs_request_only_new_architectures_and_keep_the_pmf_rules(self):
        ws = Workspace(budget=400)
        try:
            m0 = ws.run("moqnas_topk_directed_noxover")
            self.assertNotIn("dedup_stats", m0)
            self.assertNotIn("eliminate_duplicates", m0["effective_parameters"])
            for name in PAIRS:
                m = ws.run(name)
                eff = m["effective_parameters"]
                self.assertTrue(eff["eliminate_duplicates"])
                self.assertEqual(eff["duplicate_retry_limit"], 50)
                t = load_trace(ws.run_dir(m))
                s = m["dedup_stats"]
                self.assertEqual(len(t["row"]), 400)
                self.assertEqual(len(np.unique(t["row"])), 400 - s["forced_duplicates"])
                self.assertEqual(s["generations"], 20)
                data = load_qnas_data(ws.run_dir(m))
                for rec in data.values():
                    P = np.asarray(rec["net_probs"], float)
                    np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-9)
                    self.assertLessEqual(P.max(), 0.9 + 1e-9)
                    if name == "moqnas_frozen_noxover_dedup":
                        np.testing.assert_allclose(P, 0.2)          # dedup never touches the PMF
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
