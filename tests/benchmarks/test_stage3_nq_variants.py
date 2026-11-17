"""Stage 3A.3: Nq x R variants of E3 (N = 20, Nd = Nq, G0, no crossover) are configuration only and reproducible."""
import os
import unittest
from unittest import mock

import numpy as np

from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_qnas_data, load_trace

BASE = "moqnas_topk_directed_noxover"
NEW = {"moqnas_topk_directed_noxover_q10r2": (10, 2), "moqnas_topk_directed_noxover_q20r1": (20, 1)}


class ConfigurationOnly(unittest.TestCase):
    def test_only_nq_and_r_change_and_n_is_20(self):
        b = V.load_yaml(os.path.join(VARIANTS_DIR, BASE + ".yaml"))
        for name, (q, r) in NEW.items():
            v = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(v)
            diff = {k for k in set(v) | set(b) if k != "name" and v.get(k) != b.get(k)}
            self.assertEqual(diff, {"num_quantum_ind", "repetition"}, name)
            self.assertEqual((v["num_quantum_ind"], v["repetition"]), (q, r))
            self.assertEqual(q * r, b["num_quantum_ind"] * b["repetition"])


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=400)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def test_effective_parameters_directions_and_updates(self):
        for name, (q, r) in NEW.items():
            m = self.ws.run(name, seed=2)
            eff = m["effective_parameters"]
            self.assertEqual((eff["num_quantum_ind"], eff["repetition"]), (q, r))
            self.assertEqual(len(eff["reference_directions"]), q)                 # Nd = Nq
            self.assertEqual(list(eff["individual_to_direction"]), list(range(q)))
            self.assertEqual(len(np.unique(np.round(eff["reference_directions"], 12), axis=0)), q)
            t = load_trace(self.ws.run_dir(m))
            self.assertEqual(len(t["row"]), 400)
            self.assertEqual(np.bincount(t["generation"]).tolist(), [20] * 20)   # N = 20 per generation
            data = load_qnas_data(self.ws.run_dir(m))
            self.assertEqual(sorted(data), list(range(1, 20)))                    # one PMF per update: 19 with B = 400
            P = np.asarray(data[max(data)]["net_probs"], float)
            self.assertEqual(P.shape[0], q)
            np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-9)

    def test_same_seed_is_identical(self):
        name = "moqnas_topk_directed_noxover_q20r1"
        a = self.ws.run(name, seed=3, out=os.path.join(self.ws.dir, "a"))
        b = self.ws.run(name, seed=3, out=os.path.join(self.ws.dir, "b"))
        ta = load_trace(self.ws.run_dir(a, os.path.join(self.ws.dir, "a")))
        tb = load_trace(self.ws.run_dir(b, os.path.join(self.ws.dir, "b")))
        for k in ("row", "generation", "position"):
            self.assertTrue(np.array_equal(ta[k], tb[k]))

    def test_resume_after_a_crash_is_identical(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        name = "moqnas_topk_directed_noxover_q20r1"
        full_out, out = os.path.join(self.ws.dir, "full"), os.path.join(self.ws.dir, "resumed")
        full = self.ws.run(name, seed=5, out=full_out)
        original, state = BenchmarkEvaluator.__call__, {"crashed": False}

        def crash_at_6(ev, params, nets, generation=None):
            if generation == 6 and not state["crashed"]:
                state["crashed"] = True
                raise KeyboardInterrupt("simulated crash")
            return original(ev, params, nets, generation=generation)

        with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
            with self.assertRaises(KeyboardInterrupt):
                self.ws.run(name, seed=5, out=out)
        resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 5, out, resume=True)
        self.assertEqual(resumed["resumed_from_generation"], 5)
        a, b = load_trace(self.ws.run_dir(full, full_out)), load_trace(self.ws.run_dir(resumed, out))
        self.assertTrue(np.array_equal(a["row"], b["row"]))
        pa, pb = load_qnas_data(self.ws.run_dir(full, full_out)), load_qnas_data(self.ws.run_dir(resumed, out))
        self.assertTrue(np.array_equal(pa[max(pa)]["net_probs"], pb[max(pb)]["net_probs"]))


if __name__ == "__main__":
    unittest.main()
