"""Stage 3A.4: ``ref_dir_count`` (Nd < Nq shared directions, map i % Nd) is isolated, reversible and reproducible."""
import os
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmarks import geometry as Gm
from benchmarks import pmf_audit as A
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_qnas_data, load_trace

Q20 = "moqnas_topk_directed_noxover_q20r1"
Q5 = "moqnas_topk_directed_noxover"
ND = {"moqnas_topk_directed_noxover_q20r1_nd5": 5, "moqnas_topk_directed_noxover_q20r1_nd10": 10}


def same_run(test, da, db):
    ta, tb = load_trace(da), load_trace(db)
    for k in ("row", "generation", "position"):
        test.assertTrue(np.array_equal(ta[k], tb[k]), k)
    pa, pb = load_qnas_data(da), load_qnas_data(db)
    test.assertEqual(sorted(pa), sorted(pb))
    for g in pa:
        test.assertTrue(np.array_equal(pa[g]["net_probs"], pb[g]["net_probs"]), g)


class Validation(unittest.TestCase):
    def test_valid_and_invalid_counts(self):
        for nd in (None, 1, 2, 4, 5, 10, 20):
            Gm.validate_ref_dir_count(nd, 20)
        for nd in (0, 3, 6, 21, -5, True, 5.0, "5"):
            with self.assertRaises(ValueError, msg=repr(nd)):
                Gm.validate_ref_dir_count(nd, 20)

    def test_variants_differ_from_q20r1_only_in_ref_dir_count(self):
        b = V.load_yaml(os.path.join(VARIANTS_DIR, Q20 + ".yaml"))
        self.assertNotIn("ref_dir_count", b)                 # absent = original meaning and hash
        for name, nd in ND.items():
            v = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(v)
            self.assertEqual({k for k in set(v) | set(b) if k != "name" and v.get(k) != b.get(k)}, {"ref_dir_count"})
            self.assertEqual(v["ref_dir_count"], nd)

    def test_q5r4_rejects_more_directions_than_individuals(self):
        v = V.load_yaml(os.path.join(VARIANTS_DIR, Q5 + ".yaml"))
        for nd in (10, 20):
            with self.assertRaises(ValueError):
                V.validate_variant({**v, "ref_dir_count": nd})


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=400)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def out(self, tag):
        return os.path.join(self.ws.dir, tag)

    def test_null_and_nd_equal_nq_are_the_original_run(self):
        base = self.ws.run(Q20, seed=4, out=self.out("base"))
        self.assertNotIn("ref_dir_count", base["effective_parameters"])     # default run_meta unchanged
        for tag, nd in (("null", None), ("nd20", 20)):
            m = self.ws.run(Q20, seed=4, out=self.out(tag), ref_dir_count=nd)
            same_run(self, self.ws.run_dir(base, self.out("base")), self.ws.run_dir(m, self.out(tag)))
        q5 = self.ws.run(Q5, seed=4, out=self.out("q5"))
        q5b = self.ws.run(Q5, seed=4, out=self.out("q5nd5"), ref_dir_count=5)
        same_run(self, self.ws.run_dir(q5, self.out("q5")), self.ws.run_dir(q5b, self.out("q5nd5")))

    def test_directions_assignment_and_record(self):
        q5 = self.ws.run(Q5, seed=2, out=self.out("ref5"))
        for name, nd in ND.items():
            m = self.ws.run(name, seed=2, out=self.out("eff"))
            eff = m["effective_parameters"]
            self.assertEqual(eff["ref_dir_count"], nd)
            self.assertEqual((eff["num_quantum_ind"], eff["repetition"]), (20, 1))
            self.assertEqual(len(eff["reference_directions"]), nd)
            self.assertEqual(eff["individual_to_direction"], [i % nd for i in range(20)])
            self.assertEqual(np.bincount(eff["individual_to_direction"]).tolist(), [20 // nd] * nd)   # balanced
            self.assertEqual(len(np.unique(np.round(eff["reference_directions"], 12), axis=0)), nd)
            if nd == 5:      # the same 5 G0 directions as Q5R4: F4b isolates the number of PMFs
                self.assertEqual(eff["reference_directions"], q5["effective_parameters"]["reference_directions"])
            t = load_trace(self.ws.run_dir(m, self.out("eff")))
            self.assertEqual(np.bincount(t["generation"]).tolist(), [20] * 20)
            data = load_qnas_data(self.ws.run_dir(m, self.out("eff")))
            self.assertEqual(sorted(data), list(range(1, 20)))

    def test_shared_direction_means_shared_elites(self):
        m = self.ws.run("moqnas_topk_directed_noxover_q20r1_nd5", seed=3, out=self.out("elites"))
        run = A.load_run(self.ws.run_dir(m, self.out("elites")))
        h = A.helper_for(run)
        diverged = False
        for g in run.gens[::4]:
            E = A.direction_elites(run, h, g)
            for i in range(20):
                for j in range(i + 1, 20):
                    if i % 5 == j % 5:
                        self.assertTrue(np.array_equal(E[i], E[j]), (g, i, j))
            self.assertFalse(all(np.array_equal(E[0], E[d]) for d in range(1, 5)), g)
        P = run.P[max(run.gens)]
        diverged = any(not np.array_equal(P[i], P[i + 5]) for i in range(15))
        self.assertTrue(diverged)   # same target, different update masks: the PMFs are not forced to be equal

    def test_crossover_donor_follows_the_shared_direction(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from benchmarks.spaces import NATS_TSS
        with open(os.path.join(VARIANTS_DIR, "moqnas_topk_directed_xover.yaml")) as f:
            v = yaml.safe_load(f)
        v.update(num_quantum_ind=20, repetition=1, ref_dir_count=5)
        ev = BenchmarkEvaluator(self.ws.table, NATS_TSS, self.ws.protocol["objectives"])
        eng = V.build_engine(v, NATS_TSS, ev, self.out("xover"), budget=400, seed=1)
        rng = np.random.default_rng(0)
        eng.pareto_global_population = rng.integers(0, 5, size=(30, NATS_TSS.num_genes))
        eng.pareto_global_fitnesses = rng.random((30, 2))
        eng.qpop_net._parent_map = np.arange(20)
        parents = eng._get_directional_parents(np.arange(20))
        for i in range(20):
            self.assertTrue(np.array_equal(parents[i], parents[i % 5]))

    def test_resume_identical_and_other_nd_rejected(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        name = "moqnas_topk_directed_noxover_q20r1_nd5"
        full = self.ws.run(name, seed=5, out=self.out("full"))
        original, state = BenchmarkEvaluator.__call__, {"crashed": False}

        def crash_at_6(ev, params, nets, generation=None):
            if generation == 6 and not state["crashed"]:
                state["crashed"] = True
                raise KeyboardInterrupt("simulated crash")
            return original(ev, params, nets, generation=generation)

        with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
            with self.assertRaises(KeyboardInterrupt):
                self.ws.run(name, seed=5, out=self.out("res"))
        with open(os.path.join(VARIANTS_DIR, name + ".yaml")) as f:
            other = yaml.safe_load(f)
        other["ref_dir_count"] = 10                      # same name and run dir, different Nd
        with self.assertRaises(RuntimeError):
            run_one(self.ws.protocol_path, self.ws.write("other_nd.yaml", other), 5, self.out("res"), resume=True)
        resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 5, self.out("res"), resume=True)
        self.assertEqual(resumed["resumed_from_generation"], 5)
        self.assertEqual(resumed["effective_parameters"]["individual_to_direction"], [i % 5 for i in range(20)])
        same_run(self, self.ws.run_dir(full, self.out("full")), self.ws.run_dir(resumed, self.out("res")))


if __name__ == "__main__":
    unittest.main()
