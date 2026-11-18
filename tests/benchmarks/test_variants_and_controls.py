"""(3) empty continuous chromosome, (9) effective parameters, (10) frozen-PMF controls,
plus the schema of protocols and variants."""
import glob
import os
import unittest
from collections import OrderedDict
from unittest import mock

import numpy as np

from benchmarks import variants as V
from benchmarks.evaluator import BenchmarkEvaluator
from benchmarks.spaces import NATS_TSS
from tests.benchmarks._helpers import ROOT, VARIANTS_DIR, Workspace, load_qnas_data


def rng_state_equal(a, b):
    return all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b))


class EmptyContinuousChromosome(unittest.TestCase):
    def setUp(self):
        from algorithms.qnas.population import QPopulationParams
        self.qp = QPopulationParams(num_quantum_ind=5, params_ranges=OrderedDict(), repetition=4,
                                    crossover_rate=0.0, update_quantum_rate=0.5)

    def test_generation_and_update_without_random_draws(self):
        np.random.seed(0)
        before = np.random.get_state()
        pop = self.qp.generate_classical()
        self.assertEqual(pop.shape, (20, 0))
        self.qp.current_pop = pop
        self.qp.update_quantum(intensity=0.7)
        self.assertTrue(rng_state_equal(before, np.random.get_state()))
        self.assertEqual(self.qp.lower.shape, (5, 0))

    def test_decode_gives_only_the_candidate_id(self):
        self.assertEqual(self.qp.chromosome.decode(np.zeros(0)), {})

    def test_non_empty_chromosome_still_rejects_an_empty_population(self):
        from algorithms.qnas.population import QPopulationParams
        qp = QPopulationParams(5, OrderedDict(x=[0.0, 1.0]), 4, 0.0, 0.5)
        qp.current_pop = np.zeros((0, 1))
        with self.assertRaises(RuntimeError):
            qp.update_quantum(0.5)

    def test_full_moqnas_run_and_checkpoint_state(self):
        ws = Workspace(budget=100)
        try:
            m = ws.run("moqnas_topk_directed_xover")
            self.assertEqual(m["effective_parameters"]["continuous_genes"], 0)
            import pickle
            with open(os.path.join(ws.run_dir(m), "checkpoint.pkl"), "rb") as f:
                ck = pickle.load(f)
            self.assertEqual(ck["engine_state"]["qpop_params"]["lower"].shape, (5, 0))
        finally:
            ws.cleanup()


class SchemaAndEffectiveParameters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=200)
        cls.ev = BenchmarkEvaluator(cls.ws.table, NATS_TSS, cls.ws.protocol["objectives"])
        # The G1/G2 direction geometries are defined for three objectives only.
        cls.ev3 = BenchmarkEvaluator(cls.ws.table, NATS_TSS, cls.ws.protocol["objectives"]
                                     + [{"name": "params", "column": "params"}])

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    # Fixed run seed: only ``ref_dir_rotation: seed`` reads it, and 2 gives a non-zero rotation.
    SEED = 2

    def build(self, name, **over):
        v = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
        v.update(over)
        ev = self.ev3 if v.get("ref_dir_geometry", "engine") != "engine" else self.ev
        return v, V.build_engine(v, NATS_TSS, ev, os.path.join(self.ws.dir, name), 200,
                                 seed=self.SEED)

    def test_every_shipped_config_validates(self):
        for p in glob.glob(os.path.join(ROOT, "benchmark_configs", "protocols", "*.yaml")):
            proto = V.load_yaml(p)
            if proto.get("space") == "nss_v1a":   # native space: its own runner and validator (NSS-0)
                from benchmarks.nss_run import validate_protocol as validate_nss
                validate_nss(proto)
                continue
            V.validate_protocol(proto)
        for p in glob.glob(os.path.join(VARIANTS_DIR, "*.yaml")):
            v = V.load_yaml(p)
            if str(v.get("algorithm", "")).startswith("external_"):
                continue                  # original code run through an adapter (tests/benchmarks/test_stageA_competitive.py)
            V.validate_variant(v)

    def test_missing_or_unknown_keys_are_rejected(self):
        v = V.load_yaml(os.path.join(VARIANTS_DIR, "moqnas_topk_directed_xover.yaml"))
        for bad in ({k: x for k, x in v.items() if k != "moead_q_low"}, {**v, "typo_key": 1},
                    {**v, "archive_source": "everything"}, {**v, "elite_mode": "moead"}):
            with self.assertRaises(ValueError):
                V.validate_variant(bad)

    def test_effective_parameters_match_every_variant(self):
        for p in sorted(glob.glob(os.path.join(VARIANTS_DIR, "*.yaml"))):
            name = os.path.basename(p)[:-5]
            if str(V.load_yaml(p).get("algorithm", "")).startswith("external_"):
                continue                  # not built by this engine
            v, eng = self.build(name)
            eff = V.effective_parameters(eng)
            self.assertEqual(V.verify_effective(v, eff, 200), [], name)

    def test_mismatch_is_detected(self):
        v, eng = self.build("moqnas_topk_directed_xover")
        eng.qpop_net.moea_helper.moead_q_low = 0.3
        self.assertTrue(V.verify_effective(v, V.effective_parameters(eng), 200))

    def test_quantile_and_top_p_really_change_the_targets(self):
        _, eng = self.build("moqnas_topk_directed_xover")
        h = eng.qpop_net.moea_helper
        rng = np.random.default_rng(0)
        pool = rng.integers(0, 5, size=(40, 6))
        objs = np.column_stack([np.linspace(40, 90, 40), np.linspace(1, 10, 40)])
        rows, cols = np.arange(5), np.zeros(5, dtype=int)

        def q(qlow, topp):
            h.moead_q_low, h.topP_mult = qlow, topp
            return h.build_q_moead_topk_rows(pool, objs, rows, cols, F=5, K=5)
        self.assertFalse(np.allclose(q(0.0, 1), q(0.3, 1)))
        self.assertFalse(np.allclose(q(0.0, 1), q(0.0, 5)))

    def test_inert_parameters_are_reported(self):
        inert = " ".join(V.inert_parameters(V.load_yaml(os.path.join(VARIANTS_DIR, "moqnas_globalk_noxover.yaml"))))
        self.assertIn("en_pop_crossover=false", inert)
        self.assertIn("moead_q_low", inert)
        self.assertIn("intensity_min", inert)

    def test_budget_conversion(self):
        self.assertEqual(V.generations_for_budget("moqnas", 2000, 20), 99)
        self.assertEqual(V.generations_for_budget("nsga2", 2000, 20), 100)
        with self.assertRaises(ValueError):
            V.generations_for_budget("nsga2", 2010, 20)


class FrozenPMF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=200)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def _count_crossovers(self, variant):
        import algorithms.qnas.moqnas as mq
        with mock.patch.object(mq, "apply_crossover", wraps=mq.apply_crossover) as spy:
            m = self.ws.run(variant, out=os.path.join(self.ws.dir, "x_" + variant))
        return m, spy.call_count

    def test_frozen_controls_never_update_the_pmf(self):
        for variant in ("moqnas_frozen_noxover", "moqnas_frozen_xover"):
            m, _ = self._count_crossovers(variant)
            run_dir = self.ws.run_dir(m, os.path.join(self.ws.dir, "x_" + variant))
            data = load_qnas_data(run_dir)
            for g, d in data.items():
                self.assertTrue(np.allclose(d["net_probs"], 0.2), f"{variant}: PMF moved at g{g}")
            self.assertFalse(os.path.exists(os.path.join(run_dir, "qpop_update", "metrics_output.csv")))

    def test_learning_variant_does_update_the_pmf(self):
        m, _ = self._count_crossovers("moqnas_globalk_noxover")
        data = load_qnas_data(self.ws.run_dir(m, os.path.join(self.ws.dir, "x_moqnas_globalk_noxover")))
        self.assertFalse(np.allclose(data[max(data)]["net_probs"], 0.2))

    def test_crossover_flag_controls_crossover(self):
        _, with_x = self._count_crossovers("moqnas_frozen_xover")
        _, without = self._count_crossovers("moqnas_frozen_noxover")
        self.assertGreater(with_x, 0)
        self.assertEqual(without, 0)


if __name__ == "__main__":
    unittest.main()
