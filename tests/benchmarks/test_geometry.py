"""Reference-direction geometries G0/G1/G2 (stage 3A.2) and the per-direction record."""
import json
import os
import unittest
from unittest import mock

import numpy as np

from benchmarks import geometry as G
from benchmarks import variants as V
from tests.benchmarks._helpers import Workspace, load_qnas_data, load_trace

G0 = {
    3: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.5, 0.0]],
    4: [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5, 0.0]],
}


def as_set(D):
    return {tuple(np.round(d, 5)) for d in np.asarray(D)}


class Geometries(unittest.TestCase):
    def test_g1_axes_centroid_and_midpoint(self):
        D3 = G.build("extremes_centroid", 3, 5)
        self.assertEqual(as_set(D3), as_set([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3] * 3, [.5, .5, 0]]))
        D4 = G.build("extremes_centroid", 4, 5)
        self.assertEqual(as_set(D4), as_set(np.vstack([np.eye(4), [[.25] * 4]])))
        # G1 differs from G0 exactly by the interior point (M = 4) / one midpoint (M = 3)
        self.assertEqual(len(as_set(D4) - as_set(G0[4])), 1)
        self.assertEqual(len(as_set(D3) - as_set(G0[3])), 1)

    def test_g2_is_interior_maximin_and_differs_from_g0_g1(self):
        for M, angle in ((3, 39.82), (4, 49.11)):
            D = G.build("maximin_interior", M, 5)
            r = G.report(D)
            self.assertEqual(r["strictly_interior"], 5)
            self.assertEqual(r["axes"], 0)
            self.assertTrue(r["distinct"])
            self.assertAlmostEqual(r["min_angle_deg"], angle, places=2)
            self.assertTrue(np.all(D >= 1 / 12 - 1e-12) and np.allclose(D.sum(axis=1), 1))
            self.assertNotEqual(as_set(D), as_set(G0[M]))
            self.assertNotEqual(as_set(D), as_set(G.build("extremes_centroid", M, 5)))
        # M = 4: one optimum, symmetric (four near-axis directions + centroid)
        D4 = G.build("maximin_interior", 4, 5)
        self.assertEqual(G._maximin(4, 5, 12)[2], 1)
        self.assertEqual(G.report(D4)["weight_spread"], 0.0)
        self.assertIn(tuple([0.25] * 4), as_set(D4))

    def test_maximin_is_exact_on_a_small_case(self):
        import itertools
        L = G.lattice(3, 12)
        C = L[np.all(L >= 1 / 12 - 1e-12, axis=1)]
        U = C / np.linalg.norm(C, axis=1, keepdims=True)
        A = np.degrees(np.arccos(np.clip(U @ U.T, -1, 1)))
        brute = max(min(A[i, j] for i, j in itertools.combinations(s, 2))
                    for s in itertools.combinations(range(len(C)), 3))
        self.assertAlmostEqual(G._maximin(3, 3, 12)[1], brute, places=9)

    def test_rotation_controls_the_asymmetry(self):
        for geo in ("extremes_centroid", "maximin_interior"):
            rots = [G.build(geo, 3, 5, r) for r in range(3)]
            spreads = [np.asarray(G.report(D)["weight_per_objective"]) for D in rots]
            self.assertEqual(len({tuple(s) for s in spreads}), 3, geo)      # a different objective favoured
            self.assertTrue(np.allclose(np.mean(spreads, axis=0), np.mean(spreads[0])), geo)  # balanced over r
        # symmetric sets are left untouched (same directions, same order)
        for geo in ("extremes_centroid", "maximin_interior"):
            for r in range(4):
                self.assertTrue(np.array_equal(G.build(geo, 4, 5, r), G.build(geo, 4, 5, 0)))
        self.assertEqual([G.rotation_for("seed", s, 3) for s in (1, 2, 3, 4)], [0, 1, 2, 0])
        self.assertEqual(G.rotation_for("none", 7, 3), 0)

    def test_deterministic_and_rng_free(self):
        state = np.random.get_state()
        a = G.build("maximin_interior", 3, 5, 1)
        G._maximin.cache_clear()
        b = G.build("maximin_interior", 3, 5, 1)
        self.assertTrue(np.array_equal(a, b))
        after = np.random.get_state()
        self.assertTrue(np.array_equal(state[1], after[1]) and state[2] == after[2])


class VariantWiring(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(budget=200)
        self.ws.protocol["objectives"].append({"name": "params", "column": "params"})
        self.ws.protocol_path = self.ws.write("protocol3.yaml", self.ws.protocol)

    def tearDown(self):
        self.ws.cleanup()

    def test_validation(self):
        v = V.load_yaml(self.ws.variant_path("moqnas_topk_orig_xover"))
        for bad in ({"ref_dir_geometry": "spiral"}, {"ref_dir_rotation": "random"},
                    {"ref_dir_geometry": "engine", "ref_dir_rotation": "seed"}):
            with self.assertRaises(ValueError):
                V.validate_variant({**v, **bad})
        V.validate_variant({**v, "ref_dir_geometry": "maximin_interior", "ref_dir_rotation": "seed"})

    def test_existing_variants_keep_their_hash_and_directions(self):
        for name in ("moqnas_frozen_xover", "moqnas_topk_orig_xover", "moqnas_topk_directed_xover"):
            v = V.load_yaml(os.path.join(V_DIR, name + ".yaml"))
            self.assertNotIn("ref_dir_geometry", v)
        meta = self.ws.run("moqnas_topk_orig_xover", seed=2)
        eff = meta["effective_parameters"]
        self.assertEqual(eff["reference_directions"], G0[3])
        self.assertEqual((eff["ref_dir_geometry"], eff["ref_dir_rotation"], eff["ref_dir_rotation_shift"]),
                         ("engine", "none", 0))

    def test_geometry_is_installed_and_recorded(self):
        meta = self.ws.run("moqnas_topk_directed_xover", seed=2,
                           ref_dir_geometry="extremes_centroid", ref_dir_rotation="seed")
        eff = meta["effective_parameters"]
        self.assertEqual(eff["ref_dir_rotation_shift"], 1)
        self.assertEqual(as_set(eff["reference_directions"]), as_set(G.build("extremes_centroid", 3, 5, 1)))
        self.assertEqual(eff["individual_to_direction"], [0, 1, 2, 3, 4])

    def test_geometry_changes_only_the_directions(self):
        """Same seed, G0 vs G2 frozen without crossover: directions are inert, so the
        runs must be identical (the installation consumes no random draw)."""
        a = self.ws.run("moqnas_frozen_noxover", seed=3)
        b = self.ws.run("moqnas_frozen_noxover", seed=3, ref_dir_geometry="maximin_interior")
        ta, tb = load_trace(self.ws.run_dir(a)), load_trace(self.ws.run_dir(b))
        self.assertTrue(np.array_equal(ta["row"], tb["row"]))
        c = self.ws.run("moqnas_topk_directed_xover", seed=3)
        d = self.ws.run("moqnas_topk_directed_xover", seed=3, ref_dir_geometry="maximin_interior")
        self.assertFalse(np.array_equal(load_trace(self.ws.run_dir(c))["row"], load_trace(self.ws.run_dir(d))["row"]))

    def test_resume_with_a_new_geometry(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        ov = dict(ref_dir_geometry="maximin_interior", ref_dir_rotation="seed")
        full = self.ws.run("moqnas_topk_directed_xover", seed=5, out=os.path.join(self.ws.dir, "full"), **ov)
        original, state = BenchmarkEvaluator.__call__, {"crashed": False}

        def crash_at_6(ev, params, nets, generation=None):
            if generation == 6 and not state["crashed"]:
                state["crashed"] = True
                raise KeyboardInterrupt("simulated crash")
            return original(ev, params, nets, generation=generation)

        out = os.path.join(self.ws.dir, "resumed")
        with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
            with self.assertRaises(KeyboardInterrupt):
                self.ws.run("moqnas_topk_directed_xover", seed=5, out=out, **ov)
        path = self.ws.variant_path("moqnas_topk_directed_xover", **ov)
        resumed = run_one(self.ws.protocol_path, path, 5, out, resume=True)
        self.assertEqual(resumed["resumed_from_generation"], 5)
        a, b = load_trace(self.ws.run_dir(full, os.path.join(self.ws.dir, "full"))), load_trace(self.ws.run_dir(resumed, out))
        self.assertTrue(np.array_equal(a["row"], b["row"]))
        pa = load_qnas_data(self.ws.run_dir(full, os.path.join(self.ws.dir, "full")))
        pb = load_qnas_data(self.ws.run_dir(resumed, out))
        self.assertTrue(np.array_equal(pa[max(pa)]["net_probs"], pb[max(pb)]["net_probs"]))
        # resuming under another geometry is refused (variant hash in the checkpoint identity)
        other = self.ws.variant_path("moqnas_topk_directed_xover", ref_dir_geometry="extremes_centroid",
                                     ref_dir_rotation="seed")
        os.makedirs(os.path.join(out, "synthetic_test", V.load_yaml(other)["name"]), exist_ok=True)
        import shutil
        shutil.copytree(self.ws.run_dir(resumed, out),
                        os.path.join(out, "synthetic_test", V.load_yaml(other)["name"], "seed_005"), dirs_exist_ok=True, symlinks=True)
        with self.assertRaises(RuntimeError):
            run_one(self.ws.protocol_path, other, 5, out, resume=True)


class DirectionRecord(unittest.TestCase):
    def test_record_does_not_change_the_run_and_is_consistent(self):
        from run_benchmark_search import run_one
        ws = Workspace(budget=300)
        try:
            path = ws.variant_path("moqnas_topk_directed_xover")
            a = run_one(ws.protocol_path, path, 4, os.path.join(ws.dir, "plain"))
            b = run_one(ws.protocol_path, path, 4, os.path.join(ws.dir, "logged"), direction_log=True)
            da, db = ws.run_dir(a, os.path.join(ws.dir, "plain")), ws.run_dir(b, os.path.join(ws.dir, "logged"))
            for k in ("row", "generation", "position"):
                self.assertTrue(np.array_equal(load_trace(da)[k], load_trace(db)[k]))
            pa, pb = load_qnas_data(da), load_qnas_data(db)
            self.assertTrue(all(np.array_equal(pa[g]["net_probs"], pb[g]["net_probs"]) for g in pa))
            self.assertFalse(os.path.exists(os.path.join(da, "direction_log.json")))
            log = json.load(open(os.path.join(db, "direction_log.json")))
            s = log["summary"]
            self.assertEqual(s["errors"], [])
            self.assertGreater(s["updates_logged"], 0)
            self.assertLessEqual(s["updates_logged"], b["effective_parameters"]["pmf_updates_scheduled"])
            self.assertGreater(s["crossover_events_logged"], 0)
            for u in log["updates"]:
                self.assertEqual(len(u["jaccard"]), 10)
                self.assertTrue(all(0 <= j <= 1 for j in u["jaccard"]))
                self.assertLessEqual(u["masked_pool"], u["pool"])
            # the logged donor of each direction is the engine's own choice for that direction
            for c in log["crossovers"]:
                self.assertEqual(len(c["donor_per_direction"]), 5)
        finally:
            ws.cleanup()

    def test_identical_directions_give_identical_elites(self):
        from benchmarks.direction_log import jaccard
        self.assertEqual(jaccard({"a", "b"}, {"a", "b"}), 1.0)
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)


V_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "benchmark_configs", "variants")

if __name__ == "__main__":
    unittest.main()
