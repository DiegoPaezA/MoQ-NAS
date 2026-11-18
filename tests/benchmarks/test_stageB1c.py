"""Stage B1c preflight (docs/stages/stageB1c_design.md §5): T-B1c-1 .. T-B1c-6.

The bit identity of the arms that existed before B1c (28 V-R1 replays of B1b) needs the B1 artefacts and is
executed by ``scripts/benchmarks/stageB1c_campaign.py verify_b1b``.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmarks import stageB as B
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace, load_trace
from tests.benchmarks.test_stageB import same_run

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))
import stageB1c_campaign as K  # noqa: E402

NEW = {"sb_reest10_u1nr": {"variation": {"operator": "uniform1_nr", "fraction": 0.5},
                           "update": {"rule": "reest", "alpha": 1.0, "laplace": 1.0}},
       "sb_reest10_lap2": {"update": {"rule": "reest", "alpha": 1.0, "laplace": 2.0}},
       "sb_reest10_lap2_u1": {"variation": {"operator": "uniform1", "fraction": 0.5},
                              "update": {"rule": "reest", "alpha": 1.0, "laplace": 2.0}},
       "sb_reest10_lap2_u1nr": {"variation": {"operator": "uniform1_nr", "fraction": 0.5},
                                "update": {"rule": "reest", "alpha": 1.0, "laplace": 2.0}}}
NR = ("sb_reest10_u1nr", "sb_reest10_lap2_u1nr")


def _load(name):
    return V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))


class Configuration(unittest.TestCase):
    def test_T1_new_variants_are_E3_plus_their_stageB_block(self):
        base = _load("moqnas_topk_directed_noxover")
        for name, sb in NEW.items():
            doc = _load(name)
            V.validate_variant(doc)
            self.assertEqual(doc["name"], name)
            self.assertEqual({k: v for k, v in doc.items() if k not in ("name", "stageB")},
                             {k: v for k, v in base.items() if k != "name"})
            self.assertEqual(doc["stageB"], sb)

    def test_T1_matrix(self):
        mx = K.load_matrix()
        self.assertEqual(mx["status"], "frozen")
        self.assertEqual(mx["lineB"]["seeds"], "61-100")
        arms = mx["lineB"]["arms"]
        st = {a: (_load(s["variant"]).get("stageB") or {}) for a, s in arms.items()}
        self.assertEqual(st["C1"], {})
        self.assertEqual(st["C4"], _load("sb_reest10_u1")["stageB"])          # = B5 of B1b
        for a, (lap, op) in {"C2": (1, None), "C3": (2, None), "C4": (1, "uniform1"), "C5": (1, "uniform1_nr"),
                             "C6": (2, "uniform1"), "C7": (2, "uniform1_nr")}.items():
            self.assertEqual(st[a]["update"]["laplace"], lap, a)
            self.assertEqual((st[a].get("variation") or {}).get("operator"), op, a)
            if op:
                self.assertEqual(st[a]["variation"]["fraction"], 0.5)
        self.assertEqual(K.LAPLACE, {a: float(st[a]["update"]["laplace"]) for a in K.LAPLACE})
        b1b = K.C.load_matrix(K.B1B_MATRIX)
        for k in ("instances", "budget", "neutral_protocol", "neutral_generation", "reserved_seeds"):
            self.assertEqual(mx[k], b1b[k], k)

    def test_T1_job_counts_no_reserved_no_reuse(self):
        from collections import Counter
        mx = K.load_matrix()
        js = K.jobs(mx)
        self.assertEqual(Counter(j[0] for j in js), {"lineB": 560, "neutral": 280, "lineA": 160})
        self.assertFalse({j[4] for j in js} & set(K.C.seeds(mx["reserved_seeds"])))
        self.assertEqual({j[4] for j in js}, set(range(61, 101)))
        for _, _, proto, var, s, neu in js:   # every run is new: resolved under runs/stageB1c
            self.assertTrue(K.run_dir(mx, {"variant": var}, proto, s, neu).startswith(K.RUNS))
        # importing the B1c script leaves the B1b module untouched
        self.assertTrue(K.C.RUNS.endswith(os.path.join("runs", "stageB1b")))


class Pure(unittest.TestCase):
    def test_T4_uniform1_nr_uniform_over_free_neighbours(self):
        e = np.array([0, 1, 2, 3, 4, 0])
        nb = B.hamming1_neighbours(e, 5)
        self.assertEqual(len(nb), 24)
        self.assertTrue(np.all(np.sum(nb != e, axis=1) == 1))
        self.assertEqual(len({tuple(c) for c in nb}), 24)
        free = {tuple(nb[k]) for k in (3, 10, 17)}
        rng = np.random.RandomState(0)
        counts = {}
        for _ in range(3000):
            c, sat = B.child_uniform1_nr(e, 5, lambda g: tuple(g) not in free, rng)
            self.assertFalse(sat)
            counts[tuple(c)] = counts.get(tuple(c), 0) + 1
        self.assertEqual(set(counts), free)
        self.assertTrue(all(abs(v / 3000 - 1 / 3) < 0.04 for v in counts.values()))

    def test_T4_saturated_returns_none_without_consuming_randomness(self):
        rng = np.random.RandomState(1)
        before = rng.get_state()[1].copy(), rng.get_state()[2]
        c, sat = B.child_uniform1_nr(np.zeros(6, int), 5, lambda g: True, rng)
        self.assertIsNone(c)
        self.assertTrue(sat)
        after = rng.get_state()
        self.assertTrue(np.array_equal(before[0], after[1]) and before[1] == after[2])

    def test_T5_null_laplace2(self):
        n = K.C.null_concentration(laplace=2.0, n=100000)
        self.assertAlmostEqual(float(n.mean()), 0.0268, delta=0.001)

    def test_validate_accepts_uniform1_nr_only_with_fraction(self):
        B.validate({"variation": {"operator": "uniform1_nr", "fraction": 0.5}})
        with self.assertRaises(ValueError):
            B.validate({"variation": {"operator": "uniform1_nr", "fraction": 0.5, "eag_model_prob": 0.2}})


class Guards(unittest.TestCase):
    """T-B1c-6: reserved seeds, unfrozen or changed configuration abort."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _matrix(self, **changes):
        mx = K.load_matrix()
        mx.update(changes)
        p = os.path.join(self.tmp.name, "m.yaml")
        with open(p, "w") as f:
            yaml.safe_dump(mx, f)
        return p

    def _patched(self, p):
        return mock.patch.multiple(K, MATRIX=p, OUT=self.tmp.name, RUNS=os.path.join(self.tmp.name, "runs"))

    def test_reserved_seed_aborts(self):
        p = self._matrix(lineA={**K.load_matrix()["lineA"], "seeds": "1000-1001"})
        with self._patched(p), self.assertRaises(SystemExit):
            K.cmd_freeze(None)

    def test_unfrozen_aborts(self):
        p = self._matrix(status="draft")
        with self._patched(p), self.assertRaises(SystemExit):
            K.cmd_freeze(None)

    def test_changed_after_freeze_aborts(self):
        p = self._matrix()
        with open(os.path.join(self.tmp.name, "freeze.json"), "w") as f:
            json.dump({"matrix_sha256": "0" * 64, "variants": {}, "protocols": {}, "stageB_py_sha256": ""}, f)
        with self._patched(p), self.assertRaises(SystemExit):
            K._check_frozen()

    def test_refreeze_after_runs_exist_aborts(self):
        p = self._matrix()
        mx = K.load_matrix()
        os.makedirs(os.path.join(self.tmp.name, "runs", mx["instances"]["P-EF200"]["protocol"]))
        with self._patched(p), self.assertRaises(SystemExit):
            K.cmd_freeze(None)


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=240)
        cls.big = Workspace(budget=1500)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()
        cls.big.cleanup()

    def test_T2_nr_children_are_new_and_local(self):
        """Every variation child is at Hamming 1 of an earlier evaluation and never repeats one, except a kept PMF
        draw (whole archive saturated), which is not counted here as a variation child."""
        from benchmarks.spaces import NATS_TSS
        state = {}
        orig = B.install

        def keep(engine, cfg):
            r = orig(engine, cfg)
            state["e"] = engine
            return r
        for name in NR:
            with mock.patch.object(B, "install", keep):
                m = self.big.run(name, seed=3, out=os.path.join(self.big.dir, "t2"))
            self.assertEqual(m["status"], "ok")
            st = state["e"]._stageB["state"]
            t = load_trace(self.big.run_dir(m, os.path.join(self.big.dir, "t2")))
            geno = np.array([NATS_TSS.from_arch_str(self.big.table.arch_strs[r]) for r in t["row"]])
            rows = t["row"]
            repeats = local = n = 0
            for g in range(2, int(t["generation"].max()) + 1):   # generation 1: archive not yet built (as T-B1b-4)
                prev_rows = set(rows[t["generation"] < g].tolist())
                prev = geno[t["generation"] < g]
                for pos in range(10):
                    sel = np.where((t["generation"] == g) & (t["position"] == pos))[0]
                    if not len(sel):
                        continue
                    k = sel[0]
                    n += 1
                    repeats += int(rows[k]) in prev_rows or int(rows[k]) in set(rows[(t["generation"] == g) &
                                                                                     (t["position"] < pos)].tolist())
                    local += bool(np.any(np.sum(prev != geno[k], axis=1) == 1))
            fb = st["nr_fallbacks"]
            self.assertIn(st["nr_children"], (n, n + 10))      # + generation 1 when the archive already existed
            self.assertLessEqual(repeats, fb, name)              # only kept PMF draws may repeat
            self.assertGreaterEqual(local, n - fb, name)         # all the others are local
            print(f"\nT-B1c-2 {name}: {n} variation slots, kept PMF draws {fb}, repeats {repeats}")

    def test_T3_reproducible_and_resume_identical(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        for name in NR:
            out = lambda tag: os.path.join(self.ws.dir, tag)  # noqa: E731
            m1 = self.ws.run(name, seed=7, out=out("r1"))
            m2 = self.ws.run(name, seed=7, out=out("r2"))
            self.assertEqual(m1["effective_parameters"]["stageB"], m1["variant"]["stageB"])
            same_run(self, self.ws.run_dir(m1, out("r1")), self.ws.run_dir(m2, out("r2")))
            original, st = BenchmarkEvaluator.__call__, {"crashed": False}

            def crash_at_6(ev, params, nets, generation=None):
                if generation == 6 and not st["crashed"]:
                    st["crashed"] = True
                    raise KeyboardInterrupt("simulated crash")
                return original(ev, params, nets, generation=generation)
            with mock.patch.object(BenchmarkEvaluator, "__call__", crash_at_6):
                with self.assertRaises(KeyboardInterrupt):
                    self.ws.run(name, seed=7, out=out("res"))
            resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 7, out("res"), resume=True)
            self.assertEqual(resumed["resumed_from_generation"], 5)
            same_run(self, self.ws.run_dir(m1, out("r1")), self.ws.run_dir(resumed, out("res")))

    def test_neutral_runs(self):
        from run_benchmark_search import run_one
        for name in NEW:
            m = run_one(self.ws.protocol_path, self.ws.variant_path(name), 4, os.path.join(self.ws.dir, "neu"),
                        neutral_objectives=True)
            self.assertEqual(m["status"], "ok")


if __name__ == "__main__":
    unittest.main()
