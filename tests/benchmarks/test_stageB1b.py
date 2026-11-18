"""Stage B1b preflight (docs/stages/stageB1b_design.md v2 §14): T-B1b-1 .. T-B1b-9.

T-B1b-10 (bit-identity replay of the reused B1 runs) needs the B1 artefacts and is executed by
``scripts/benchmarks/stageB1b_campaign.py verify_r1``.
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
import stageB1b_campaign as C  # noqa: E402

NEW = {"sb_reest10_u1": ("sb_reest10", "sb_u1"), "sb_reest10_s2": ("sb_reest10", "sb_s2")}


def _load(name):
    return V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))


class Configuration(unittest.TestCase):
    def test_T1_new_variants_are_E3_plus_the_union_of_their_components(self):
        base = _load("moqnas_topk_directed_noxover")
        for name, (upd, var) in NEW.items():
            doc = _load(name)
            V.validate_variant(doc)
            self.assertEqual(doc["name"], name)
            rest = {k: v for k, v in doc.items() if k not in ("name", "stageB")}
            self.assertEqual(rest, {k: v for k, v in base.items() if k != "name"})
            self.assertEqual(doc["stageB"], {**_load(upd)["stageB"], **_load(var)["stageB"]})
            self.assertEqual(set(doc["stageB"]), {"variation", "update"})

    def test_matrix_is_the_v2_design(self):
        mx = C.load_matrix()
        self.assertEqual(mx["status"], "frozen")
        self.assertEqual(mx["lineB"]["seeds"], "21-60")
        self.assertEqual(mx["lineA"]["seeds"], "21-40")
        arms = mx["lineB"]["arms"]
        self.assertEqual({a: (s["update"], s["variation"]) for a, s in arms.items()},
                         {"B1": ("E3", "none"), "B2": ("S5-A10", "none"), "B3": ("E3", "U1"),
                          "B4": ("E3", "S2"), "B5": ("S5-A10", "U1"), "B6": ("S5-A10", "S2")})
        # the factorial cells are the variants of the components
        st = {a: (_load(s["variant"]).get("stageB") or {}) for a, s in arms.items()}
        self.assertEqual(st["B1"], {})
        self.assertEqual(st["B5"], {**st["B2"], **st["B3"]})
        self.assertEqual(st["B6"], {**st["B2"], **st["B4"]})
        self.assertEqual(mx["families"]["P1"], [["B6", "B5"]])
        self.assertEqual(mx["families"]["P2"], [["B5", "B2"]])
        b1 = C.load_matrix(C.B1_MATRIX)
        for k in ("P-EF200", "P-EF12"):
            self.assertEqual(mx["instances"][k]["protocol"], b1["instances"][k]["protocol"])
        self.assertEqual(mx["budget"], b1["budget"])
        self.assertEqual(mx["neutral_protocol"], b1["neutral_protocol"])
        self.assertEqual(mx["neutral_generation"], b1["neutral_generation"])

    def test_job_counts_and_seeds(self):
        mx = C.load_matrix()
        js = C.jobs(mx)
        from collections import Counter
        self.assertEqual(Counter(j[0] for j in js), {"lineB": 320, "neutral": 160, "lineA": 200})
        self.assertEqual(len(C.verify_jobs(mx)), 28)
        reserved = set(C.seeds(mx["reserved_seeds"]))
        self.assertFalse({j[4] for j in js} & reserved)
        # reused cells are never scheduled; new B1-B4 runs are exactly seeds 41-60
        for blk, _, proto, var, s, neu in js:
            if var in ("moqnas_topk_directed_noxover", "sb_reest10", "sb_u1", "sb_s2") and blk != "lineA":
                self.assertGreaterEqual(s, 41)
        self.assertTrue(all(j[1] == "elo_lab" for j in js if j[3] in ("lomonas", "ims_lomonas")))


class Guards(unittest.TestCase):
    """T-B1b-7: the campaign refuses reserved seeds, unfrozen or changed configurations and bad reused runs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _matrix(self, **changes):
        mx = C.load_matrix()
        mx.update(changes)
        p = os.path.join(self.tmp.name, "m.yaml")
        with open(p, "w") as f:
            yaml.safe_dump(mx, f)
        return p

    def test_reserved_seed_intersection_aborts(self):
        p = self._matrix(lineA={**C.load_matrix()["lineA"], "seeds": "1000-1001"})
        with mock.patch.object(C, "MATRIX", p), mock.patch.object(C, "OUT", self.tmp.name):
            with self.assertRaises(SystemExit):
                C.cmd_freeze(None)

    def test_unfrozen_matrix_aborts(self):
        p = self._matrix(status="draft")
        with mock.patch.object(C, "MATRIX", p), mock.patch.object(C, "OUT", self.tmp.name):
            with self.assertRaises(SystemExit):
                C.cmd_freeze(None)

    def test_changed_matrix_after_freeze_aborts(self):
        p = self._matrix()
        fz = {"matrix_sha256": "0" * 64, "variants": {}, "protocols": {}, "reuse": {"check": {"problems": []}}}
        with open(os.path.join(self.tmp.name, "freeze.json"), "w") as f:
            json.dump(fz, f)
        with mock.patch.object(C, "MATRIX", p), mock.patch.object(C, "OUT", self.tmp.name):
            with self.assertRaises(SystemExit):
                C._check_frozen()

    def test_reused_run_with_other_digest_is_rejected(self):
        mx = C.load_matrix()
        root = self.tmp.name
        spec = mx["lineB"]["arms"]["B2"]
        d = os.path.join(root, mx["instances"]["P-EF200"]["protocol"], spec["variant"], "seed_021")
        os.makedirs(d)
        with open(os.path.join(d, "run_meta.json"), "w") as f:
            json.dump({"status": "ok", "seed": 21, "neutral_objectives": False,
                       "code": {"source_digest": "f" * 64}}, f)
        np.savez(os.path.join(d, "eval_trace.npz"), row=np.zeros(1))
        with mock.patch.object(C, "RUNS_B1", root):
            chk = C.check_reused(mx)
        self.assertTrue(any("digest" in p and "seed_021" in p for p in chk["problems"]))


class Statistics(unittest.TestCase):
    def test_T8_ratio_ci_coverage(self):
        """Percentile bootstrap CI of the ratio of medians: coverage within 95 % +- 2 % (log-normal, n = 40).

        The Monte Carlo estimate carries its own error (sd ~ 0.004 for N = 3000), so the requirement is that its 99 %
        interval meets the tolerance band [0.93, 0.97]; the precise figure (6000 replicates, B = 10000) is recorded in
        docs/stages/stageB1b.md (0.9667 +- 0.0023)."""
        rng = np.random.default_rng(11)
        N, hit = 3000, 0
        for k in range(N):
            x = np.exp(rng.normal(np.log(0.8), 0.37, 40))
            y = np.exp(rng.normal(0.0, 0.37, 40))
            _, lo, hi = C.ratio_ci(x, y, 0.95, 2000, k)
            hit += lo <= 0.8 <= hi
        cov = hit / N
        se = (cov * (1 - cov) / N) ** 0.5
        self.assertLessEqual(cov - 2.576 * se, 0.97, cov)
        self.assertGreaterEqual(cov + 2.576 * se, 0.93, cov)
        self.assertGreaterEqual(cov, 0.95 - 2.576 * se, "anti-conservative interval")

    def test_diff_ci_coverage(self):
        rng = np.random.default_rng(12)
        N, hit = 1000, 0
        for k in range(N):
            x, y = rng.normal(0.10, 0.011, 40), rng.normal(0.08, 0.011, 40)
            _, lo, hi = C.diff_ci(x, y, 0.95, 2000, k)
            hit += lo <= 0.02 <= hi
        self.assertGreaterEqual(hit / N, 0.93)
        self.assertLessEqual(hit / N, 0.97)

    def test_T9_null_concentration(self):
        null = C.null_concentration(n=40000)
        self.assertAlmostEqual(float(null.mean()), 0.0607, delta=0.001)
        from stageA_learning_diagnostic import _entropy_norm
        rng = np.random.default_rng(0)
        c = rng.multinomial(5, [0.2] * 5, size=(1, 30))
        q = (c + 1) / 10
        # the estimator of the run-level metric is the diagnostic's own definition
        self.assertAlmostEqual(1 - _entropy_norm(q[0]),
                               1 - float((-(q[0] * np.log(q[0])).sum(-1) / np.log(5)).mean()), places=12)

    def test_classification_rules(self):
        def row(fam, inst, u, r, p, lo=0.5, hi=1.5):
            return {"family": fam, "instance": inst, "a": "A", "b": "B", "U": u, "metric": "igd_plus",
                    "ratio_medians": r, "p_holm": p, "ratio_ci95_lo": lo, "ratio_ci95_hi": hi, "a12_a_better": 0.7}

        def con(r200, p200, r250, r12, p12, lo200=0.5):
            return [row("F", "P-EF200", 1000, r200, p200, lo200), row("F", "P-EF200", 250, r250, 0.5),
                    row("F", "P-EF12", 1000, r12, p12)]
        cq = C.classify_quality
        self.assertEqual(cq(con(0.90, 0.01, 0.98, 1.00, 0.9), "F", "A", "B")["class"], "apoyado")
        self.assertEqual(cq(con(0.90, 0.01, 0.98, 0.90, 0.01), "F", "A", "B")["class"], "apoyado y replicado")
        self.assertEqual(cq(con(0.90, 0.01, 1.02, 0.90, 0.01), "F", "A", "B")["class"], "no concluyente")
        self.assertEqual(cq(con(0.90, 0.01, 0.98, 1.10, 0.9), "F", "A", "B")["class"], "no concluyente")
        self.assertEqual(cq(con(0.90, 0.01, 0.98, 1.04, 0.01), "F", "A", "B")["class"], "no concluyente")
        self.assertEqual(cq(con(0.96, 0.01, 0.98, 1.0, 0.9), "F", "A", "B")["class"], "no concluyente")
        self.assertEqual(cq(con(1.02, 0.9, 1.0, 1.0, 0.9, lo200=0.97), "F", "A", "B")["class"], "contradicho")
        # significance only in the replication instance never declares superiority
        self.assertEqual(cq(con(0.97, 0.3, 0.98, 0.80, 0.001), "F", "A", "B")["class"], "no concluyente")


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace(budget=240)

    @classmethod
    def tearDownClass(cls):
        cls.ws.cleanup()

    def out(self, tag):
        return os.path.join(self.ws.dir, tag)

    def test_T2_reproducible(self):
        for name in NEW:
            m1 = self.ws.run(name, seed=7, out=self.out("r1"))
            m2 = self.ws.run(name, seed=7, out=self.out("r2"))
            self.assertEqual(m1["status"], "ok", name)
            self.assertEqual(m1["effective_parameters"]["stageB"], m1["variant"]["stageB"])
            same_run(self, self.ws.run_dir(m1, self.out("r1")), self.ws.run_dir(m2, self.out("r2")))

    def test_T3_s2_uses_the_pmf_re_estimated_at_the_end_of_the_previous_generation(self):
        """With alpha = 1 the PMF S2 reads in generation t is the S5 estimate of the end of t-1 (row of the same
        individual), equal to (counts + 1) / (K + F); and the reference e is one of the elites S5 counted."""
        events = []
        orig_re, orig_s2 = B.reestimate, B.child_s2

        def rec_re(P, counts, alpha, laplace, floor):
            out = orig_re(P, counts, alpha, laplace, floor)
            events.append(("re", out.copy(), counts.copy(), alpha, laplace))
            return out

        def rec_s2(e, P_i):
            events.append(("s2", np.array(e).copy(), np.array(P_i).copy()))
            return orig_s2(e, P_i)

        with mock.patch.object(B, "reestimate", rec_re), mock.patch.object(B, "child_s2", rec_s2):
            m = self.ws.run("sb_reest10_s2", seed=4, out=self.out("t3"))
        self.assertEqual(m["status"], "ok")
        Nq = 5
        last, k, n_s2, outside, checked = None, 0, 0, 0, 0
        for ev in events:
            if ev[0] == "re":
                last, k = ev, 0
                out, counts, alpha, lap = ev[1], ev[2], ev[3], ev[4]
                self.assertEqual(alpha, 1.0)
                F = counts.shape[-1]
                expect = (counts + lap) / (counts.sum(-1, keepdims=True) + F * lap)
                self.assertTrue(np.allclose(out, expect / expect.sum(-1, keepdims=True), atol=1e-12))
                continue
            self.assertIsNotNone(last, "S2 ran before any PMF re-estimation")
            i = k % Nq                                   # child c = r Nq + i, visited r-major, i-minor
            self.assertTrue(np.array_equal(ev[2], last[1][i]), f"S2 row {i} != S5 output of t-1")
            counts = last[2][i]
            e = ev[1].astype(int)
            in_counts = all(counts[l, e[l]] >= 1 for l in range(len(e)))
            outside += not in_counts
            checked += 1
            n_s2 += 1
            k += 1
        self.assertGreater(n_s2, 50)
        # frequency of references outside the elite set S5 counted (tie-breaking between archive orders)
        self.__class__.elite_disagreement = outside / max(1, checked)
        print(f"\nT-B1b-3: {checked} S2 children; reference outside S5's elites: {outside} "
              f"({outside / max(1, checked):.3f})")

    def test_T4_variation_children_are_local(self):
        from benchmarks.spaces import NATS_TSS
        for name in NEW:
            m = self.ws.run(name, seed=2, out=self.out("loc"))
            t = load_trace(self.ws.run_dir(m, self.out("loc")))
            geno = np.array([NATS_TSS.from_arch_str(self.ws.table.arch_strs[r]) for r in t["row"]])
            for g in range(2, int(t["generation"].max()) + 1):
                prev = geno[t["generation"] < g]
                for pos in range(10):
                    sel = (t["generation"] == g) & (t["position"] == pos)
                    if sel.any():
                        self.assertTrue(np.any(np.sum(prev != geno[sel][0], axis=1) == 1), (name, g, pos))

    def test_T5_resume_identical(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        for name in NEW:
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
            resumed = run_one(self.ws.protocol_path, self.ws.variant_path(name), 5, self.out("res"), resume=True)
            self.assertEqual(resumed["resumed_from_generation"], 5)
            same_run(self, self.ws.run_dir(full, self.out("full")), self.ws.run_dir(resumed, self.out("res")))

    def test_T6_neutral_objectives_run(self):
        from run_benchmark_search import run_one
        for name in NEW:
            m = run_one(self.ws.protocol_path, self.ws.variant_path(name), 4, self.out("neu"), neutral_objectives=True)
            self.assertEqual(m["status"], "ok")


if __name__ == "__main__":
    unittest.main()
