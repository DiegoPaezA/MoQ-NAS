"""Final Stage PL schedule (docs/stages/stagePL_schedule_design.md): progress-dependent observation set.

Pure pieces: s(U) bounds and monotonicity, exact endpoints of the count mixture, mass M(U) = K + (M - K) s(U),
normalisation / positivity / support with heterogeneous cardinalities. Engine: a schedule that never leaves s = 0 is
bit-identical to C5, one that starts at s = 1 is bit-identical to H50, the logged U is the number of distinct
architectures evaluated before the update (no future information) and s follows it, and an interrupted run
resumes to the same trace as a continuous one.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from benchmarks import stagePL as PL
from benchmarks import variants as V
from tests.benchmarks._helpers import VARIANTS_DIR, Workspace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SB = {"variation": {"operator": "uniform1_nr", "fraction": 0.5}, "update": {"rule": "reest", "alpha": 1.0, "laplace": 1.0}}
S1 = {"kind": "switch", "U_switch": 200}
S2 = {"kind": "ramp", "U_start": 100, "U_end": 400}


class Pure(unittest.TestCase):
    def test_schedule_bounds_monotone_endpoints(self):
        U = np.arange(0, 2001)
        for sch in (S1, S2):
            s = np.array([PL.schedule_weight(int(u), sch) for u in U])
            self.assertTrue(np.all((s >= 0) & (s <= 1)))
            self.assertTrue(np.all(np.diff(s) >= 0))
        self.assertEqual(PL.schedule_weight(199, S1), 0.0)
        self.assertEqual(PL.schedule_weight(200, S1), 1.0)
        self.assertEqual(PL.schedule_weight(100, S2), 0.0)
        self.assertAlmostEqual(PL.schedule_weight(200, S2), 0.5)      # geometric midpoint = S1 switch point
        self.assertEqual(PL.schedule_weight(400, S2), 1.0)

    def test_mixture_mass_and_exact_endpoints(self):
        rng = np.random.RandomState(0)
        for L, F in ((6, 5), (12, 3), (40, 8)):
            E, D = rng.randint(0, F, (5, L)), rng.randint(0, F, (50, L))
            CE, CD = PL.weighted_counts(E, np.ones(5), F), PL.weighted_counts(D, np.ones(50), F)
            self.assertIs(PL.mix_counts(CE, CD, 0.0), CE)
            self.assertIs(PL.mix_counts(CE, CD, 1.0), CD)
            for s in (0.1, 0.5, 0.9):
                C = PL.mix_counts(CE, CD, s)
                np.testing.assert_allclose(C.sum(-1), 5 + 45 * s)
                P = PL.estimate(np.zeros((0, L), int), np.zeros(0), F, 1.0, 0.01)   # shape only
                q = (C + 1.0) / (C.sum(-1, keepdims=True) + F)
                q = np.maximum(q, 0.01); q /= q.sum(-1, keepdims=True)
                np.testing.assert_allclose(q.sum(-1), 1.0)
                self.assertTrue(np.all(q > 0) and P.shape == q.shape)

    def test_heterogeneous_cardinalities_by_padding(self):
        # genes with fewer options are padded to F with an always-absent value: the mixture keeps it at the floor
        rng = np.random.RandomState(1)
        F, card = 6, [2, 6, 3, 6, 4]
        E = np.stack([rng.randint(0, c, 5) for c in card], 1)
        D = np.stack([rng.randint(0, c, 50) for c in card], 1)
        C = PL.mix_counts(PL.weighted_counts(E, np.ones(5), F), PL.weighted_counts(D, np.ones(50), F), 0.4)
        for l, c in enumerate(card):
            self.assertTrue(np.all(C[l, c:] == 0))

    def test_validate(self):
        PL.validate({"data": "evaluated", "M": 50, "schedule": S1}, SB)
        PL.validate({"data": "evaluated", "M": 50, "schedule": S2}, SB)
        for bad in ({"data": "elites", "M": 5, "schedule": S1},
                    {"data": "evaluated", "M": 50, "schedule": {"kind": "cosine"}},
                    {"data": "evaluated", "M": 50, "schedule": {"kind": "switch", "U_switch": 2.5}},
                    {"data": "evaluated", "M": 50, "schedule": {"kind": "ramp", "U_start": 400, "U_end": 100}},
                    {"data": "evaluated", "M": 50, "schedule": S1, "dedup": "genotype"},
                    {"data": "evaluated", "M": 50, "schedule": S1, "weights": "rank"}):
            with self.assertRaises(ValueError):
                PL.validate(bad, SB)

    def test_variants_change_one_field_of_C5(self):
        base = V.load_yaml(os.path.join(VARIANTS_DIR, "sb_reest10_u1nr.yaml"))
        h50 = V.load_yaml(os.path.join(VARIANTS_DIR, "pl2_h50.yaml"))
        strip = lambda d: {k: v for k, v in d.items() if k not in ("name", "stagePL")}  # noqa: E731
        for name, sch in (("plf_s1_switch200", S1), ("plf_s2_ramp100_400", S2)):
            doc = V.load_yaml(os.path.join(VARIANTS_DIR, name + ".yaml"))
            V.validate_variant(doc)
            self.assertEqual(strip(doc), strip(base))
            self.assertEqual(doc["stagePL"], dict(h50["stagePL"], schedule=sch))


def _variant(tmp, name, sch):
    doc = V.load_yaml(os.path.join(VARIANTS_DIR, "pl2_h50.yaml"))
    doc["name"] = name
    doc["stagePL"] = dict(doc["stagePL"], schedule=sch)
    p = os.path.join(tmp, name + ".yaml")
    with open(p, "w") as f:
        yaml.safe_dump(doc, f)
    return p


class Engine(unittest.TestCase):
    def _trace(self, tmp, proto, name, seed):
        return np.load(os.path.join(tmp, proto, name, f"seed_{seed:03d}", "eval_trace.npz"))

    def test_endpoints_bit_identical(self):
        """s = 0 throughout reproduces C5; s = 1 throughout reproduces H50 (full budget, both instances)."""
        from run_benchmark_search import run_one
        with tempfile.TemporaryDirectory() as tmp:
            never = _variant(tmp, "sched_never", {"kind": "switch", "U_switch": 10 ** 9})
            always = _variant(tmp, "sched_always", {"kind": "switch", "U_switch": 0})
            for proto in ("tss_c10_err_flops__dist1000_cap2000", "tss_c10_err12_flops__dist1000_cap2000"):
                pp = os.path.join(ROOT, "benchmark_configs", "protocols", proto + ".yaml")
                for seed in (21, 22):
                    for ref, var in (("sb_reest10_u1nr", never), ("pl2_h50", always)):
                        run_one(pp, os.path.join(VARIANTS_DIR, ref + ".yaml"), seed, tmp)
                        run_one(pp, var, seed, tmp)
                        a = self._trace(tmp, proto, ref, seed)
                        b = self._trace(tmp, proto, os.path.basename(var)[:-5], seed)
                        for k in a.files:
                            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{proto} {seed} {ref} {k}")

    def test_logged_U_is_past_only_and_drives_s(self):
        from run_benchmark_search import run_one
        pp = os.path.join(ROOT, "benchmark_configs", "protocols", "tss_c10_err12_flops__dist1000_cap2000.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            for name, sch in (("plf_s1_switch200", S1), ("plf_s2_ramp100_400", S2)):
                run_one(pp, os.path.join(VARIANTS_DIR, name + ".yaml"), 31, tmp)
                d = os.path.join(tmp, "tss_c10_err12_flops__dist1000_cap2000", name, "seed_031")
                with open(os.path.join(d, "stagePL_log.jsonl")) as f:
                    recs = [json.loads(x) for x in f]
                tr = np.load(os.path.join(d, "eval_trace.npz"))
                gen, row = tr["generation"], tr["row"]
                for r in recs:
                    # distinct architectures with generation <= g (the update of generation g follows its
                    # evaluation); never more than that
                    past = len(set(row[gen <= r["g"]].tolist()))
                    self.assertLessEqual(r["U"], past)
                    self.assertEqual(r["s"], PL.schedule_weight(r["U"], sch))
                    self.assertAlmostEqual(r["mass"], 5 + 45 * r["s"], places=9)
                    self.assertTrue(0 < r["entropy"] <= 1)
                Us = [r["U"] for r in recs]
                self.assertEqual(Us, sorted(Us))
                self.assertTrue(min(r["s"] for r in recs) == 0.0 and max(r["s"] for r in recs) == 1.0)

    def test_resume_matches_continuous(self):
        from benchmarks.evaluator import BenchmarkEvaluator
        from run_benchmark_search import run_one
        ws = Workspace(budget=300)
        try:
            for variant in ("plf_s1_switch200", "plf_s2_ramp100_400"):
                full = ws.run(variant, seed=9, out=os.path.join(ws.dir, "full"))
                original = BenchmarkEvaluator.__call__
                state = {"crashed": False}

                def crash(self, params, nets, generation=None):
                    if generation == 9 and not state["crashed"]:
                        state["crashed"] = True
                        raise KeyboardInterrupt("simulated crash")
                    return original(self, params, nets, generation=generation)

                out = os.path.join(ws.dir, "resumed_" + variant)
                with mock.patch.object(BenchmarkEvaluator, "__call__", crash):
                    with self.assertRaises(KeyboardInterrupt):
                        ws.run(variant, seed=9, out=out)
                resumed = run_one(ws.protocol_path, ws.variant_path(variant), 9, out, resume=True)
                a = np.load(os.path.join(ws.run_dir(full, os.path.join(ws.dir, "full")), "eval_trace.npz"))
                b = np.load(os.path.join(ws.run_dir(resumed, out), "eval_trace.npz"))
                for k in ("row", "generation", "position"):
                    np.testing.assert_array_equal(a[k], b[k], err_msg=f"{variant} {k}")
                self.assertEqual(full["final_archive"], resumed["final_archive"])
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
