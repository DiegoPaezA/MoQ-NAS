"""The single reading of the sealed tests: layout checks, label reading, grading and the end-to-end run. Synthetic data only."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

import nss_n5_surrogate_f2_exam as E  # noqa: E402


def sealed(t, n=6, seed=1, drop=0):
    """A queue directory with four shard matrices and the sealed directory of their ``test`` jobs."""
    q, v = os.path.join(t, "queue"), os.path.join(t, "vast")
    os.makedirs(q)
    for k in range(E.S.SHARDS):
        rows = [{"job_id": f"j{i}", "arch_id": f"a{i}", "role": "test", "seed": 1} for i in range(n) if i % E.S.SHARDS == k]
        rows.append({"job_id": f"t{k}", "arch_id": f"b{k}", "role": "train", "seed": 1})
        json.dump({"protocol_id": "p", "split_id": "s", "jobs": rows}, open(os.path.join(q, f"{E.S.shard_name(k, 's2')}_matrix.json"), "w"))
    for i in range(n - drop):
        d = os.path.join(v, "sealed", "results", f"j{i}", "1")
        os.makedirs(d)
        json.dump({"status": "completed", "metrics": {"val_accuracy": 0.9 + i / 1000},
                   "contract": {"arch_id": f"a{i}", "protocol_id": "p", "split_id": "s", "training_seed": seed}},
                  open(os.path.join(d, "result.json"), "w"))
    return q, v


class Sealed(unittest.TestCase):
    def test_reads_exactly_the_jobs_of_the_role_in_percent(self):
        with tempfile.TemporaryDirectory() as t:
            q, v = sealed(t)
            y = E.read_labels(E.sealed_plan(q, v, "s2", "test", "sealed"))
            self.assertEqual(sorted(y), [f"a{i}" for i in range(6)])
            self.assertAlmostEqual(y["a3"], 90.3)

    def test_a_missing_result_stops_before_reading(self):
        with tempfile.TemporaryDirectory() as t:
            q, v = sealed(t, drop=1)
            with self.assertRaises(SystemExit):
                E.sealed_plan(q, v, "s2", "test", "sealed")

    def test_another_seed_stops(self):
        with tempfile.TemporaryDirectory() as t:
            q, v = sealed(t, seed=2)
            with self.assertRaises(SystemExit):
                E.read_labels(E.sealed_plan(q, v, "s2", "test", "sealed"))


class Grade(unittest.TestCase):
    REF = {"sigma": 0.25, "rho": 0.94, "dominance_error": 0.066, "min_gap": 0.5}

    def sets(self, noise):
        rng = np.random.default_rng(0)
        y, flops = rng.normal(90, 2, 200), rng.random(200)
        mu = y + rng.normal(0, noise, 200)
        lo, hi = E.interval(mu, np.full(200, noise or 0.1), 1.0)
        f3 = rng.normal(92, 2, 30)
        return ({"y": y, "mu": mu, "lo": lo, "hi": hi, "flops": flops},
                {"mu": f3 + rng.normal(0, noise, 30), "f2": f3 + rng.normal(0, 0.1, 30), "f3": f3})

    def test_a_good_predictor_is_apt_and_a_noisy_one_names_what_fails(self):
        good = E.grade(*self.sets(0.15), {"pass": True}, self.REF)
        self.assertTrue(good["apt_to_compare_algorithms"], good["failed"])
        bad = E.grade(*self.sets(2.0), {"pass": True}, self.REF)
        self.assertFalse(bad["apt_to_compare_algorithms"])
        self.assertIn("A4", bad["failed"])

    def test_a7_alone_can_fail_it(self):
        self.assertEqual(E.grade(*self.sets(0.15), {"pass": False}, self.REF)["failed"], ["A7"])

    def test_interval_of_80_percent(self):
        lo, hi = E.interval(np.array([1.0]), np.array([2.0]), 0.5)
        self.assertAlmostEqual(float(hi[0] - lo[0]), 2 * E.C.Z80)


class Once(unittest.TestCase):
    def test_an_existing_output_refuses_to_run(self):
        with tempfile.NamedTemporaryFile() as f:
            with self.assertRaises(SystemExit):
                E.main(["--out", f.name])


if __name__ == "__main__":
    unittest.main()
