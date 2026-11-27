"""Verification analysis of the exploratory search. Synthetic data only."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

import nss_n6_verify_analysis as V  # noqa: E402

REF = {"ideal": [0.03, 20.0], "nadir": [0.2, 1200.0], "ref_point": 1.1}


def campaign():
    """Two arms of three finalists, two discarded, block C on two finalists. Predictions are 1 point under F3."""
    arch = {"a0": (88.0, 50), "a1": (90.0, 200), "a2": (93.0, 800), "a3": (87.0, 60), "a4": (89.0, 250), "a5": (92.0, 900),
            "b0": (91.0, 150), "b1": (85.0, 400)}
    row = lambda a: {"arch_id": a, "predicted_error": 1 - (arch[a][0] - 1) / 100, "flops": arch[a][1] * 10**6, "used_to_fit": False}
    finals = {"A": [{**row(f"a{i}"), "arms": [{"arm": "X" if i < 3 else "Y"}]} for i in range(6)],
              "B": [row("b0"), row("b1")], "C": {"arch_ids": ["a0", "a2"], "training_seeds": [2, 3]}}
    jobs = [{"job_id": f"{a}s1", "arch_id": a, "training_seed": 1} for a in arch]
    jobs += [{"job_id": f"{a}s{s}", "arch_id": a, "training_seed": s} for a in ("a0", "a2") for s in (2, 3)]
    results = {}
    for j in jobs:
        acc = arch[j["arch_id"]][0] + {1: 0.0, 2: 0.2, 3: -0.2}[j["training_seed"]]
        results[j["job_id"]] = [{"job_id": j["job_id"], "status": "completed",
                                 "contract": {"arch_id": j["arch_id"], "training_seed": j["training_seed"], "split_id": "s",
                                              "protocol_id": "p", "fidelity_id": "F3"},
                                 "env": {"gpu": "NVIDIA A30", "precision": "bf16", "code_sha": V.EXPECTED["code_sha"],
                                         "code_dirty": False},
                                 "metrics": {"val_accuracy": acc / 100, "selected_epoch": 200}}]
    return {"campaign": "t", "split_id": "s", "protocol_id": "p", "jobs": jobs}, results, finals


def campaign_f2(results_f3, finals):
    """Block D: every architecture of A and B, 1 point under its long training (the prediction)."""
    jobs, results = [], {}
    for r in finals["A"] + finals["B"]:
        a, jid = r["arch_id"], r["arch_id"] + "f2"
        long = results_f3[a + "s1"][0]
        jobs.append({"job_id": jid, "arch_id": a, "training_seed": 1})
        results[jid] = [{**long, "job_id": jid, "contract": {**long["contract"], "protocol_id": "q", "fidelity_id": "F2"},
                         "metrics": {"val_accuracy": long["metrics"]["val_accuracy"] - 0.01, "selected_epoch": 50}}]
    return {"campaign": "u", "split_id": "s", "protocol_id": "q", "jobs": jobs}, results


def analyse(m, r, f):
    return V.analyse(m, r, *campaign_f2(campaign()[1], f), f, REF, 0.2)


class VerifyAnalysis(unittest.TestCase):
    def test_readings(self):
        m, r, f = campaign()
        out = analyse(m, r, f)
        self.assertAlmostEqual(out["noise"]["sigma"], 0.2)
        q1 = out["Q1_predicted_vs_f3"]["finalists"]
        self.assertAlmostEqual(q1["spearman"], 1.0)
        self.assertAlmostEqual(q1["bias"], -1.0)
        self.assertEqual(q1["order_inversion"], 0.0)
        self.assertIsNone(q1["dominance_error"])            # too few dominating pairs
        q3 = out["Q3_hypervolume"]
        self.assertGreater(q3["verified"]["X"], q3["verified"]["Y"])
        self.assertTrue(q3["pairs_under_noise"]["X>Y"]["stable_under_noise"])
        self.assertAlmostEqual(out["Q4_bias_per_arm"]["X"]["excess_over_all_finalists"], 0.0)
        pairs = {(p["discarded"], p["finalist"]) for p in out["Q5_discarded_dominating_finalists"]["advantage_over_gap"]}
        self.assertEqual(pairs, {("b0", "a1"), ("b0", "a4")})

    def test_f2_readings_and_shared_results_directory(self):
        m, r, f = campaign()
        out = analyse(m, r, f)
        self.assertAlmostEqual(out["Q2_predicted_vs_f2"]["finalists"]["mae"], 0.0)
        self.assertNotIn("mae_after_prior_shift", out["Q2_predicted_vs_f2"]["finalists"])
        self.assertAlmostEqual(out["Q2_f2_vs_f3"]["finalists"]["bias"], -1.0)
        m2, r2 = campaign_f2(r, f)
        self.assertEqual(V.check(m, {**r, **r2}), ([], []))          # the other campaign's results are ignored
        self.assertEqual(V.check(m2, {**r, **r2}, V.EXPECTED_F2), ([], []))
        del r2["a0f2"]
        with self.assertRaises(ValueError):
            V.analyse(m, r, m2, r2, f, REF, 0.2)

    def test_block_d_plan(self):
        import nss_n6_verify_prepare as P
        f = campaign()[2]
        for x in f["A"] + f["B"]:
            x["tranche"] = 1
        rows = P.plan_d(f)
        self.assertEqual(sorted(r["arch_id"] for r in rows), sorted(x["arch_id"] for x in f["A"] + f["B"]))
        self.assertEqual({(r["block"], r["training_seed"]) for r in rows}, {("D", 1)})

    def test_inversions(self):
        self.assertEqual(V.order_inversions([1.0, 2.0, 2.1], [2.0, 1.0, 3.0], 0.5), (0.5, 2))

    def test_incomplete_or_foreign_results_stop_the_analysis(self):
        for change in ("missing", "gpu", "seed", "twice"):
            m, r, f = campaign()
            if change == "missing":
                del r["a0s2"]
            elif change == "gpu":
                r["a1s1"][0]["env"]["gpu"] = "NVIDIA GeForce RTX 4090"
            elif change == "seed":
                r["a1s1"][0]["contract"]["training_seed"] = 2
            else:
                r["a1s1"] *= 2
            with self.assertRaises(ValueError, msg=change):
                analyse(m, r, f)


if __name__ == "__main__":
    unittest.main()
