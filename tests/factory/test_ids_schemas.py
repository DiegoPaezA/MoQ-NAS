"""N2 tests 1 and 11: stable identities; test quarantine in the result schema."""
import copy
import unittest

from benchmark_factory import ids, schemas
from benchmark_factory.trainer import protocol as P


def contract(**kw):
    c = {"arch_id": "a" * 16, "space_version": "NSS-v1a", "dataset_id": "cifar10", "split_id": "s" * 16,
         "input_resolution": [32, 32], "fidelity_id": "F1", "protocol_id": "p" * 16, "training_seed": 1}
    c.update(kw)
    return c


def result(**kw):
    c = contract()
    eid = ids.eval_id(c["arch_id"], c["dataset_id"], c["split_id"], c["input_resolution"], c["fidelity_id"],
                      c["protocol_id"], c["training_seed"])
    r = {"schema_version": 1, "eval_id": eid, "job_id": eid, "attempt": 1, "status": "completed", "fidelity_id": "F1",
         "contract": c, "metrics": {"val_accuracy": 50.0, "val_loss": 1.0, "selected_epoch": 3, "aggregation": "max",
                                    "eval_window": 2},
         "curves": {"train_loss": [1.0], "val_accuracy": [50.0], "val_loss": [1.0]},
         "static": {"params": 10, "flops": 20}, "cost": {"wall_s": 1.0, "resumed": False},
         "env": {"code_sha": "x", "code_dirty": False, "torch": "2", "device": "cpu", "precision": "fp32"},
         "started_at": "t0", "finished_at": "t1"}
    r.update(kw)
    return r


class TestIds(unittest.TestCase):
    def test_same_content_same_id(self):
        spec = {"stages": [["conv3_n"], [], ["res3_w", "dwsep3_n"]]}
        self.assertEqual(ids.arch_id("NSS-v1a", spec), ids.arch_id("NSS-v1a", copy.deepcopy(spec)))
        self.assertEqual(ids.arch_id("NSS-v1a", spec), ids.arch_id("NSS-v1a", dict(reversed(list(spec.items())))))

    def test_changed_field_changes_id(self):
        spec = {"stages": [["conv3_n"], [], []]}
        self.assertNotEqual(ids.arch_id("NSS-v1a", spec), ids.arch_id("NSS-v1b", spec))
        base = ids.eval_id("a", "cifar10", "s", [32, 32], "F1", "p", 1)
        for args in (("b", "cifar10", "s", [32, 32], "F1", "p", 1), ("a", "cifar100", "s", [32, 32], "F1", "p", 1),
                     ("a", "cifar10", "t", [32, 32], "F1", "p", 1), ("a", "cifar10", "s", [28, 28], "F1", "p", 1),
                     ("a", "cifar10", "s", [32, 32], "F2", "p", 1), ("a", "cifar10", "s", [32, 32], "F1", "q", 1),
                     ("a", "cifar10", "s", [32, 32], "F1", "p", 2)):
            self.assertNotEqual(base, ids.eval_id(*args))
        self.assertEqual(len(base), 20)

    def test_split_and_protocol_ids(self):
        n = {"mean": [0.5], "std": [0.2]}
        a = ids.split_id("d", "v", [1, 2], [3], n, "D")
        self.assertEqual(a, ids.split_id("d", "v", [1, 2], [3], dict(n), "D"))
        self.assertNotEqual(a, ids.split_id("d", "v", [1, 2], [3], n, "C"))
        self.assertNotEqual(a, ids.split_id("d", "v", [1, 3], [2], n, "D"))
        p = P.load("benchmark_configs/factory/protocols/toy_cpu_v1.yaml")
        q = dict(p, status="frozen", notes="x")
        self.assertEqual(p["protocol_id"], ids.protocol_id({k: v for k, v in q.items() if k != "protocol_id"}))
        r = dict(p, epochs=4)
        self.assertNotEqual(p["protocol_id"], ids.protocol_id({k: v for k, v in r.items() if k != "protocol_id"}))

    def test_partition_roles(self):
        roles = [ids.partition_role(ids.sha256_hex(str(i))[:16]) for i in range(4000)]
        share = {r: roles.count(r) / len(roles) for r in "STV"}
        self.assertAlmostEqual(share["S"], 0.70, delta=0.03)
        self.assertAlmostEqual(share["T"], 0.15, delta=0.03)
        self.assertEqual(ids.partition_bucket("abc"), ids.partition_bucket("abc"))


class TestQuarantine(unittest.TestCase):
    def test_valid_result(self):
        self.assertEqual(schemas.validate_result(result()), [])

    def test_test_and_generic_keys_rejected(self):
        for bad in ({"test_accuracy": 1.0}, {"accuracy": 1.0}, {"loss": 1.0}, {"auc": 0.9}):
            r = result()
            r["metrics"].update(bad)
            self.assertTrue(schemas.validate_result(r), bad)
        r = result()
        r["curves"]["test_accuracy"] = [1.0]
        self.assertTrue(schemas.validate_result(r))

    def test_f4_and_contract(self):
        self.assertTrue(schemas.validate_result(result(fidelity_id="F4")))
        r = result()
        r["contract"]["training_seed"] = 2
        self.assertIn("eval_id does not match the contract", schemas.validate_result(r))

    def test_protocol_rules(self):
        p = P.load("benchmark_configs/factory/protocols/toy_cpu_v1.yaml")
        for bad in ({"precision": "fp8"}, {"fidelity_id": "F4"}, {"eval_window": 9}, {"aggregation": "median"}):
            self.assertTrue(schemas.validate_protocol(dict(p, **bad)), bad)

    def test_job_roles(self):
        j = {"job_id": "e", "eval_id": "e", "arch_id": "a", "space_version": "NSS-v1a",
             "architecture_manifest_hash": "h", "dataset_id": "cifar100", "split_id": "s", "split_role": "C",
             "input_resolution": [32, 32], "fidelity_id": "F1", "protocol_id": "p", "train_protocol_version": "x",
             "training_seed": 1, "metric_protocol": "validation_only", "campaign": "c", "campaign_role": "D"}
        self.assertTrue(schemas.validate_job(j))
        self.assertEqual(schemas.validate_job(dict(j, split_role="D")), [])
        self.assertTrue(schemas.validate_job(dict(j, split_role="D", metric_protocol="test")))


class TestIndependence(unittest.TestCase):
    def test_no_optimizer_import_and_no_side_effects(self):
        """The Factory never imports the search engine (algorithms/) and importing it writes nothing."""
        import os
        import subprocess
        import sys
        import tempfile
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        code = ("import sys, importlib, pkgutil, benchmark_factory as bf\n"
                "for m in pkgutil.walk_packages(bf.__path__, 'benchmark_factory.'): importlib.import_module(m.name)\n"
                "bad = [m for m in sys.modules if m == 'algorithms' or m.startswith('algorithms.')]\n"
                "print('BAD' if bad else 'OK', bad)")
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, PYTHONPATH=root)
            out = subprocess.run([sys.executable, "-c", code], cwd=d, env=env, capture_output=True, text=True)
            self.assertIn("OK", out.stdout, out.stdout + out.stderr)
            self.assertEqual(os.listdir(d), [])


if __name__ == "__main__":
    unittest.main()
