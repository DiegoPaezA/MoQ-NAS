"""GPU-resident loader: same batches, same results, only faster; always opt-in and guarded by a parity proof."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))

from benchmark_factory.datasets import loaders as L  # noqa: E402
import loader_parity as LP  # noqa: E402

NORM = {"mean": [0.4, 0.5, 0.6], "std": [0.2, 0.25, 0.3]}
# sha256 of every batch of the REFERENCE loader (train with crop/flip, epochs 1-3, and val) taken BEFORE the GPU loader existed
GOLDEN_REFERENCE = "c6c21adf345a0273623e0a4aa7a3f1828ab7998a6ac8949641665805bd958c76"


def arrays(n=300, hw=32):
    src = L.synthetic_source(n=n, num_classes=4, hw=hw, seed=3)
    return src["pool"]


class Parity(unittest.TestCase):
    def test_reference_loader_is_unchanged(self):
        X, y = arrays()
        h = hashlib.sha256()
        for sh, aug in ((True, "standard_crop_flip"), (False, "none")):
            ld = L.EpochLoader(X, y, NORM, 128, sh, aug, 7, "g")
            for ep in (1, 2, 3):
                ld.set_epoch(ep)
                for xb, yb in ld:
                    h.update(xb.numpy().tobytes()); h.update(yb.numpy().tobytes())
        self.assertEqual(h.hexdigest(), GOLDEN_REFERENCE)

    def test_resident_equals_reference_train_and_val_with_a_partial_last_batch(self):
        X, y = arrays(n=301)                                     # 301 = 2 x 128 + 45: partial tail
        r = LP.compare(X[:200], y[:200], X[200:], y[200:], NORM, 128, 100, "standard_crop_flip", "cpu", epochs=(1, 2, 5), seeds=(1, 2, 3))
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["batches"], 20)

    def test_resident_equals_reference_without_augmentation(self):
        X, y = arrays()
        r = LP.compare(X, y, X, y, NORM, 64, 64, "none", "cpu", epochs=(1, 2))
        self.assertEqual(r["mismatches"], [])

    def test_the_comparison_can_actually_fail(self):
        X, y = arrays()
        orig = L.EpochLoader.__iter__

        def bad(self):
            for xb, yb in orig(self):
                yield (xb + 1e-7 if self.device is not None else xb), yb
        with mock.patch.object(L.EpochLoader, "__iter__", bad):
            r = LP.compare(X, y, X, y, NORM, 64, 64, "none", "cpu", epochs=(1,))
        self.assertTrue(r["mismatches"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "no MPS")
    def test_resident_on_the_mac_gpu_is_exercised(self):      # informative: says nothing about CUDA
        X, y = arrays()
        r = LP.compare(X[:200], y[:200], X[200:], y[200:], NORM, 64, 64, "standard_crop_flip", "mps", epochs=(1, 2))
        self.assertEqual(r["mismatches"], [])

    def test_division_uses_a_tensor_divisor_not_a_python_scalar(self):
        # on CUDA, x / python_scalar becomes a multiplication by the reciprocal; the resident loader must not do that
        src = open(os.path.join(ROOT, "benchmark_factory", "datasets", "loaders.py")).read()
        self.assertIn("self.x[idx].float() / self._255", src)                # resident branch
        self.assertEqual(src.count(".div_(255.0)"), 1)                       # only the untouched reference branch keeps it


class EndToEnd(unittest.TestCase):
    def _run(self, loader):
        from tests.factory.test_vast_rehearsal import Rehearsal
        from benchmark_factory.worker import run_one
        t = Rehearsal("test_worker_crash_resume_two_workers_and_backup"); t.setUp()
        self.addCleanup(lambda: __import__("shutil").rmtree(t.dir, ignore_errors=True))
        with mock.patch.dict(os.environ, {"NSS_INSTANCE_ID": "x", "NSS_DPH_USD": "0.4"}):
            jid, st = run_one(t.q, "w", t.paths, device="cpu", allow_dirty=True, provider="vastai", loader=loader)
        self.assertEqual(st, "completed")
        return json.load(open(t.q.status(jid)["result_path"]))

    def test_a_job_gives_identical_metrics_and_curves_with_either_loader(self):
        a, b = self._run(None), self._run("gpu")
        self.assertEqual(a["eval_id"], b["eval_id"])
        self.assertEqual(a["metrics"], b["metrics"])
        for k in ("train_loss", "train_accuracy", "val_accuracy", "val_loss"):
            self.assertEqual(a["curves"][k], b["curves"][k], k)
        self.assertEqual((a["env"]["loader"], b["env"]["loader"]), ("cpu", "gpu_resident"))


class Guard(unittest.TestCase):
    def _worker(self, flag, extra_files=()):
        from tests.factory.test_vast_rehearsal import Rehearsal
        t = Rehearsal("test_worker_crash_resume_two_workers_and_backup"); t.setUp(); t.q.close()
        self.addCleanup(lambda: __import__("shutil").rmtree(t.dir, ignore_errors=True))
        for f in extra_files:
            open(os.path.join(t.dir, f), "w").write("{}")
        env = dict(os.environ, NSS_INSTANCE_ID="g", NSS_DPH_USD="0.4")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", "rh", "--base", t.dir,
                            "--provider", "vastai", "--allow-dirty", "--max-jobs", "1", *flag], env=env, capture_output=True, text=True, timeout=200)
        return r.stdout

    def test_off_by_default(self):
        self.assertNotIn("loader:", self._worker([]))

    def test_requested_without_parity_proof_falls_back_to_the_reference_loader(self):
        out = self._worker(["--gpu-loader", "--device", "cpu"])
        self.assertIn("reference CPU loader", out)

    def test_a_proof_without_enough_speedup_keeps_the_reference_loader(self):
        out = self._worker_with_proof({"equal": True, "speedup": 1.05})
        self.assertIn("speedup 1.05 < 1.2", out)

    def _worker_with_proof(self, proof):
        # device is "cuda"-like for the guard: a fake device string would break the run, so only the decision line is checked
        from tests.factory.test_vast_rehearsal import Rehearsal
        t = Rehearsal("test_worker_crash_resume_two_workers_and_backup"); t.setUp(); t.q.close()
        self.addCleanup(lambda: __import__("shutil").rmtree(t.dir, ignore_errors=True))
        json.dump(proof, open(os.path.join(t.dir, "GPU_LOADER_OK"), "w"))
        env = dict(os.environ, NSS_INSTANCE_ID="g", NSS_DPH_USD="0.4", NSS_GATE_WAIT_MAX_S="0")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "factory", "run_worker.py"), "--campaign", "rh", "--base", t.dir,
                            "--provider", "vastai", "--allow-dirty", "--max-jobs", "0", "--device", "mps", "--gpu-loader"],
                           env=env, capture_output=True, text=True, timeout=200)
        return r.stdout

    def test_a_proof_with_speedup_selects_the_gpu_loader(self):
        self.assertIn("loader: gpu-resident", self._worker_with_proof({"equal": True, "speedup": 2.0}))

    def test_parity_script_writes_the_proof_or_the_mismatch(self):
        d = tempfile.mkdtemp()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "factory", "loader_parity.py"), "--device", "cpu", "--synthetic",
                            "--base", d, "--epochs", "1", "2"], capture_output=True, text=True, timeout=200)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        self.assertTrue(os.path.exists(os.path.join(d, "GPU_LOADER_OK")))
        self.assertFalse(os.path.exists(os.path.join(d, "GPU_LOADER_MISMATCH")))


if __name__ == "__main__":
    unittest.main()
