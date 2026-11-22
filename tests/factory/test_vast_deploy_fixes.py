"""Regressions found by the first real N3 deployment (2026-11-22): every one made all 26 jobs fail in seconds."""
import ast
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


class DeployFixes(unittest.TestCase):
    def test_torchvision_version_ignores_local_cuda_tag(self):
        import tempfile
        import numpy as np
        from benchmark_factory.datasets import loaders as L

        class Fake:
            base_folder = "cifar-10-batches-py"
            def __init__(self, root, train=True, download=False):
                self.data, self.targets = np.zeros((2, 32, 32, 3), np.uint8), [0, 1]
                self.classes = list("ab")

        import torchvision
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "cifar-10-batches-py"))
            open(os.path.join(d, "cifar-10-batches-py", "f"), "w").write("x")
            with mock.patch.object(torchvision.datasets, "CIFAR10", Fake), \
                    mock.patch.object(torchvision, "__version__", "0.29.1+cu130"):
                v1 = L.torchvision_source("cifar10", d)["dataset_version"]
            with mock.patch.object(torchvision.datasets, "CIFAR10", Fake), \
                    mock.patch.object(torchvision, "__version__", "0.29.1"):
                v2 = L.torchvision_source("cifar10", d)["dataset_version"]
        self.assertEqual(v1, v2)
        self.assertTrue(v1.startswith("torchvision-0.29.1:"))

    def test_requirements_cover_every_third_party_import_of_the_worker(self):
        req = open(os.path.join(ROOT, "docker", "requirements-nss-cuda.txt")).read().lower()
        names = set(re.findall(r"^([a-z0-9_.-]+)==", req, re.M))
        for need in ("torch", "torchvision", "numpy", "pyyaml", "scikit-learn", "medmnist", "pymoo", "matplotlib", "seaborn", "plotly"):
            self.assertIn(need, names, need)
        # every package of the pin file has an exact version (a pin without == would drift between instances)
        loose = [l for l in req.splitlines() if l.strip() and not l.startswith("#") and "==" not in l]
        self.assertEqual(loose, [])

    def test_preflight_links_cifar_root_and_smoke_tests_the_worker(self):
        src = open(os.path.join(ROOT, "scripts", "factory", "vast", "preflight.py")).read()
        ast.parse(src)
        self.assertIn('"cifar-10-batches-py"', src)
        self.assertIn("os.symlink", src)
        self.assertIn("import benchmark_factory.worker", src)
        self.assertIn("not in the split manifests", src)


if __name__ == "__main__":
    unittest.main()
