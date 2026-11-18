"""NSS benchmark plan: optional warmup (absent = previous behaviour and protocol_id), NSS protocol drafts, and the
label-free selection rules (pilot12, catalog splits)."""
import glob
import math
import os
import unittest

import torch

from benchmark_factory.catalog import selection as S
from benchmark_factory.trainer import protocol as P
from benchmark_factory.trainer.loop import _scheduler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROT = os.path.join(ROOT, "benchmark_configs", "factory", "protocols")


def lrs(sched, opt, n):
    out = []
    for _ in range(n):
        out.append(opt.param_groups[0]["lr"])
        sched.step()
    return out


class TestWarmup(unittest.TestCase):
    def opt(self):
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)

    def test_warmup_then_cosine(self):
        o = self.opt()
        got = lrs(_scheduler("cosine", o, 5, warmup_epochs=1), o, 5)
        want = [0.05] + [0.1 * 0.5 * (1 + math.cos(math.pi * i / 4)) for i in range(4)]
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b)

    def test_no_warmup_is_the_previous_scheduler(self):
        o1, o2 = self.opt(), self.opt()
        a = lrs(_scheduler("cosine", o1, 7), o1, 7)
        b = lrs(torch.optim.lr_scheduler.CosineAnnealingLR(o2, T_max=7, eta_min=0), o2, 7)
        self.assertEqual(a, b)

    def test_existing_protocol_ids_unchanged(self):
        self.assertEqual(P.load(os.path.join(PROT, "f1_cifar10_v1.yaml"))["protocol_id"], "390ab5e0572efe75")
        self.assertEqual(P.load(os.path.join(PROT, "toy_cpu_v1.yaml"))["protocol_id"], "b4c9a6f378915e4c")

    def test_nss_protocols(self):
        for f in glob.glob(os.path.join(PROT, "nss_*.yaml")):
            p = P.load(f)
            self.assertEqual((p["optimizer"], p["batch_size"], p["lr_scheduler"]), ("SGD", 128, "cosine"))
            self.assertEqual(p["eval_window"], p["epochs"])                 # validation every epoch
            self.assertEqual(p["augmentation"], "standard_crop_flip")
            if p["status"] == "test_only":
                self.assertEqual(p["precision"], "fp32")
        with self.assertRaises(ValueError):
            P.from_dict({**P.load(os.path.join(PROT, "nss_f1_cifar10_v1.yaml")), "lr_scheduler": "none"})


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = S.reference_sample()
        cls.pilot = S.pilot12(ref=cls.ref)

    def test_pilot12(self):
        self.assertEqual(len(self.pilot), 12)
        self.assertEqual(len({r["arch_id"] for r in self.pilot}), 12)
        self.assertEqual(sum(r["pilot_seed_repeats"] for r in self.pilot), 7)
        self.assertEqual(12 + 2 * 7, 26)
        fams = {S.dominant_family(r["spec"]) for r in self.pilot}
        self.assertEqual(fams, {"conv3", "conv5", "dwsep3", "mbconv3", "res3", "seconv3"})
        for r in self.pilot:                                      # label-free: only identity and F0
            self.assertFalse(any(k.startswith(("val_", "test", "acc")) for k in r))
        self.assertEqual([r["arch_id"] for r in S.pilot12(ref=self.ref)], [r["arch_id"] for r in self.pilot])

    def test_stratified_partition(self):
        recs = self.ref[:500]
        roles = S.surrogate_split(recs)
        self.assertEqual({k: roles.count(k) for k in set(roles)}, {"train": 400, "val": 50, "test": 50})
        self.assertEqual(roles, S.surrogate_split(list(recs)))
        sub, split = S.cifar100_subset(recs)
        self.assertEqual((len(sub), split.count("train"), split.count("val"), split.count("test")), (300, 210, 45, 45))


if __name__ == "__main__":
    unittest.main()
