"""N2 tests 5, 9 and 10: split manifests; resume equals uninterrupted training; parity of the own loop with the
native core/cnn/trainer.BaseTrainer. CPU only, synthetic data, a few seconds of toy training (not labels)."""
import os
import tempfile
import unittest

import numpy as np
import torch

from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets import splits as S
from benchmark_factory.search_space import get_space
from benchmark_factory.trainer import protocol as P
from benchmark_factory.trainer.loop import Interrupted, TrainingFailure, train_and_validate

TOY = "benchmark_configs/factory/protocols/toy_cpu_v1.yaml"
SPEC = {"stages": [["conv3_n"], ["dwsep3_n"], []]}


def toy_setup(role="D"):
    src = L.synthetic_source(n=160, num_classes=4, hw=16, seed=0)
    X, y = src["pool"]
    tr, va = S.stratified_trainval(y, 0.75, 2025)
    m = S.make_manifest(src["dataset_id"], src["dataset_version"], tr, va, S.mean_std(X, tr), role, "test",
                        src["index_space"], labels_train=y, labels_val=y, num_classes=4)
    return src, m


class TestSplits(unittest.TestCase):
    def test_manifest(self):
        src, m = toy_setup()
        self.assertFalse(set(m["train_indices"]) & set(m["val_indices"]))
        self.assertEqual(m["n_train"] + m["n_val"], 160)
        self.assertEqual(len(set(m["val_class_counts"])), 1)                 # stratified
        _, m2 = toy_setup()
        self.assertEqual(m["split_id"], m2["split_id"])
        _, mc = toy_setup(role="C")
        self.assertNotEqual(m["split_id"], mc["split_id"])
        with tempfile.TemporaryDirectory() as d:
            S.save_manifest(d, m)
            self.assertEqual(S.load_manifest(d, m["split_id"]), m)
            tampered = dict(m, val_indices=m["val_indices"][:-1])
            with self.assertRaises(ValueError):
                S.check_manifest(tampered)
        with self.assertRaises(ValueError):
            S.make_manifest("x", "v", [1, 2], [2, 3], {}, "D", "r", "trainval_pool")

    def test_same_rule_as_native_cifar_split(self):
        from dataset_utils.splits import deterministic_stratified_indices
        y = np.repeat(np.arange(10), 50)
        tr, va = S.stratified_trainval(y, 0.9, 2025)
        a, b = deterministic_stratified_indices(y, 0.9, 2025)
        self.assertTrue(np.array_equal(tr, np.sort(a)) and np.array_equal(va, np.sort(b)))

    def test_normalisation_uses_training_indices_only(self):
        X = np.zeros((10, 2, 2, 3), np.uint8)
        X[5:] = 255
        n = S.mean_std(X, range(5))
        self.assertEqual(n["mean"], [0.0, 0.0, 0.0])

    def test_loader_order_depends_on_seed_and_epoch_only(self):
        src, m = toy_setup()
        p = P.load(TOY)
        a, _ = L.make_loaders(src, m, p, 1)
        b, _ = L.make_loaders(src, m, p, 1)
        a.set_epoch(3)
        b.set_epoch(3)
        self.assertTrue(all(torch.equal(x[1], y[1]) for x, y in zip(a, b)))
        b.set_epoch(4)
        a.set_epoch(3)
        self.assertFalse(all(torch.equal(x[1], y[1]) for x, y in zip(a, b)))


class TestAugmentation(unittest.TestCase):
    def test_vectorised_crop_flip_matches_reference(self):
        import torch.nn.functional as F_
        x = torch.rand(6, 3, 8, 8)
        out = L._crop_flip(x, torch.Generator().manual_seed(3))
        g = torch.Generator().manual_seed(3)
        dy = torch.randint(0, 9, (6,), generator=g)
        dx = torch.randint(0, 9, (6,), generator=g)
        flip = torch.rand(6, generator=g) < 0.5
        xp = F_.pad(x, (4, 4, 4, 4))
        for k in range(6):
            ref = xp[k, :, dy[k]:dy[k] + 8, dx[k]:dx[k] + 8]
            ref = torch.flip(ref, dims=[2]) if flip[k] else ref
            self.assertTrue(torch.equal(out[k], ref))


class TestResume(unittest.TestCase):
    def _run(self, ckpt_root, stop=None):
        src, m = toy_setup()
        p = P.load(TOY)
        tr, va = L.make_loaders(src, m, p, 1)
        model = get_space("NSS-v1a").build(SPEC, (3, 16, 16), 4, seed=1)
        return train_and_validate(model, tr, va, p, "e" * 20, ckpt_root=ckpt_root, stop_after_epoch=stop)

    def test_interrupted_and_resumed_equals_continuous(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            cont = self._run(d1)
            with self.assertRaises(Interrupted):
                self._run(d2, stop=1)
            torch.manual_seed(999)                       # disturb the global RNG: the checkpoint restores it
            res = self._run(d2)
            self.assertTrue(res["resumed"])
            self.assertFalse(cont["resumed"])
            self.assertEqual(cont["metrics"], res["metrics"])
            self.assertEqual(len(res["curves"]["data_time_s"]), 3)
            for k in ("train_loss", "val_accuracy", "val_loss", "lr"):
                self.assertEqual(cont["curves"][k], res["curves"][k], k)
            self.assertEqual(len(res["segments_s"]), 2)

    def test_checkpoint_of_another_contract_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Interrupted):
                self._run(d, stop=1)
            src, m = toy_setup()
            p = dict(P.load(TOY), protocol_id="other")
            tr, va = L.make_loaders(src, m, p, 1)
            model = get_space("NSS-v1a").build(SPEC, (3, 16, 16), 4, seed=1)
            with self.assertRaises(ValueError):
                train_and_validate(model, tr, va, p, "e" * 20, ckpt_root=d)

    def test_fp16_on_cpu_is_refused_not_downgraded(self):
        src, m = toy_setup()
        p = dict(P.load(TOY), precision="fp16")
        tr, va = L.make_loaders(src, m, p, 1)
        with self.assertRaises(TrainingFailure) as cm:
            train_and_validate(get_space("NSS-v1a").build(SPEC, (3, 16, 16), 4, 1), tr, va, p, "e" * 20)
        self.assertEqual(cm.exception.cause, "unsupported_precision")

    def test_timeout_is_censored_not_silent(self):
        src, m = toy_setup()
        p = dict(P.load(TOY), max_wall_s=0)
        tr, va = L.make_loaders(src, m, p, 1)
        with self.assertRaises(TrainingFailure) as cm:
            train_and_validate(get_space("NSS-v1a").build(SPEC, (3, 16, 16), 4, 1), tr, va, p, "e" * 20)
        self.assertEqual(cm.exception.cause, "timeout")

    def test_aggregations(self):
        from benchmark_factory.trainer.loop import aggregate
        h = {"val_accuracy": [50.0, 70.0, 60.0], "val_loss": [1.0, 0.5, 0.7], "val_epoch": [3, 4, 5]}
        self.assertEqual(aggregate(h, {"aggregation": "max", "eval_window": 3})["selected_epoch"], 4)
        self.assertAlmostEqual(aggregate(h, {"aggregation": "mean", "eval_window": 3})["val_accuracy"], 60.0)
        self.assertEqual(aggregate(h, {"aggregation": "last", "eval_window": 3})["val_accuracy"], 60.0)


class TestNativeTrainerParity(unittest.TestCase):
    """Same S0 toy network, data order, seed and protocol: BaseTrainer (phase 'retrain', no scheduler, no test
    loader) and the own loop give the same per-epoch training/validation losses and validation accuracy."""

    def test_two_epoch_parity(self):
        from core.cnn.metrics.classification import Accuracy
        from core.cnn.trainer import BaseTrainer
        src, m = toy_setup()
        p = P.from_dict(dict(P.load(TOY), lr_scheduler="none", epochs=2, eval_window=2))
        spec = {"net_list": ["conv_3_1_32", "max_pool_2_2", "conv_3_1_64"] + ["no_op"] * 17}
        sp = get_space("Native-S0")

        tr, va = L.make_loaders(src, m, p, 1)
        mine = train_and_validate(sp.build(spec, (3, 16, 16), 4, seed=5), tr, va, p, "e" * 20)

        tr2, va2 = L.make_loaders(src, m, p, 1)
        model = sp.build(spec, (3, 16, 16), 4, seed=5)
        from core.cnn.master import create_optimizer
        opt = create_optimizer(model, P.optimizer_params(p))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                params = {"device": "cpu", "model_path": d, "experiment_path": d, "phase": "retrain",
                          "max_epochs": 2, "epochs_to_eval": 2, "precision": "fp32", "grad_clip_norm": 1.0,
                          "patience_retrain": 99, "eval_window_agg": "max", "lr_scheduler": None}
                native = BaseTrainer(model, torch.nn.CrossEntropyLoss(), opt, tr2, va2, None, params,
                                     [Accuracy()], []).train()
            finally:
                os.chdir(cwd)
        self.assertEqual(len(native["training_losses"]), 2)
        self.assertEqual(len(native["validation_losses"]), 2)
        self.assertNotEqual(native["training_losses"][0], native["training_losses"][1])
        np.testing.assert_allclose(mine["curves"]["train_loss"], native["training_losses"], rtol=1e-6)
        np.testing.assert_allclose(mine["curves"]["val_loss"], native["validation_losses"], rtol=1e-6)
        np.testing.assert_allclose(mine["curves"]["val_accuracy"], native["validation_accuracies"], rtol=1e-9)
        self.assertAlmostEqual(mine["metrics"]["val_accuracy"], native["best_accuracy"])


if __name__ == "__main__":
    unittest.main()
