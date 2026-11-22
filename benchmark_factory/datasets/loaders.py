"""Deterministic data access by (split manifest, protocol, training seed).

Sources return uint8 arrays (N, H, W, C) and integer labels for an index space; the official test split is not
exposed by any source. Batches are produced by ``EpochLoader``: the shuffle order and the augmentation of epoch e
depend only on (training_seed, e), so a resumed run sees exactly the batches of an uninterrupted one without
saving loader state, and the global RNG is never touched.
"""
import hashlib
import os

import numpy as np
import torch
import torch.nn.functional as F_

SYNTHETIC_ID = "synthetic-v1"


# ------------------------------------------------------------------ sources

def synthetic_source(n=256, num_classes=4, hw=16, channels=3, seed=0):
    """Learnable toy data (class-dependent colour/stripe pattern + noise). Not a dataset: tests and dry-runs only."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % num_classes
    rng.shuffle(y)
    base = rng.uniform(0.2, 0.8, size=(num_classes, 1, 1, channels))
    stripes = (np.arange(hw)[None, :, None, None] % (2 + np.arange(num_classes)[:, None, None, None]) == 0)
    x = base[y] + 0.2 * stripes[y] + rng.normal(0, 0.15, size=(n, hw, hw, channels))
    images = np.clip(x * 255, 0, 255).astype(np.uint8)
    return {"dataset_id": SYNTHETIC_ID, "dataset_version": f"synthetic-v1:n={n},k={num_classes},hw={hw},seed={seed}",
            "pool": (images, y.astype(np.int64)), "num_classes": num_classes, "index_space": "trainval_pool"}


def torchvision_source(name, data_root, download=False):
    """CIFAR-10/100 train pool only (45k/5k is taken inside it). The test split is never loaded here."""
    import torchvision
    cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[name]
    ds = cls(data_root, train=True, download=download)
    version = f"torchvision-{torchvision.__version__.split('+')[0]}:{_files_digest(os.path.join(data_root, ds.base_folder))}"
    return {"dataset_id": name, "dataset_version": version,
            "pool": (np.asarray(ds.data, dtype=np.uint8), np.asarray(ds.targets, dtype=np.int64)),
            "num_classes": len(ds.classes), "index_space": "trainval_pool"}


def medmnist_source(name, data_root, download=False):
    """Official train and val splits of a MedMNIST 2D set at 28 px, as RGB (as the native mode). No test."""
    import medmnist
    from medmnist import INFO
    cls = getattr(medmnist, INFO[name]["python_class"])
    parts = {}
    for split in ("train", "val"):
        d = cls(root=data_root, split=split, download=download, as_rgb=True)
        imgs = np.asarray(d.imgs, dtype=np.uint8)
        if imgs.ndim == 3:
            imgs = np.repeat(imgs[..., None], 3, axis=3)
        parts[split] = (imgs, np.asarray(d.labels, dtype=np.int64).reshape(-1))
    return {"dataset_id": name, "dataset_version": f"medmnist-{medmnist.__version__}",
            "train": parts["train"], "val": parts["val"], "num_classes": len(INFO[name]["label"]),
            "index_space": "official_train_val"}


def _files_digest(folder):
    h = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            h.update(name.encode())
            h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()[:12]


def arrays_for(source, manifest):
    """(train_images, train_labels, val_images, val_labels) selected by the manifest."""
    if source["dataset_id"] != manifest["dataset_id"] or source["dataset_version"] != manifest["dataset_version"]:
        raise ValueError("data source does not match the split manifest (dataset id or version)")
    tr, va = np.asarray(manifest["train_indices"]), np.asarray(manifest["val_indices"])
    if source["index_space"] == "trainval_pool":
        X, y = source["pool"]
        return X[tr], y[tr], X[va], y[va]
    (Xt, yt), (Xv, yv) = source["train"], source["val"]
    return Xt[tr], yt[tr], Xv[va], yv[va]


# ------------------------------------------------------------------ loader

def _seed_for(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:15], 16)


class EpochLoader:
    """Iterable of (inputs, labels) batches; ``set_epoch`` (1-based) fixes order and augmentation."""

    def __init__(self, images_uint8, labels, normalization, batch_size, shuffle, augmentation, seed, tag, device=None):
        """``device=None``: the reference loader (everything on the CPU, unchanged). ``device=<torch.device>``: the dataset
        lives on that device as uint8 and indexing, crop/flip and normalisation run there. The random draws are still made
        by the CPU generator (same calls, same order) and only moved to the device, and the arithmetic is the same
        IEEE operations, so the batches are bit-identical to the reference loader (checked by tests and, on CUDA, by
        scripts/factory/loader_parity.py before a campaign uses it)."""
        self.x = torch.from_numpy(np.ascontiguousarray(images_uint8)).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.mean = torch.tensor(normalization["mean"], dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(normalization["std"], dtype=torch.float32).view(1, -1, 1, 1)
        self.device = None if device is None else torch.device(device)
        if self.device is not None:
            self.x, self.y = self.x.to(self.device), self.y.to(self.device)
            self.mean, self.std = self.mean.to(self.device), self.std.to(self.device)
            # a 0-dim TENSOR divisor: dividing by a Python scalar on CUDA multiplies by the reciprocal (not bit-equal to the CPU)
            self._255 = torch.tensor(255.0, dtype=torch.float32, device=self.device)
        self.batch_size, self.shuffle, self.aug = int(batch_size), shuffle, augmentation
        self.seed, self.tag, self.epoch = seed, tag, 1

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(_seed_for(self.tag, self.seed, self.epoch))
        order = torch.randperm(len(self.y), generator=g) if self.shuffle else torch.arange(len(self.y))
        for i in range(0, len(order), self.batch_size):
            idx = order[i:i + self.batch_size]
            if self.device is None:
                x = self.x[idx].float().div_(255.0)
            else:
                idx = idx.to(self.device)
                x = self.x[idx].float() / self._255
            if self.aug == "standard_crop_flip":
                x = _crop_flip(x, g)
            yield (x - self.mean) / self.std, self.y[idx]
        if self.shuffle:
            self.epoch += 1                      # plain iteration (e.g. by the native Trainer) moves on


def _crop_flip(x, g, pad=4):
    """Random crop with zero padding + horizontal flip, vectorised; the draws come only from ``g``."""
    n, c, h, w = x.shape
    xp = F_.pad(x, (pad, pad, pad, pad))
    dev = x.device
    dy = torch.randint(0, 2 * pad + 1, (n,), generator=g).to(dev)      # draws on the CPU generator, then moved
    dx = torch.randint(0, 2 * pad + 1, (n,), generator=g).to(dev)
    flip = (torch.rand(n, generator=g) < 0.5).to(dev)
    rows = (dy[:, None] + torch.arange(h, device=dev)[None, :])[:, None, :, None]
    cols = (dx[:, None] + torch.arange(w, device=dev)[None, :])[:, None, None, :]
    out = xp[torch.arange(n, device=dev)[:, None, None, None], torch.arange(c, device=dev)[None, :, None, None], rows, cols]
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def make_loaders(source, manifest, protocol, training_seed, device=None):
    Xt, yt, Xv, yv = arrays_for(source, manifest)
    norm = manifest["normalization"]
    train = EpochLoader(Xt, yt, norm, protocol["batch_size"], True, protocol["augmentation"], training_seed,
                        f"train:{manifest['split_id']}", device=device)
    val = EpochLoader(Xv, yv, norm, protocol["eval_batch_size"], False, "none", training_seed,
                      f"val:{manifest['split_id']}", device=device)
    return train, val
