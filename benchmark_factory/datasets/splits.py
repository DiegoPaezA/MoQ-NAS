"""Split manifests (dataset_protocols.md §1, data_partitions.md §2.2).

A manifest fixes the training and validation indices, the normalisation (computed on the training indices only)
and the role of the split (D or C). ``split_id`` hashes all of that. The official test split never appears in a
manifest: it is quarantine (Q) and outside the MVP (F4).

The stratified 45k/5k CIFAR rule is the project's own ``dataset_utils.splits.deterministic_stratified_indices``
with ``split_seed`` 2025, i.e. the same indices as the historical F13v1c retraining.
"""
import os

import numpy as np

from dataset_utils.splits import deterministic_stratified_indices

from .. import ids, schemas
from ..io import atomic_write_json, read_json


def stratified_trainval(labels, train_size, split_seed):
    tr, va = deterministic_stratified_indices(np.asarray(labels), train_size, int(split_seed))
    return np.sort(tr), np.sort(va)


def stratified_subset(indices, labels, n, seed):
    """n indices out of ``indices``, stratified by label (same splitter, so the rule stays the project's)."""
    indices = np.asarray(indices)
    if n >= len(indices):
        return np.sort(indices)
    sub, _ = deterministic_stratified_indices(np.asarray(labels)[indices], n / len(indices), int(seed))
    return np.sort(indices[sub[:n]])


def mean_std(images_uint8_nhwc, indices):
    x = images_uint8_nhwc[np.asarray(indices)].astype(np.float64) / 255.0
    return {"mean": [round(float(v), 6) for v in x.mean(axis=(0, 1, 2))],
            "std": [round(float(v), 6) for v in x.std(axis=(0, 1, 2))]}


def make_manifest(dataset_id, dataset_version, train_indices, val_indices, normalization, role, rule,
                  index_space, labels_train=None, labels_val=None, num_classes=None):
    if role not in schemas.SPLIT_ROLES:
        raise ValueError("split role must be D or C")
    tr = sorted(int(i) for i in train_indices)
    va = sorted(int(i) for i in val_indices)
    if index_space == "trainval_pool" and set(tr) & set(va):
        raise ValueError("training and validation indices overlap")
    m = {"dataset_id": dataset_id, "dataset_version": dataset_version, "role": role, "rule": rule,
         "index_space": index_space, "train_indices": tr, "val_indices": va, "n_train": len(tr), "n_val": len(va),
         "normalization": normalization, "num_classes": num_classes}
    if labels_train is not None:
        m["train_class_counts"] = np.bincount(np.asarray(labels_train)[tr], minlength=num_classes or 0).tolist()
    if labels_val is not None:
        m["val_class_counts"] = np.bincount(np.asarray(labels_val)[va], minlength=num_classes or 0).tolist()
    m["split_id"] = ids.split_id(dataset_id, dataset_version, tr, va, normalization, role)
    return m


def check_manifest(m):
    sid = ids.split_id(m["dataset_id"], m["dataset_version"], m["train_indices"], m["val_indices"],
                       m["normalization"], m["role"])
    if sid != m["split_id"]:
        raise ValueError(f"split manifest content does not match its split_id ({sid} != {m['split_id']})")
    if m["index_space"] == "trainval_pool" and set(m["train_indices"]) & set(m["val_indices"]):
        raise ValueError("training and validation indices overlap")
    return m


def save_manifest(root, m):
    path = os.path.join(root, f"{m['split_id']}.json")
    atomic_write_json(path, m)
    return path


def load_manifest(root, split_id):
    return check_manifest(read_json(os.path.join(root, f"{split_id}.json")))
