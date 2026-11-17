"""Write a split manifest (indices, normalisation from the training indices only, role).

    python scripts/factory/split.py --dataset synthetic-v1 --role D
    python scripts/factory/split.py --dataset cifar10 --role D [--train-subset 10000]   # needs local data, no download
"""
import argparse

from _common import paths

from benchmark_factory.datasets import loaders as L
from benchmark_factory.datasets import splits as S


def build(dataset, role, data_root, train_subset=None, split_seed=2025, train_size=0.9):
    if dataset == L.SYNTHETIC_ID:
        src = L.synthetic_source(n=256, num_classes=4, hw=32, seed=0)
        X, y = src["pool"]
        tr, va = S.stratified_trainval(y, 0.75, split_seed)
        rule = f"stratified_trainval(train_size=0.75, split_seed={split_seed})"
    elif dataset in ("cifar10", "cifar100"):
        src = L.torchvision_source(dataset, data_root, download=False)
        X, y = src["pool"]
        tr, va = S.stratified_trainval(y, train_size, split_seed)
        rule = f"dataset_utils.splits.deterministic_stratified_indices(train_size={train_size}, split_seed={split_seed})"
    else:
        raise SystemExit("MedMNIST manifests use the official splits; not needed for the MVP dry-run")
    if train_subset:
        tr = S.stratified_subset(tr, y, train_subset, split_seed)
        rule += f" + stratified_subset(n={train_subset}, seed={split_seed})"
    norm = S.mean_std(X, tr)
    return S.make_manifest(src["dataset_id"], src["dataset_version"], tr, va, norm, role, rule, src["index_space"],
                           labels_train=y, labels_val=y, num_classes=src["num_classes"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--role", choices=("D", "C"), required=True)
    ap.add_argument("--train-subset", type=int, default=None)
    ap.add_argument("--data-root", default=None, help="default datasets/<dataset>_data (local, never downloaded)")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    import os
    m = build(a.dataset, a.role, a.data_root or os.path.join(p["data"], f"{a.dataset}_data"), a.train_subset)
    print(S.save_manifest(p["splits"], m), m["n_train"], m["n_val"], m["normalization"])


if __name__ == "__main__":
    main()
