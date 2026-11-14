"""Export NATS-Bench TSS (+ HW-NAS-Bench) into a compact BenchmarkTable.

Run once, from the repository root, with the official files already
downloaded (they are not fetched here):

    python scripts/benchmarks/export_nats_table.py \
        --nats_dir data/benchmarks/raw/tss/NATS-tss-v1_0-3ffb9-simple \
        --hwnas data/benchmarks/raw/HW-NAS-Bench-v1_0.pickle \
        --out data/benchmarks/tables/nats_tss.npz

Reads the per-architecture files of the "simple" release directly
(``<index>.pickle.pbz2``) with the official ``nats_bench`` parsing classes, so
memory stays bounded. Each column carries its dataset, split, fidelity,
aggregation, unit, sense and kind in the metadata.

With ``--allow_partial`` a directory that does not contain all 15 625
architectures is exported anyway; the table is then marked
``complete: false`` and must only be used for development.

Splits (NATS-Bench conventions):
- ``cifar10-valid``: trained on half of the CIFAR-10 training set;
  ``x-valid`` is the other half (validation), ``ori-test`` the test set.
- ``cifar10``: trained on the whole training set; only ``ori-test``.
- ``cifar100`` / ``ImageNet16-120``: ``x-valid`` and ``x-test`` are the two
  halves of the original test set (``x-valid`` is the one used as
  validation in the literature); ``ori-test`` is the whole test set.
"""
import argparse
import datetime
import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.spaces import NATS_TSS          # noqa: E402
from benchmarks.table import BenchmarkTable, sha256_of   # noqa: E402

DATASETS = ("cifar10-valid", "cifar10", "cifar100", "ImageNet16-120")
HPS = ("12", "200")
SPLITS = {"train": "train", "x-valid": "validation", "x-test": "test", "ori-test": "test"}
HW_DATASET = {"cifar10-valid": "cifar10", "cifar10": "cifar10",
              "cifar100": "cifar100", "ImageNet16-120": "ImageNet16-120"}
HW_KIND = {"edgegpu": "measured", "raspi4": "measured", "edgetpu": "measured",
           "pixel3": "measured", "eyeriss": "estimated", "fpga": "estimated"}
HW_UNIT = {"latency": "ms", "energy": "mJ", "arithmetic_intensity": "OPs/byte"}


def ds_key(ds: str) -> str:
    return ds.replace("-", "_")


def read_arch(path: str):
    from nats_bench.api_utils import ArchResults, pickle_load
    raw = pickle_load(path)
    out, arch_str = {}, None
    for hp in HPS:
        if hp not in raw:
            continue
        info = ArchResults.create_from_state_dict(raw[hp])
        arch_str = info.arch_str
        for ds in info.get_dataset_names():
            seeds = info.get_dataset_seeds(ds)
            out[(hp, ds, "n_seeds")] = len(seeds)
            for split in SPLITS:
                vals = []
                for s in seeds:
                    try:
                        vals.append(info.get_metrics(ds, split, iepoch=None, is_random=s)["accuracy"])
                    except ValueError:
                        break
                if vals and len(vals) == len(seeds):
                    out[(hp, ds, split)] = float(np.mean(vals))
            if hp == "200":
                cost = info.get_compute_costs(ds)
                for k in ("flops", "params", "latency"):
                    out[("cost", ds, k)] = float(cost[k])
                out[("cost", ds, "train_time")] = float(cost["T-train@total"])
            else:
                out[("cost12", ds, "train_time")] = float(info.get_compute_costs(ds)["T-train@total"])
    return arch_str, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nats_dir", required=True)
    ap.add_argument("--hwnas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()

    import nats_bench
    files = sorted(glob.glob(os.path.join(args.nats_dir, "[0-9]*.pickle.pbz2")))
    indices = [int(os.path.basename(f).split(".")[0]) for f in files]
    complete = len(files) == NATS_TSS.size
    if not complete and not args.allow_partial:
        sys.exit(f"{len(files)} of {NATS_TSS.size} architectures found; use --allow_partial for a development table")

    meta_path = os.path.join(args.nats_dir, "meta.pickle.pbz2")
    meta_archs = None
    if os.path.exists(meta_path):
        from nats_bench.api_utils import pickle_load
        meta_archs = list(pickle_load(meta_path)["meta_archs"])

    arch_strs, rows, kept, unreadable = [], [], [], []
    for k, f in enumerate(files):
        try:
            a, r = read_arch(f)
        except (OSError, EOFError) as e:
            if complete:
                raise
            unreadable.append(os.path.basename(f))   # truncated file of a partial download
            continue
        arch_strs.append(a)
        rows.append(r)
        kept.append(indices[k])
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(files)}", flush=True)

    indices = kept
    complete = complete and not unreadable
    # ---- index coherence ----
    checks = {"unreadable_files": unreadable}
    if meta_archs is not None:
        checks["meta_archs_count"] = len(meta_archs)
        checks["file_index_matches_meta"] = all(meta_archs[i] == a for i, a in zip(indices, arch_strs))
    genos = [NATS_TSS.from_arch_str(a) for a in arch_strs]
    checks["genotype_roundtrip"] = all(NATS_TSS.genotype_to_arch_str(g) == a for g, a in zip(genos, arch_strs))
    checks["distinct_arch_str"] = len(set(arch_strs)) == len(arch_strs)
    if complete:
        checks["bijection_with_all_genotypes"] = set(genos) == set(NATS_TSS.enumerate_genotypes())

    columns, cinfo = {}, {}
    n = len(arch_strs)

    def add(name, values, **info):
        columns[name] = np.asarray(values, dtype=float)
        cinfo[name] = info

    keys = sorted({k for r in rows for k in r})
    for key in keys:
        vals = [r.get(key, np.nan) for r in rows]
        kind, ds, what = key
        if kind in HPS:
            hp = kind
            if what == "n_seeds":
                add(f"{ds_key(ds)}__hp{hp}__n_seeds", vals, source="NATS-Bench", dataset=ds,
                    fidelity_epochs=int(hp), kind="count", unit="seeds", split="none")
            else:
                add(f"{ds_key(ds)}__hp{hp}__{what.replace('-', '_')}_acc", vals, source="NATS-Bench",
                    dataset=ds, nats_split=what, split=SPLITS[what], fidelity_epochs=int(hp),
                    aggregation="mean over the available seeds of the final-epoch accuracy",
                    unit="%", sense="max", kind="tabulated")
        elif kind == "cost":
            unit = {"flops": "MFLOPs", "params": "M parameters", "latency": "s (device not documented)",
                    "train_time": "s (simulated, 200 epochs)"}[what]
            add(f"{ds_key(ds)}__{what}", vals, source="NATS-Bench", dataset=ds, split="none",
                unit=unit, sense="min", kind="analytic" if what in ("flops", "params") else "measured")
        elif kind == "cost12":
            add(f"{ds_key(ds)}__train_time_hp12", vals, source="NATS-Bench", dataset=ds, split="none",
                unit="s (simulated, 12 epochs)", sense="min", kind="measured")

    # ---- HW-NAS-Bench, joined by arch_str ----
    with open(args.hwnas, "rb") as f:
        hw = pickle.load(f)["nasbench201"]
    hw_checks = {}
    for hds, block in hw.items():
        hw_arch = [c["arch_str"] for c in block["config"]]
        pos = {a: i for i, a in enumerate(hw_arch)}
        hw_checks[hds] = {
            "rows": len(hw_arch),
            "all_nats_archs_found": all(a in pos for a in arch_strs),
            "same_index_as_nats": all(pos.get(a) == i for i, a in zip(indices, arch_strs)),
        }
        for metric, values in block.items():
            if metric == "config":
                continue
            device, _, quantity = metric.partition("_")
            vals = np.array([values[pos[a]] if a in pos else np.nan for a in arch_strs], dtype=float)
            invalid = vals < 0
            vals[invalid] = np.nan                      # e.g. edgetpu_latency = -1 (not measurable)
            add(f"hw_{ds_key(hds)}__{metric}", vals, source="HW-NAS-Bench", dataset=hds, split="none",
                device=device, unit=HW_UNIT.get(quantity, ""), sense="max" if quantity == "arithmetic_intensity" else "min",
                kind=HW_KIND.get(device, "unknown"), invalid_marked_nan=int(invalid.sum()))

    metadata = {
        "name": os.path.splitext(os.path.basename(args.out))[0],
        "space": NATS_TSS.name, "alphabet": list(NATS_TSS.alphabet), "num_genes": NATS_TSS.num_genes,
        "complete": complete, "columns": cinfo,
        "sources": {
            "nats_dir": os.path.basename(os.path.normpath(args.nats_dir)),
            "nats_files": len(files), "nats_bench_version": nats_bench.version(),
            "hwnas_file": os.path.basename(args.hwnas), "hwnas_sha256": sha256_of(args.hwnas),
        },
        "checks": {"nats": checks, "hwnas": hw_checks},
        "exported": datetime.datetime.now().isoformat(timespec="seconds"),
        "notes": [
            "accuracies are means over the seeds available for each architecture and fidelity",
            "NATS latency: device and batch size are not documented by the API",
            "HW-NAS-Bench values < 0 (not measurable) are stored as NaN",
            "eyeriss and fpga metrics are estimated, the other devices measured",
        ],
    }
    table = BenchmarkTable(arch_strs, columns, metadata, nats_index=indices)
    digest = table.save(args.out)
    print(f"wrote {args.out}: {n} rows, {len(columns)} columns, sha256 {digest}")
    print("checks:", checks)
    print("hw checks:", hw_checks)


if __name__ == "__main__":
    main()
