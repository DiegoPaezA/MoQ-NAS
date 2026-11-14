"""Export NATS-Bench TSS (+ HW-NAS-Bench) or SSS into a compact BenchmarkTable.

Run once, from the repository root, with the official files already
downloaded (they are not fetched here):

    python scripts/benchmarks/export_nats_table.py \
        --nats_dir data/benchmarks/raw/tss/NATS-tss-v1_0-3ffb9-simple \
        --hwnas data/benchmarks/raw/HW-NAS-Bench-v1_0.pickle \
        --out data/benchmarks/tables/nats_tss.npz

    python scripts/benchmarks/export_nats_table.py --space nats_sss \
        --nats_dir data/benchmarks/raw/sss/NATS-sss-v1_0-50262-simple \
        --out data/benchmarks/tables/nats_sss.npz

Fidelities: TSS 12 and 200 epochs, SSS 01, 12 and 90 epochs. Compute costs
(FLOPs, parameters, latency, training time) are read at the highest fidelity;
training times of the lower fidelities get a ``_hp<epochs>`` suffix.
HW-NAS-Bench only covers TSS.

Reads the per-architecture files of the "simple" release directly
(``<index>.pickle.pbz2``) with the official ``nats_bench`` parsing classes, so
memory stays bounded. Each column carries its dataset, split, fidelity,
aggregation, unit, sense and kind in the metadata.

With ``--allow_partial`` a directory that does not contain every
architecture of the space is exported anyway; the table is then marked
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

from benchmarks.spaces import NATS_SSS, NATS_TSS          # noqa: E402
from benchmarks.table import BenchmarkTable, sha256_of   # noqa: E402

DATASETS = ("cifar10-valid", "cifar10", "cifar100", "ImageNet16-120")
HPS = {"nats_tss": ("12", "200"), "nats_sss": ("01", "12", "90")}
SPACES = {"nats_tss": NATS_TSS, "nats_sss": NATS_SSS}
SPLITS = {"train": "train", "x-valid": "validation", "x-test": "test", "ori-test": "test"}
HW_DATASET = {"cifar10-valid": "cifar10", "cifar10": "cifar10",
              "cifar100": "cifar100", "ImageNet16-120": "ImageNet16-120"}
HW_KIND = {"edgegpu": "measured", "raspi4": "measured", "edgetpu": "measured",
           "pixel3": "measured", "eyeriss": "estimated", "fpga": "estimated"}
HW_UNIT = {"latency": "ms", "energy": "mJ", "arithmetic_intensity": "OPs/byte"}


def ds_key(ds: str) -> str:
    return ds.replace("-", "_")


def read_arch(path: str, hps=HPS["nats_tss"]):
    from nats_bench.api_utils import ArchResults, pickle_load
    raw = pickle_load(path)
    out, arch_str = {}, None
    for hp in hps:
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
            if hp == hps[-1]:
                cost = info.get_compute_costs(ds)
                for k in ("flops", "params", "latency"):
                    out[("cost", ds, k)] = float(cost[k])
                out[("cost", ds, "train_time")] = float(cost["T-train@total"])
            else:
                out[("cost" + hp, ds, "train_time")] = float(info.get_compute_costs(ds)["T-train@total"])
    return arch_str, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nats_dir", required=True)
    ap.add_argument("--space", default="nats_tss", choices=sorted(SPACES))
    ap.add_argument("--hwnas", default=None, help="HW-NAS-Bench pickle (TSS only; required for TSS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()
    space, hps = SPACES[args.space], HPS[args.space]
    if args.space == "nats_tss" and not args.hwnas:
        sys.exit("--hwnas is required for TSS")
    if args.space != "nats_tss" and args.hwnas:
        sys.exit("HW-NAS-Bench only covers TSS")

    import nats_bench
    files = sorted(glob.glob(os.path.join(args.nats_dir, "[0-9]*.pickle.pbz2")))
    indices = [int(os.path.basename(f).split(".")[0]) for f in files]
    complete = len(files) == space.size
    if not complete and not args.allow_partial:
        sys.exit(f"{len(files)} of {space.size} architectures found; use --allow_partial for a development table")

    meta_path = os.path.join(args.nats_dir, "meta.pickle.pbz2")
    meta_archs = None
    if os.path.exists(meta_path):
        from nats_bench.api_utils import pickle_load
        meta_archs = list(pickle_load(meta_path)["meta_archs"])

    arch_strs, rows, kept, unreadable = [], [], [], []
    for k, f in enumerate(files):
        try:
            a, r = read_arch(f, hps)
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
    genos = [space.from_arch_str(a) for a in arch_strs]
    checks["genotype_roundtrip"] = all(space.genotype_to_arch_str(g) == a for g, a in zip(genos, arch_strs))
    checks["distinct_arch_str"] = len(set(arch_strs)) == len(arch_strs)
    if complete:
        checks["bijection_with_all_genotypes"] = set(genos) == set(space.enumerate_genotypes())

    columns, cinfo = {}, {}
    n = len(arch_strs)

    def add(name, values, **info):
        columns[name] = np.asarray(values, dtype=float)
        cinfo[name] = info

    keys = sorted({k for r in rows for k in r})
    for key in keys:
        vals = [r.get(key, np.nan) for r in rows]
        kind, ds, what = key
        if kind in hps:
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
                    "train_time": f"s (simulated, {int(hps[-1])} epochs)"}[what]
            add(f"{ds_key(ds)}__{what}", vals, source="NATS-Bench", dataset=ds, split="none",
                unit=unit, sense="min", kind="analytic" if what in ("flops", "params") else "measured")
        elif kind.startswith("cost"):
            hp = kind[len("cost"):]
            add(f"{ds_key(ds)}__train_time_hp{hp}", vals, source="NATS-Bench", dataset=ds, split="none",
                unit=f"s (simulated, {int(hp)} epochs)", sense="min", kind="measured")

    # ---- HW-NAS-Bench, joined by arch_str (TSS only) ----
    hw = {}
    if args.hwnas:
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
        "space": space.name, "alphabet": list(space.alphabet), "num_genes": space.num_genes,
        "complete": complete, "columns": cinfo,
        "sources": {
            "nats_dir": os.path.basename(os.path.normpath(args.nats_dir)),
            "nats_files": len(files), "nats_bench_version": nats_bench.version(),
        },
        "checks": {"nats": checks, "hwnas": hw_checks} if args.hwnas else {"nats": checks},
        "exported": datetime.datetime.now().isoformat(timespec="seconds"),
        "notes": [
            "accuracies are means over the seeds available for each architecture and fidelity",
            "NATS latency: device and batch size are not documented by the API",
            "HW-NAS-Bench values < 0 (not measurable) are stored as NaN",
            "eyeriss and fpga metrics are estimated, the other devices measured",
        ],
    }
    if args.hwnas:
        metadata["sources"].update(hwnas_file=os.path.basename(args.hwnas), hwnas_sha256=sha256_of(args.hwnas))
    else:
        metadata["notes"] = [n for n in metadata["notes"] if "HW-NAS" not in n and "eyeriss" not in n]
    table = BenchmarkTable(arch_strs, columns, metadata, nats_index=indices)
    digest = table.save(args.out)
    print(f"wrote {args.out}: {n} rows, {len(columns)} columns, sha256 {digest}")
    print("checks:", checks)
    print("hw checks:", hw_checks)


if __name__ == "__main__":
    main()
