"""Export the TSS table in the data formats read by the original ELO-Lab code (A-V4 only).

The exported files are used ONLY by the A-V4 fidelity control (docs/stages/stageA_lomonas_fidelity.md):
the original problem classes read them, and the adapter in "fidelity" mode reads the same files.
The Stage A campaign never reads them (it uses benchmarks.evaluator.BenchmarkEvaluator).

  NASBench201/[CIFAR-10]_data.p (LOMONAS api_201) and nb201/nb201_data_cifar10.p (IMS-LOMONAS):
      data['200'][key] = {val_acc: [.. 12 values, [11] = hp12 x-valid acc / 100],
                          test_acc: [hp200 ori-test acc / 100], FLOPs, params, latency, train_time}
      key = ''.join(op indices of the 6 edges, NB201 order)
  nb201/nb201_pf_cifar10.json, nb201_pf_val_cifar10.json: {'err&params': exact fronts}, used for logging only.

    python scripts/benchmarks/elo_lab_export.py   (any env with numpy)
"""
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from benchmarks.spaces import NATS_TSS  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "external", "elo_lab")


def _front(F):
    F = np.asarray(F, float)
    keep = [i for i in range(len(F)) if not np.any(np.all(F <= F[i], 1) & np.any(F < F[i], 1))]
    return np.unique(F[keep], axis=0)


def main():
    t = BenchmarkTable.load(os.path.join(ROOT, "data", "benchmarks", "tables", "nats_tss.npz"))
    alpha = list(NATS_TSS.alphabet)
    val12, test = t.column("cifar10_valid__hp12__x_valid_acc"), t.column("cifar10__hp200__ori_test_acc")
    flops, params = t.column("cifar10_valid__flops"), t.column("cifar10_valid__params")
    lat = t.column("cifar10_valid__latency")
    data = {"200": {}}
    for row, s in enumerate(t.arch_strs):
        ops = [o.split("~")[0] for node in s.split("+") for o in node.split("|") if o]
        key = "".join(str(alpha.index(o)) for o in ops)
        data["200"][key] = {"val_acc": [float("nan")] * 11 + [float(val12[row]) / 100],
                            "test_acc": [float(test[row]) / 100], "FLOPs": float(flops[row]),
                            "params": float(params[row]), "latency": float(lat[row]), "train_time": 0.0}
    os.makedirs(os.path.join(OUT, "nb201"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "NASBench201"), exist_ok=True)
    with open(os.path.join(OUT, "NASBench201", "[CIFAR-10]_data.p"), "wb") as f:
        pickle.dump(data, f)
    with open(os.path.join(OUT, "nb201", "nb201_data_cifar10.p"), "wb") as f:
        pickle.dump(data, f)
    pf = _front(np.c_[100 - test, params]).tolist()
    pf_val = _front(np.c_[100 - val12, params]).tolist()
    with open(os.path.join(OUT, "nb201", "nb201_pf_cifar10.json"), "w") as f:
        json.dump({"err&params": pf}, f)
    with open(os.path.join(OUT, "nb201", "nb201_pf_val_cifar10.json"), "w") as f:
        json.dump({"err&params": pf_val}, f)
    print(f"{len(data['200'])} architectures -> {OUT}; test front {len(pf)}, val front {len(pf_val)}; "
          f"table sha256 {t.sha256[:12]}")


if __name__ == "__main__":
    main()
