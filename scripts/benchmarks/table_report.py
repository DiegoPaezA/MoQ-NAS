"""Data report of an exported NATS table (TSS or SSS).

    python scripts/benchmarks/table_report.py data/benchmarks/tables/nats_tss.npz \
        [--out data/benchmarks/reports/nats_tss]

Writes ``report.json`` and ``report.md`` with: seeds per fidelity, NaN and
distinct values per column, Kendall tau between candidate objectives,
exact-front sizes of the candidate formulations (2, 3 and 4 objectives) and,
for TSS, isomorphism classes of the cell (computational-graph equivalence).
Reads only the table; it runs no search.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.pareto_tools import nondominated_mask, to_min  # noqa: E402
from benchmarks.spaces import NATS_TSS  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

DATASETS = {  # search split for each dataset (test splits are never used in search)
    "cifar10": ("cifar10_valid", "hw_cifar10"),
    "cifar100": ("cifar100", "hw_cifar100"),
    "ImageNet16-120": ("ImageNet16_120", "hw_ImageNet16_120"),
}
TOP_HP = {"nats_tss": "200", "nats_sss": "90"}


def candidate_columns(nats, hw, space="nats_tss"):
    if space == "nats_sss":
        return {
            "val_acc_hp90": f"{nats}__hp90__x_valid_acc",
            "val_acc_hp12": f"{nats}__hp12__x_valid_acc",
            "val_acc_hp01": f"{nats}__hp01__x_valid_acc",
            "params": f"{nats}__params",
            "flops": f"{nats}__flops",
            "nats_latency": f"{nats}__latency",
        }
    return {
        "val_acc_hp200": f"{nats}__hp200__x_valid_acc",
        "val_acc_hp12": f"{nats}__hp12__x_valid_acc",
        "params": f"{nats}__params",
        "flops": f"{nats}__flops",
        "nats_latency": f"{nats}__latency",
        "edgegpu_latency": f"{hw}__edgegpu_latency",
        "edgegpu_energy": f"{hw}__edgegpu_energy",
        "pixel3_latency": f"{hw}__pixel3_latency",
        "raspi4_latency": f"{hw}__raspi4_latency",
        "edgetpu_latency": f"{hw}__edgetpu_latency",
        "eyeriss_latency": f"{hw}__eyeriss_latency",
        "fpga_latency": f"{hw}__fpga_latency",
    }


def formulations(c, space="nats_tss"):
    if space == "nats_sss":
        acc = (c["val_acc_hp90"], "max")
        return {
            "S-2a (acc, params)": [acc, (c["params"], "min")],
            "S-2b (acc, flops)": [acc, (c["flops"], "min")],
            "S-2c (acc, nats_lat)": [acc, (c["nats_latency"], "min")],
            "S-3 (acc, params, nats_lat)": [acc, (c["params"], "min"), (c["nats_latency"], "min")],
            "S-3b (acc, flops, nats_lat)": [acc, (c["flops"], "min"), (c["nats_latency"], "min")],
        }
    return {
        "T-2a (acc, params)": [(c["val_acc_hp200"], "max"), (c["params"], "min")],
        "T-2b (acc, edgegpu_lat)": [(c["val_acc_hp200"], "max"), (c["edgegpu_latency"], "min")],
        "T-3 (acc, flops, edgegpu_lat)": [(c["val_acc_hp200"], "max"), (c["flops"], "min"),
                                          (c["edgegpu_latency"], "min")],
        "T-3 (acc, flops, pixel3_lat)": [(c["val_acc_hp200"], "max"), (c["flops"], "min"),
                                         (c["pixel3_latency"], "min")],
        "T-3e (acc, edgegpu_lat, edgegpu_energy)": [(c["val_acc_hp200"], "max"), (c["edgegpu_latency"], "min"),
                                                    (c["edgegpu_energy"], "min")],
        "T-4 (acc, flops, edgegpu_lat, pixel3_lat)": [(c["val_acc_hp200"], "max"), (c["flops"], "min"),
                                                      (c["edgegpu_latency"], "min"), (c["pixel3_latency"], "min")],
        "T-4r (acc, flops, edgegpu_lat, raspi4_lat)": [(c["val_acc_hp200"], "max"), (c["flops"], "min"),
                                                       (c["edgegpu_latency"], "min"), (c["raspi4_latency"], "min")],
        "T-4e (acc, flops, edgegpu_lat, edgegpu_energy)": [(c["val_acc_hp200"], "max"), (c["flops"], "min"),
                                                           (c["edgegpu_latency"], "min"), (c["edgegpu_energy"], "min")],
    }


# ------------------------------------------------------- isomorphism ------

def canonical_cell(genotype) -> str:
    """Canonical string of the function computed by a TSS cell.

    Nodes 0..3, node 0 is the input, node 3 the output; edge (i->j) carries an
    operation. 'none' edges are dropped, a node with no live input is zero and
    propagates nothing; sums are commutative, so inputs are sorted.
    """
    ops = [NATS_TSS.alphabet[g] for g in genotype]
    edges = {(0, 1): ops[0], (0, 2): ops[1], (1, 2): ops[2], (0, 3): ops[3], (1, 3): ops[4], (2, 3): ops[5]}
    expr = {0: "x"}
    for j in (1, 2, 3):
        terms = []
        for i in range(j):
            op = edges[(i, j)]
            if op == "none" or expr[i] is None:
                continue
            terms.append(expr[i] if op == "skip_connect" else f"{op}({expr[i]})")
        expr[j] = "+".join(sorted(terms)) if terms else None
        if expr[j] is not None and len(terms) > 1:
            expr[j] = f"[{expr[j]}]"
    return expr[3] or "zero"


# ------------------------------------------------------------ report ------

def kendall(a, b):
    from scipy.stats import kendalltau
    ok = np.isfinite(a) & np.isfinite(b)
    return float(kendalltau(a[ok], b[ok]).statistic)


def front_info(table, objs):
    cols = [c for c, _ in objs]
    senses = [s for _, s in objs]
    F = to_min(np.column_stack([table.column(c) for c in cols]), senses)
    ok = np.all(np.isfinite(F), axis=1)
    rows = np.flatnonzero(ok)[nondominated_mask(F[ok])]
    return {
        "columns": cols,
        "rows_with_nan_excluded": int((~ok).sum()),
        "front_rows": int(len(rows)),
        "front_distinct_vectors": int(len(np.unique(F[rows], axis=0))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--out", default="data/benchmarks/reports/nats_tss")
    args = ap.parse_args()
    table = BenchmarkTable.load(args.table)
    os.makedirs(args.out, exist_ok=True)
    rep = {"table": args.table, "sha256": table.sha256, "rows": len(table)}

    cols = sorted(table.columns)
    rep["columns"] = {
        c: {"nan": int(np.isnan(table.column(c)).sum()),
            "distinct": int(len(np.unique(table.column(c)[np.isfinite(table.column(c))])))}
        for c in cols}
    rep["seeds"] = {c: {str(k): v for k, v in sorted(Counter(table.column(c).astype(int).tolist()).items())}
                    for c in cols if c.endswith("__n_seeds")}

    space = table.metadata.get("space")
    rep["space"] = space
    if space == "nats_tss":
        rep["isomorphism"] = isomorphism(table)
    rep["datasets"] = {}
    for ds, (nats, hw) in DATASETS.items():
        c = candidate_columns(nats, hw, space)
        c = {k: v for k, v in c.items() if v in table.columns}
        names = list(c)
        tau = {a: {b: kendall(table.column(c[a]), table.column(c[b])) for b in names} for a in names}
        acc = c[f"val_acc_hp{TOP_HP[space]}"]
        d = {
            "columns": c,
            "kendall_tau": tau,
            "tau_val_vs_test_top_fidelity": kendall(table.column(acc),
                                                    table.column(f"{nats}__hp{TOP_HP[space]}__ori_test_acc")),
            "fronts": {k: front_info(table, v) for k, v in formulations(c, space).items()},
        }
        rep["datasets"][ds] = d

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(to_markdown(rep))


def isomorphism(table):
    rep = {}
    genos = [NATS_TSS.from_arch_str(s) for s in table.arch_strs]
    canon = [canonical_cell(g) for g in genos]
    classes = Counter(canon)
    rep = {
        "classes": len(classes),
        "zero_output_architectures": classes.get("zero", 0),
        "largest_class": max(classes.values()),
        "architectures_in_nontrivial_classes": int(sum(v for v in classes.values() if v > 1)),
    }
    # do isomorphic rows share metrics? (they were trained separately, so accuracy differs; costs should not)
    by = {}
    for i, k in enumerate(canon):
        by.setdefault(k, []).append(i)
    multi = [v for k, v in by.items() if len(v) > 1 and k != "zero"]
    for name in ("cifar10_valid__params", "cifar10_valid__flops", "hw_cifar10__edgegpu_latency",
                 "cifar10_valid__hp200__x_valid_acc"):
        x = table.column(name)
        rep[f"classes_with_identical_{name}"] = int(
            sum(len(np.unique(x[v][np.isfinite(x[v])])) <= 1 for v in multi))
    rep["nontrivial_classes_excluding_zero"] = len(multi)
    return rep


def to_markdown(rep):
    L = [f"# Informe de datos: `{rep['table']}`", "",
         f"- Filas: {rep['rows']}; sha256 `{rep['sha256'][:16]}…`", ""]
    L += ["## Semillas por fidelidad (nº de arquitecturas por nº de semillas)", "",
          "| Columna | Distribución |", "|---|---|"]
    L += [f"| `{c}` | {d} |" for c, d in rep["seeds"].items()]
    L += ["", "## Columnas con NaN", ""]
    nan = {c: v for c, v in rep["columns"].items() if v["nan"]}
    L += [f"- `{c}`: {v['nan']} NaN" for c, v in nan.items()] or ["- Ninguna."]
    L += ["", "## Valores distintos (columnas de coste)", "", "| Columna | Distintos |", "|---|---|"]
    L += [f"| `{c}` | {v['distinct']} |" for c, v in rep["columns"].items()
          if not ("_acc" in c or "n_seeds" in c or "train_time" in c)]
    iso = rep.get("isomorphism")
    L += [] if iso is None else ["", "## Isomorfismo de la celda", "",
          f"- Clases de equivalencia funcional: {iso['classes']} (de {rep['rows']})",
          f"- Arquitecturas con salida cero (sin camino entrada→salida): {iso['zero_output_architectures']}",
          f"- Clases no triviales (excluida la cero): {iso['nontrivial_classes_excluding_zero']}; "
          f"arquitecturas en clases con >1 miembro: {iso['architectures_in_nontrivial_classes']}; "
          f"clase mayor: {iso['largest_class']}"]
    L += [f"- Clases no triviales con `{k.split('identical_')[1]}` idéntico en todos sus miembros: {v}"
          for k, v in (iso or {}).items() if k.startswith("classes_with_identical_")]
    for ds, d in rep["datasets"].items():
        names = list(d["columns"])
        L += ["", f"## {ds}", "",
              f"- τ de Kendall validación vs test (máxima fidelidad): {d['tau_val_vs_test_top_fidelity']:.3f}", "",
              "### Frentes exactos", "", "| Formulación | Filas en el frente | Vectores distintos | Filas con NaN excluidas |",
              "|---|---|---|---|"]
        L += [f"| {k} | {v['front_rows']} | {v['front_distinct_vectors']} | {v['rows_with_nan_excluded']} |"
              for k, v in d["fronts"].items()]
        L += ["", "### τ de Kendall entre objetivos candidatos", "",
              "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        L += [f"| {a} | " + " | ".join(f"{d['kendall_tau'][a][b]:.2f}" for b in names) + " |" for a in names]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
