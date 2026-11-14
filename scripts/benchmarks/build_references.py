"""Build the per-instance references and the protocol cards (roadmap stage 1).

    python scripts/benchmarks/build_references.py [--protocols name ...] \
        [--out data/benchmarks/references]

For every protocol: exact front, ideal, nadir, reference point and HV* in
``<out>/<protocol>.json`` (read by the analysis, never by the search), and a
card per protocol in ``<out>/protocol_cards.md`` with the objective columns,
their provenance, the exact-front size and the Kendall tau between objectives.
"""
import argparse
import glob
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks.evaluator import objective_sense  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402
from benchmarks.variants import config_hash, load_yaml, validate_protocol  # noqa: E402

CFG_OBJ = os.path.join(PROJECT_ROOT, "dataset_configs", "cfg_obj.json")


def card(protocol, ref, table):
    from scipy.stats import kendalltau
    cols = ref["objective_columns"]
    L = [f"## `{protocol['name']}` — M = {ref['num_objectives']}", "",
         protocol.get("_comment", "").strip(), "",
         f"- Espacio: `{protocol['space']}`; tabla `{protocol['table']}` (sha256 `{table.sha256[:12]}…`); "
         f"presupuesto {protocol['budget']} solicitudes; hash del protocolo `{config_hash(protocol)}`",
         f"- Frente exacto: **{len(ref['rows'])}** arquitecturas; HV* = {ref['hv_star']:.6f} "
         f"(punto de referencia {I.REF_POINT} tras normalizar por ideal/nadir del frente exacto)",
         f"- Columnas de informe (solo análisis): {protocol.get('report_columns', {})}", "",
         "| Objetivo | Columna | Sentido | Unidad | Tipo | Fuente | Fidelidad | Partición | Ideal | Nadir |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for o, s, lo, hi in zip(protocol["objectives"], ref["senses"], ref["ideal"], ref["nadir"]):
        info = table.column_info(o["column"])
        sign = -1 if s == "max" else 1
        L.append(f"| {o['name']} | `{o['column']}` | {s} | {info.get('unit', '')} | {info.get('kind', '')} | "
                 f"{info.get('source', '')} | {info.get('fidelity_epochs', '—')} | {info.get('nats_split', '—')} | "
                 f"{sign * lo:.6g} | {sign * hi:.6g} |")
    if len(cols) > 1:
        L += ["", "τ de Kendall entre objetivos (tabla completa): " + "; ".join(
            f"{a.split('__')[-1]}–{b.split('__')[-1]} {kendalltau(table.column(a), table.column(b)).statistic:.2f}"
            for i, a in enumerate(cols) for b in cols[i + 1:])]
    return "\n".join(L) + "\n"


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join("data", "benchmarks", "references"))
    args = ap.parse_args()
    with open(CFG_OBJ) as f:
        info = json.load(f)["objectives"]
    paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "benchmark_configs", "protocols", "*.yaml")))
    if args.protocols:
        paths = [p for p in paths if os.path.basename(p)[:-5] in args.protocols]
    tables, cards = {}, ["# Fichas de los protocolos internos", "",
                         "Generado por `scripts/benchmarks/build_references.py`. Problemas internos: "
                         "ninguno es equivalente a una formulación publicada (EvoXBench C-10/MOP, etc.).", ""]
    for path in paths:
        protocol = load_yaml(path)
        validate_protocol(protocol)
        with open(path) as f:
            protocol["_comment"] = " ".join(l[1:].strip() for l in f if l.startswith("#"))
        tpath = os.path.join(PROJECT_ROOT, protocol["table"])
        if tpath not in tables:
            tables[tpath] = BenchmarkTable.load(tpath)
        table = tables[tpath]
        cols = [o["column"] for o in protocol["objectives"]]
        senses = [objective_sense(o["name"], info) for o in protocol["objectives"]]
        ref = I.build_reference(table, cols, senses, protocol_name=protocol["name"])
        out = os.path.join(PROJECT_ROOT, args.out, protocol["name"] + ".json")
        I.save_reference(ref, out)
        cards.append(card(protocol, ref, table))
        print(f"{protocol['name']:38s} M={ref['num_objectives']} front={len(ref['rows']):4d} hv*={ref['hv_star']:.4f}")
    with open(os.path.join(PROJECT_ROOT, args.out, "protocol_cards.md"), "w") as f:
        f.write("\n".join(cards))
    print("cards ->", os.path.join(args.out, "protocol_cards.md"))


if __name__ == "__main__":
    main()
