"""Geometry of the MoQ-NAS reference directions for M = 2, 3, 4 (roadmap stage 1).

    python scripts/benchmarks/direction_geometry.py [--out data/benchmarks/reports/direction_geometry.md]

Uses the engine's own ``MOEADHelper`` (no copy of its logic) and reports, for
each number of objectives M and of quantum individuals Nq: the directions,
how many objective axes (extreme directions) are covered, the minimum and
mean nearest-neighbour angle, interior directions, individuals per direction
and the samples each direction receives per generation (= repetition).
Descriptive only: it changes nothing in the engine.
"""
import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from algorithms.qnas.helpers.configs import MOEAConfig  # noqa: E402
from algorithms.qnas.helpers.moea_helper import MOEADHelper  # noqa: E402


def geometry(M, Nq, method="das-dennis", repetition=4):
    h = MOEADHelper(M, ["min"] * M, Nq, MOEAConfig(ref_dir_method=method))
    D = np.asarray(h._ref_dirs, float)
    ind = np.asarray(h._ind_to_dir, int)
    U = D / np.linalg.norm(D, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(U @ U.T, -1, 1)))
    np.fill_diagonal(ang, np.inf)
    nn = ang.min(axis=1) if len(D) > 1 else np.array([np.nan])
    axes = sum(any(np.allclose(d, np.eye(M)[j]) for d in D) for j in range(M))
    per_dir = np.bincount(ind, minlength=len(D))
    return {
        "M": M, "Nq": Nq, "method": method, "directions": D.round(4).tolist(), "num_directions": len(D),
        "distinct": len(np.unique(D.round(12), axis=0)) == len(D),
        "axes_covered": int(axes), "interior": int(sum(np.all(d > 1e-9) for d in D)),
        "min_angle_deg": float(nn.min()), "mean_nn_angle_deg": float(nn.mean()),
        "individuals_per_direction": per_dir.tolist(),
        "samples_per_direction_per_generation": (per_dir * repetition).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "benchmarks", "reports", "direction_geometry.md"))
    ap.add_argument("--repetition", type=int, default=4)
    args = ap.parse_args()
    rows = [geometry(M, Nq, m, args.repetition) for m in ("das-dennis", "dirichlet")
            for M in (2, 3, 4) for Nq in (3, 4, 5, 6, 8, 10)]
    L = ["# Geometría de las direcciones de referencia de MoQ-NAS", "",
         f"Calculado con `MOEADHelper` del motor; repetición = {args.repetition} muestras por individuo y generación. "
         "La configuración base usa das-dennis con Nq = 5.", "",
         "| Método | M | Nq | Direcciones | Distintas | Ejes cubiertos | Interiores | Ángulo mín. (°) | "
         "Ángulo medio al vecino (°) | Individuos por dirección | Muestras por dirección y gen. |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['method']} | {r['M']} | {r['Nq']} | {r['num_directions']} | {r['distinct']} | "
                 f"{r['axes_covered']}/{r['M']} | {r['interior']} | {r['min_angle_deg']:.1f} | "
                 f"{r['mean_nn_angle_deg']:.1f} | {r['individuals_per_direction']} | "
                 f"{r['samples_per_direction_per_generation']} |")
    L += ["", "## Direcciones de la configuración base (das-dennis, Nq = 5)", ""]
    for r in rows:
        if r["method"] == "das-dennis" and r["Nq"] == 5:
            L.append(f"- M = {r['M']}: {r['directions']}")
    os.makedirs(os.path.dirname(os.path.join(PROJECT_ROOT, args.out)), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, args.out), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
