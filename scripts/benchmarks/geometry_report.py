"""Reference-direction geometries G0/G1/G2 for M = 3, 4 and D = 5 (roadmap v1.1, stage 3A.2).

    python scripts/benchmarks/geometry_report.py [--out data/benchmarks/reports/stage3_geometry.md]

G0 comes from the engine's own ``MOEADHelper``; G1/G2 from
``benchmarks.geometry``. For every geometry and every rotation used by
``ref_dir_rotation: seed`` it lists the directions and their description
(axes, interior directions, angles, weight per objective). Descriptive only.
"""
import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from algorithms.qnas.helpers.configs import MOEAConfig  # noqa: E402
from algorithms.qnas.helpers.moea_helper import MOEADHelper  # noqa: E402
from benchmarks import geometry as G  # noqa: E402


def sets(M, D=5):
    yield "G0 engine", 0, np.asarray(MOEADHelper(M, ["min"] * M, D, MOEAConfig())._ref_dirs)
    for code, geo in (("G1 extremes_centroid", "extremes_centroid"), ("G2 maximin_interior", "maximin_interior")):
        seen = []
        for r in range(M):
            Dr = G.build(geo, M, D, r)
            if not any(np.array_equal(Dr, s) for s in seen):
                seen.append(Dr)
                yield code, r, Dr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "benchmarks", "reports", "stage3_geometry.md"))
    args = ap.parse_args()
    lines = ["# Geometrías de direcciones (D = 5)", ""]
    for M in (3, 4):
        lines += [f"## M = {M}", "", "| geometría | rotación | direcciones | ejes | interiores | ángulo mín. | "
                  "ángulo NN medio | peso por objetivo | dispersión |", "|---|---|---|---|---|---|---|---|---|"]
        for code, r, D in sets(M):
            rep = G.report(D)
            dirs = "; ".join("(" + ", ".join(f"{x:.3g}" for x in d) + ")" for d in rep["directions"])
            lines.append(f"| {code} | {r} | {dirs} | {rep['axes']} | {rep['strictly_interior']} | "
                         f"{rep['min_angle_deg']:.1f}° | {rep['mean_nn_angle_deg']:.1f}° | "
                         f"{rep['weight_per_objective']} | {rep['weight_spread']:.3f} |")
        lines.append("")
    best = {M: G._maximin(M, 5, G.MAXIMIN_H) for M in (3, 4)}
    lines += ["G2: maximin exacto (ramificación y poda) sobre la red Das-Dennis H = 12 con pesos >= 1/12; "
              + "; ".join(f"M = {M}: ángulo mínimo {b[1]:.2f}°, {b[2]} conjuntos óptimos" for M, b in best.items()), ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
