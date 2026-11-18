"""Stage CL: figures of the implemented formulations (data/benchmarks/analysis/stageCL/figures/).

    python scripts/benchmarks/stageCL_figures.py

F1 the TSS cell, its six edge-genes and the four structural pair relations; F2 the dependency graphs over the genes
(positional chain, structural series forest, a learned Chow-Liu tree, the latent mixture / HMM-MPS); F3 the share of
gated edges by structural relation in the closed-loop runs.

The input of F3, data/benchmarks/analysis/stageCL/T1b/active_edges_by_relation.json, is recomputed here from the
stageCL_log.jsonl files of the gated Chow-Liu arms: CL50 (cl_cl50g) in CL-T1 and CL50D (cl_cl50gd) in CL-T1b, on
P-EF200 / P-EF12 (all generations) and on the neutral twin (generations <= 50, the neutral cut of the matrices).
"""
import collections
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from benchmarks import contextual as CX  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", "figures")
COL = {"series": "#1f6fb4", "source": "#d0832a", "target": "#3a9a5b", "disjoint": "#9a9a9a"}
GPOS = {0: (0, 0), 1: (1, 1), 2: (2, -1), 3: (3, 0)}


def f1(ax):
    for k, (s, d) in enumerate(CX.TSS_EDGES):
        (x0, y0), (x1, y1) = GPOS[s], GPOS[d]
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.2,
                                                            shrinkA=12, shrinkB=12))
        t = 0.3 if k in (2, 3) else 0.5
        ax.text(x0 + t * (x1 - x0), y0 + t * (y1 - y0) + 0.13, f"g{k}", ha="center", fontsize=9, color="#b02a2a")
    for n, (x, y) in GPOS.items():
        ax.add_patch(plt.Circle((x, y), 0.18, fc="white", ec="0.2"))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=10)
    ax.set_title("TSS cell: gene g_k = operation on edge k\n(5 ops: none, skip, conv1x1, conv3x3, avgpool)",
                 fontsize=9)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-1.5, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


def gene_graph(ax, edges, title, relcolor=True, dashed=False):
    rel = CX.structural_relations(CX.TSS_EDGES)
    ang = np.pi / 2 - np.arange(6) * 2 * np.pi / 6
    P = np.c_[np.cos(ang), np.sin(ang)]
    for a, b in edges:
        k = tuple(sorted((a, b)))
        ax.plot(*P[[a, b]].T, color=COL[rel[k]] if relcolor else "0.3", lw=2, ls="--" if dashed else "-")
    for k in range(6):
        ax.add_patch(plt.Circle(P[k], 0.17, fc="white", ec="0.2"))
        ax.text(*P[k], f"g{k}", ha="center", va="center", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")


def latent(ax):
    for k in range(6):
        ax.add_patch(plt.Circle((k * 0.5, 0), 0.15, fc="white", ec="0.2"))
        ax.text(k * 0.5, 0, f"g{k}", ha="center", va="center", fontsize=7)
        ax.add_patch(plt.Circle((k * 0.5, 0.8), 0.15, fc="#eee", ec="0.2"))
        ax.text(k * 0.5, 0.8, f"h{k}", ha="center", va="center", fontsize=7)
        ax.plot([k * 0.5, k * 0.5], [0.65, 0.15], color="0.3")
        if k < 5:
            ax.plot([k * 0.5 + 0.15, k * 0.5 + 0.35], [0.8, 0.8], color="0.3")
    ax.add_patch(plt.Circle((1.25, -0.9), 0.15, fc="#eee", ec="0.2"))
    ax.text(1.25, -0.9, "z", ha="center", va="center", fontsize=8)
    for k in range(6):
        ax.plot([1.25, k * 0.5], [-0.75, -0.15], color="0.6", lw=0.8, ls=":")
    ax.text(2.9, 0.8, "HMM = non-negative MPS\n(bond chi = #states)", fontsize=7, va="center")
    ax.text(2.9, -0.9, "mixture: one latent z", fontsize=7, va="center")
    ax.set_title("S-C3 latent models (not run in closed loop beyond MIX20)", fontsize=9)
    ax.set_xlim(-0.3, 4.4)
    ax.set_ylim(-1.3, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
AE_SPECS = {"T1": ("stageCL_T1", "cl_cl50g"), "T1b": ("stageCL_T1b", "cl_cl50gd")}
AE_INST = {"P-EF200": ("tss_c10_err_flops__dist1000_cap2000", "", None),
           "P-EF12": ("tss_c10_err12_flops__dist1000_cap2000", "", None),
           "neutral": ("tss_c10_err_flops", "__neutral", 50)}


def active_edges():
    """Share of active (gated) edges by structural relation and the most frequent pairs, per campaign and instance."""
    rel = CX.structural_relations(CX.TSS_EDGES)
    out = {}
    for tag, (camp, var) in AE_SPECS.items():
        for inst, (proto, suffix, gmax) in AE_INST.items():
            fits, edges, by, pairs = 0, 0, collections.Counter(), collections.Counter()
            for f in sorted(glob.glob(os.path.join(RUNS, camp, proto, var + suffix, "seed_*", "stageCL_log.jsonl"))):
                with open(f) as fh:
                    for line in fh:
                        x = json.loads(line)
                        if gmax is not None and x["g"] > gmax:
                            continue
                        fits += 1
                        for p, l in x["active"]:
                            a, b = sorted((int(p), int(l)))
                            edges += 1
                            by[rel[(a, b)]] += 1
                            pairs[(a, b)] += 1
            out[f"{tag}|{inst}"] = {"fits": fits, "edges": edges,
                                    "by_relation_share": {k: v / edges for k, v in by.items()} if edges else {},
                                    "top_pairs": [[list(k), v / fits] for k, v in pairs.most_common(5)]}
    with open(os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", "T1b", "active_edges_by_relation.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    active_edges()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    f1(ax[0])
    rel = CX.structural_relations(CX.TSS_EDGES)
    gene_graph(ax[1], list(rel), "pair relations between genes (15 pairs)")
    for r, c in COL.items():
        ax[1].plot([], [], color=c, lw=2, label=r)
    ax[1].legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.25, -0.05))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "F1_tss_cell_relations.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(ROOT, "data", "benchmarks", "analysis", "stageCL", "T1b", "active_edges_by_relation.json")) as f:
        ae = json.load(f)
    top = [tuple(p) for p, _ in ae["T1|P-EF200"]["top_pairs"]]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    gene_graph(ax[0], [(k, k + 1) for k in range(5)], "S-C1 positional chain\np(g_k | g_{k-1})")
    sf = CX.series_forest(CX.TSS_EDGES)
    gene_graph(ax[1], [(p[0], l) for l, p in enumerate(sf.parents) if p], "S-C2a structural series forest\n(fixed)")
    gene_graph(ax[2], top, "S-C2b Chow-Liu (learned, gated):\nmost frequent active pairs, CL50 P-EF200",
               dashed=True)
    latent(ax[3])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "F2_dependency_graphs.png"), dpi=150)
    plt.close(fig)

    keys = [("T1|P-EF200", "CL50 P-EF200"), ("T1|P-EF12", "CL50 P-EF12"), ("T1|neutral", "CL50 neutral"),
            ("T1b|P-EF200", "CL50D P-EF200"), ("T1b|P-EF12", "CL50D P-EF12"), ("T1b|neutral", "CL50D neutral")]
    base = {r: sum(1 for v in rel.values() if v == r) / len(rel) for r in COL}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = ["share of pairs"] + [l for _, l in keys]
    left = np.zeros(len(labels))
    for r, c in COL.items():
        v = np.array([base[r]] + [ae[k]["by_relation_share"].get(r, 0.0) for k, _ in keys])
        ax.barh(labels, v, left=left, color=c, label=r)
        left += v
    ax.invert_yaxis()
    ax.set_xlabel("share of gated (active) edges by structural relation")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "F3_active_edges_by_relation.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
