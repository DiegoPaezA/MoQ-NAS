"""Static figures of the Stage A campaign (read-only; inputs from data/benchmarks/analysis/stageA/).

    python scripts/benchmarks/stageA_figures.py   -> data/benchmarks/analysis/stageA/figures/*.png
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
AN = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageA")
FIG = os.path.join(AN, "figures")
ARMS = ["E6", "E3", "E0", "N2D", "N3D", "MOEAD", "MOEAD-S", "RS", "LOMONAS", "IMS-LOMONAS"]
LAB = {"E6": "MoQ-NAS E6", "E3": "E3 (no xover)", "E0": "E0 (frozen)", "N2D": "NSGA-II", "N3D": "NSGA-III",
       "MOEAD": "MOEA/D N20-T4", "MOEAD-S": "MOEA/D N100-T20 (sens.)", "RS": "Random search",
       "LOMONAS": "LOMONAS", "IMS-LOMONAS": "IMS-LOMONAS"}
STYLE = {"E6": ("C3", "-"), "E3": ("C1", "-"), "E0": ("C7", ":"), "N2D": ("C0", "-"), "N3D": ("C2", "-"),
         "MOEAD": ("C4", "-"), "MOEAD-S": ("C4", "--"), "RS": ("k", ":"), "LOMONAS": ("C5", "-"),
         "IMS-LOMONAS": ("C6", "-")}
INST = ("P-EF200", "P-EF12")


def anytime():
    rows = list(csv.DictReader(open(os.path.join(AN, "anytime.csv"))))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, inst in zip(axs, INST):
        for arm in ARMS:
            r = [x for x in rows if x["instance"] == inst and x["arm"] == arm and x["igd_plus_median"]]
            if not r:
                continue
            u = [int(x["U"]) for x in r]
            c, ls = STYLE[arm]
            ax.plot(u, [float(x["igd_plus_median"]) for x in r], color=c, ls=ls, lw=1.6, label=LAB[arm])
        ax.set_yscale("log")
        ax.set_xlabel("distinct architectures evaluated (U)")
        ax.set_ylabel("median IGD+ (20 seeds, log)")
        ax.set_title(inst)
        for u in (100, 250, 500, 1000):
            ax.axvline(u, color="0.85", lw=0.8, zorder=0)
    axs[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "anytime_igd_plus.png"), dpi=150)
    plt.close(fig)


def strips():
    rows = list(csv.DictReader(open(os.path.join(AN, "per_seed.csv"))))
    for u in (250, 1000):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, inst in zip(axs, INST):
            data = [[float(r[f"igd_plus_U{u}"]) for r in rows if r["instance"] == inst and r["arm"] == a] for a in ARMS]
            ax.boxplot(data, widths=0.55, showfliers=False)
            for i, d in enumerate(data):
                ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-.18, .18, len(d)), d, s=9,
                           color=STYLE[ARMS[i]][0], alpha=.7)
            ax.set_xticks(range(1, len(ARMS) + 1), [LAB[a] for a in ARMS], rotation=40, ha="right", fontsize=8)
            ax.set_ylabel(f"IGD+ at U = {u} (lower is better)")
            ax.set_title(f"{inst}: per seed (n = 20)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"per_seed_igd_plus_U{u}.png"), dpi=150)
        plt.close(fig)


def fronts():
    from benchmarks import indicators as I
    from benchmarks.budget import first_distinct
    from benchmarks.pareto_tools import nondominated_mask
    from benchmarks.table import BenchmarkTable
    import yaml
    mx = yaml.safe_load(open(os.path.join(ROOT, "benchmark_configs", "matrices", "stageA_competitive.yaml")))
    t = BenchmarkTable.load(os.path.join(ROOT, "data", "benchmarks", "tables", "nats_tss.npz"))
    per = list(csv.DictReader(open(os.path.join(AN, "per_seed.csv"))))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, inst in zip(axs, INST):
        spec = mx["instances"][inst]
        ref = I.load_reference(os.path.join(ROOT, "data", "benchmarks", "references", spec["reference"] + ".json"), t)
        fr = np.asarray(ref["front"], float)
        o = np.argsort(fr[:, 1])
        ax.step(fr[o, 1], 100 + fr[o, 0], where="post", color="k", lw=2.2, label="exact front", zorder=5)
        for arm in ("E6", "N3D", "MOEAD", "LOMONAS", "RS"):
            sub = [r for r in per if r["instance"] == inst and r["arm"] == arm]
            v = np.array([float(r["igd_plus_U1000"]) for r in sub])
            seed = int(sub[int(np.argsort(v)[len(v) // 2])]["seed"])              # median seed
            d = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA", spec["protocol"],
                             mx["arms"][arm]["variant"], f"seed_{seed:03d}")
            with np.load(os.path.join(d, "eval_trace.npz")) as z:
                F = np.asarray(z["objectives"], float).copy()
                rows_ = z["row"]
            F[:, 0] = -F[:, 0]
            _, Fb, _ = first_distinct(rows_, F, n_distinct=1000)
            nd = Fb[nondominated_mask(Fb)]
            nd = nd[np.argsort(nd[:, 1])]
            c, ls = STYLE[arm]
            ax.step(nd[:, 1], 100 + nd[:, 0], where="post", color=c, ls=ls, lw=1.3, label=f"{LAB[arm]} (seed {seed})")
        ax.set_xlabel("FLOPs (M)")
        ax.set_ylabel("validation error (%)")
        ax.set_title(f"{inst}: found front at U = 1000, median seed")
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fronts_U1000_median_seed.png"), dpi=150)
    plt.close(fig)


def pmf_curves():
    cur = json.load(open(os.path.join(AN, "learning", "curves.json")))
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for j, inst in enumerate(INST):
        for code, c in (("E0", "C7"), ("E3", "C1"), ("E6", "C3")):
            ks = [k for k in cur if k.startswith(f"{inst}|{code}|")]
            n = min(len(cur[k]["entropy"]) for k in ks)
            for i, met in enumerate(("entropy", "front_mass")):
                M = np.array([cur[k][met][:n] for k in ks])
                axs[i, j].plot(range(1, n + 1), np.median(M, 0), color=c, label=code)
                axs[i, j].fill_between(range(1, n + 1), np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=c, alpha=.15)
        axs[0, j].set_ylabel("mean normalised entropy of the PMFs")
        axs[1, j].set_ylabel("exact-front mass (× uniform)")
        axs[1, j].set_xlabel("generation")
        axs[0, j].set_title(inst)
        axs[0, j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pmf_entropy_front_mass.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    anytime()
    strips()
    fronts()
    pmf_curves()
    print(sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
