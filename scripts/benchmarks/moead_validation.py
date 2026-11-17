"""Validation of algorithms/ga/moead_zl2007.py on the continuous suites of Zhang & Li (2007, §V).

Settings of the paper (§V-E, verified on the published PDF): N = 100 (H = 99)
for the 2-objective ZDT instances and N = 300 (H = 23) for the 3-objective
DTLZ instances, T = 20, 250 generations, SBX (eta 20, rate 1.0, one child) and
polynomial mutation (eta 20, rate 1/n); no external population (the final
population is the approximation, §V-C); D-metric (IGD) to 500 (2 obj.) or 990
(3 obj.) points of the Pareto front. Instances as defined in the paper: ZDT1-3
n = 30, ZDT4 and ZDT6 n = 10, and the paper's DTLZ1/DTLZ2 (n = 10; PF sum f = 1
and sum f^2 = 1). Reference values: Table VII of the paper.

Reference implementation: pymoo 0.6 ``MOEAD`` on the ZDT instances, with the
same N, T, operators and generations (its own differences: random order of the
subproblems, strict replacement, delta = prob_neighbor_mating).

    python scripts/benchmarks/moead_validation.py run [--seeds 30] [--pymoo_seeds 10]
    python scripts/benchmarks/moead_validation.py summary
"""
import argparse
import json
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from algorithms.ga.moead_zl2007 import MOEADCore, nondominated_mask, weight_vectors  # noqa: E402

OUT = os.path.join(PROJECT_ROOT, "data", "benchmarks", "analysis", "moead_validation")
PAPER_TABLE_VII = {"ZDT1": (0.0055, 0.0039), "ZDT2": (0.0079, 0.0109), "ZDT3": (0.0143, 0.0091),
                   "ZDT4": (0.0076, 0.0023), "ZDT6": (0.0042, 0.0003),
                   "DTLZ1": (0.0317, 0.0005), "DTLZ2": (0.0389, 0.0001)}


# --------------------------------------------------------------------------
# Problems (minimisation), as written in §V-A of the paper
# --------------------------------------------------------------------------

def _zdt_g(x):
    return 1 + 9 * x[1:].sum() / (len(x) - 1)


def zdt1(x):
    g = _zdt_g(x)
    return np.array([x[0], g * (1 - np.sqrt(x[0] / g))])


def zdt2(x):
    g = _zdt_g(x)
    return np.array([x[0], g * (1 - (x[0] / g) ** 2)])


def zdt3(x):
    g = _zdt_g(x)
    return np.array([x[0], g * (1 - np.sqrt(x[0] / g) - x[0] / g * np.sin(10 * np.pi * x[0]))])


def zdt4(x):
    g = 1 + 10 * (len(x) - 1) + np.sum(x[1:] ** 2 - 10 * np.cos(4 * np.pi * x[1:]))
    return np.array([x[0], g * (1 - np.sqrt(x[0] / g))])


def zdt6(x):
    f1 = 1 - np.exp(-4 * x[0]) * np.sin(6 * np.pi * x[0]) ** 6
    g = 1 + 9 * (x[1:].sum() / (len(x) - 1)) ** 0.25
    return np.array([f1, g * (1 - (f1 / g) ** 2)])


def dtlz1(x):
    n = len(x)
    g = 100 * (n - 2) + 100 * np.sum((x[2:] - 0.5) ** 2 - np.cos(20 * np.pi * (x[2:] - 0.5)))
    return np.array([(1 + g) * x[0] * x[1], (1 + g) * x[0] * (1 - x[1]), (1 + g) * (1 - x[0])])


def dtlz2(x):
    g = np.sum(x[2:] ** 2)
    a, b = x[0] * np.pi / 2, x[1] * np.pi / 2
    return np.array([(1 + g) * np.cos(a) * np.cos(b), (1 + g) * np.cos(a) * np.sin(b), (1 + g) * np.sin(a)])


def _box(n, lo, hi):
    return np.full(n, lo, float), np.full(n, hi, float)


def problems():
    zdt4_lo, zdt4_hi = _box(10, -5, 5)
    zdt4_lo[0], zdt4_hi[0] = 0, 1
    dt2_lo, dt2_hi = _box(10, -1, 1)
    dt2_lo[:2], dt2_hi[:2] = 0, 1
    return {
        "ZDT1": (zdt1, 2, _box(30, 0, 1)), "ZDT2": (zdt2, 2, _box(30, 0, 1)),
        "ZDT3": (zdt3, 2, _box(30, 0, 1)), "ZDT4": (zdt4, 2, (zdt4_lo, zdt4_hi)),
        "ZDT6": (zdt6, 2, _box(10, 0, 1)), "DTLZ1": (dtlz1, 3, _box(10, 0, 1)),
        "DTLZ2": (dtlz2, 3, (dt2_lo, dt2_hi)),
    }


def true_front(name):
    """500 (2 obj.) or 990 (3 obj.) points of the PF."""
    f1 = np.linspace(0, 1, 500)
    if name in ("ZDT1", "ZDT4"):
        return np.c_[f1, 1 - np.sqrt(f1)]
    if name == "ZDT2":
        return np.c_[f1, 1 - f1 ** 2]
    if name == "ZDT6":
        f1 = np.linspace(0.2807753191, 1, 500)
        return np.c_[f1, 1 - f1 ** 2]
    if name == "ZDT3":   # dense sampling, non-dominated filter, 500 points evenly spaced along it
        f1 = np.linspace(0, 0.852, 200_001)
        F = np.c_[f1, 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)]
        F = F[_nd_2d(F)]
        return F[np.linspace(0, len(F) - 1, 500).round().astype(int)]
    W = weight_vectors(3, 43)          # 990 points
    if name == "DTLZ1":
        return W
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def _nd_2d(F):
    order = np.lexsort((F[:, 1], F[:, 0]))
    keep = np.zeros(len(F), bool)
    best = np.inf
    for i in order:
        if F[i, 1] < best:
            keep[i], best = True, F[i, 1]
    return keep


def d_metric(F, Pstar):
    d = np.linalg.norm(Pstar[:, None, :] - np.asarray(F)[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def spacing(F):
    """Schott's spacing of the non-dominated points (uniformity; 0 = perfectly even)."""
    F = np.asarray(F)[nondominated_mask(F)]
    F = np.unique(F, axis=0)
    if len(F) < 3:
        return float("nan")
    d = np.abs(F[:, None, :] - F[None, :, :]).sum(-1)
    np.fill_diagonal(d, np.inf)
    m = d.min(1)
    return float(np.std(m, ddof=1))


# --------------------------------------------------------------------------
# Real-coded operators of the paper: SBX + polynomial mutation (Deb's NSGA-II code)
# --------------------------------------------------------------------------

class RealOps:
    def __init__(self, lo, hi, eta_c=20.0, eta_m=20.0, pc=1.0, pm=None):
        self.lo, self.hi = lo, hi
        self.n = len(lo)
        self.eta_c, self.eta_m, self.pc = eta_c, eta_m, pc
        self.pm = 1.0 / self.n if pm is None else pm

    def sample(self, n, rng):
        return [self.lo + rng.random(self.n) * (self.hi - self.lo) for _ in range(n)]

    def _sbx(self, a, b, rng):
        c1, c2 = a.copy(), b.copy()
        if rng.random() > self.pc:
            return c1, c2
        for j in range(self.n):
            if rng.random() > 0.5 or abs(a[j] - b[j]) <= 1e-14:
                continue
            y1, y2 = min(a[j], b[j]), max(a[j], b[j])
            yl, yu = self.lo[j], self.hi[j]
            u = rng.random()
            e = self.eta_c + 1
            beta = 1 + 2 * (y1 - yl) / (y2 - y1)
            alpha = 2 - beta ** -e
            bq = (u * alpha) ** (1 / e) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / e)
            v1 = 0.5 * ((y1 + y2) - bq * (y2 - y1))
            beta = 1 + 2 * (yu - y2) / (y2 - y1)
            alpha = 2 - beta ** -e
            bq = (u * alpha) ** (1 / e) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / e)
            v2 = 0.5 * ((y1 + y2) + bq * (y2 - y1))
            v1, v2 = min(max(v1, yl), yu), min(max(v2, yl), yu)
            if rng.random() <= 0.5:
                v1, v2 = v2, v1
            c1[j], c2[j] = v1, v2
        return c1, c2

    def _pm(self, y, rng):
        y = y.copy()
        e = self.eta_m + 1
        for j in range(self.n):
            if rng.random() >= self.pm:
                continue
            yl, yu = self.lo[j], self.hi[j]
            d1, d2 = (y[j] - yl) / (yu - yl), (yu - y[j]) / (yu - yl)
            u = rng.random()
            if u <= 0.5:
                val = 2 * u + (1 - 2 * u) * (1 - d1) ** e
                dq = val ** (1 / e) - 1
            else:
                val = 2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** e
                dq = 1 - val ** (1 / e)
            y[j] = min(max(y[j] + dq * (yu - yl), yl), yu)
        return y

    def variation(self, xa, xb, rng):
        c1, c2 = self._sbx(xa, xb, rng)
        return self._pm(c1 if rng.random() < 0.5 else c2, rng)   # one offspring (§V-E)

    @staticmethod
    def key(x):
        return tuple(np.round(x, 12))


def run_ours(name, seed, generations=250, normalization="none", replacement="leq", trace_every=None):
    fn, M, (lo, hi) = problems()[name]
    H = 99 if M == 2 else 23

    def evaluate(xs, gen):
        return np.array([fn(x) for x in xs])

    core = MOEADCore(M, H, 20, RealOps(lo, hi), evaluate, np.random.default_rng(seed),
                     normalization=normalization, replacement=replacement, external_population=False)
    core.initialize()
    curve = []
    P = true_front(name)
    for g in range(generations):
        core.run_generation()
        if trace_every and (g + 1) % trace_every == 0:
            curve.append((core.evaluations, d_metric(core.FV, P)))
    return core, curve


def run_pymoo(name, seed, generations=250, delta=0.9):
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize
    from pymoo.problems import get_problem
    prob = get_problem(name.lower(), n_var=30 if name in ("ZDT1", "ZDT2", "ZDT3") else 10)
    alg = MOEAD(weight_vectors(2, 99), n_neighbors=20, prob_neighbor_mating=delta,
                crossover=SBX(prob=1.0, eta=20), mutation=PM(eta=20))
    res = minimize(prob, alg, ("n_gen", generations), seed=seed, verbose=False)
    return res.pop.get("F")


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in PAPER_TABLE_VII:
        P = true_front(name)
        for seed in range(1, a.seeds + 1):
            t0 = time.time()
            core, curve = run_ours(name, seed, trace_every=50 if seed == 1 else None)
            rows.append({"impl": "zl2007", "problem": name, "seed": seed, "variant": "tch",
                         "d_metric": d_metric(core.FV, P), "spacing": spacing(core.FV),
                         "evaluations": core.evaluations, "replacements": core.stats["replacements"],
                         "distinct_final": len({core.ops.key(x) for x in core.X}),
                         "seconds": time.time() - t0, "curve": curve})
            print(name, seed, round(rows[-1]["d_metric"], 5), round(rows[-1]["seconds"], 1), flush=True)
        if name == "ZDT3":     # §V-G of the paper: normalization on disparately scaled objectives
            for seed in range(1, a.seeds + 1):
                core, _ = run_ours(name, seed, normalization="population")
                rows.append({"impl": "zl2007", "problem": name, "seed": seed, "variant": "tch_norm",
                             "d_metric": d_metric(core.FV, P), "spacing": spacing(core.FV),
                             "evaluations": core.evaluations})
        if M_of(name) == 2:
            for seed in range(1, a.pymoo_seeds + 1):
                for delta in (0.9, 1.0):
                    F = run_pymoo(name, seed, delta=delta)
                    rows.append({"impl": "pymoo", "problem": name, "seed": seed,
                                 "variant": f"delta{delta}", "d_metric": d_metric(F, P),
                                 "spacing": spacing(F)})
    # reproducibility: same seed twice gives the identical final population
    c1, _ = run_ours("ZDT1", 7, generations=20)
    c2, _ = run_ours("ZDT1", 7, generations=20)
    repro = bool(np.array_equal(np.array(c1.X), np.array(c2.X)) and np.array_equal(c1.FV, c2.FV))
    with open(os.path.join(OUT, "runs.json"), "w") as f:
        json.dump({"rows": rows, "reproducible_same_seed": repro}, f, indent=1)
    cmd_summary(a)


def M_of(name):
    return problems()[name][1]


def cmd_summary(a):
    with open(os.path.join(OUT, "runs.json")) as f:
        data = json.load(f)
    rows = data["rows"]
    out, lines = [], ["# MOEA/D (Zhang & Li 2007) — validation on ZDT/DTLZ", "",
                      f"Reproducible with the same seed: {data['reproducible_same_seed']}", "",
                      "| problem | impl | variant | n | D-metric mean (sd) | median | paper Table VII | spacing median |",
                      "|---|---|---|---|---|---|---|---|"]
    for name in PAPER_TABLE_VII:
        for impl, variant in (("zl2007", "tch"), ("zl2007", "tch_norm"), ("pymoo", "delta0.9"), ("pymoo", "delta1.0")):
            sel = [r for r in rows if r["problem"] == name and r["impl"] == impl and r["variant"] == variant]
            if not sel:
                continue
            d = np.array([r["d_metric"] for r in sel])
            sp = np.array([r["spacing"] for r in sel], dtype=float)
            pm, ps = PAPER_TABLE_VII[name]
            rec = {"problem": name, "impl": impl, "variant": variant, "n": len(sel),
                   "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                   "median": float(np.median(d)), "paper_mean": pm, "paper_sd": ps,
                   "spacing_median": float(np.nanmedian(sp))}
            out.append(rec)
            lines.append(f"| {name} | {impl} | {variant} | {len(sel)} | {rec['mean']:.4f} ({rec['sd']:.4f}) | "
                         f"{rec['median']:.4f} | {pm:.4f} ({ps:.4f}) | {rec['spacing_median']:.4f} |")
    curves = {r["problem"]: r["curve"] for r in rows if r.get("curve")}
    lines += ["", "## D-metric along the run (seed 1; evaluations, D)", "", "```", json.dumps(curves), "```"]
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"table": out, "curves_seed1": curves,
                   "reproducible_same_seed": data["reproducible_same_seed"]}, f, indent=1)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--pymoo_seeds", type=int, default=10)
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
