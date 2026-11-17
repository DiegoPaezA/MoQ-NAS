"""Stage 4B, preliminary tests (offline, no engine change): source, size and memory of the PMF targets.

    python scripts/benchmarks/stage4b_preliminary.py [check|run|summary]

Rule A1 (the engine's mode update, via ``pmf_audit.engine_step``) in every cell. Only the information that
builds the target q changes, one factor per cell (benchmark_configs/matrices/stage4b_target_memory.yaml):
  source  'archive' = cumulative archive front (engine) | 'window' = front of the requests of the last W gens
  K       number of elites per direction (capped by the pool size, as in the engine helper)
  beta    temporal memory of the histogram, q_mem <- beta q_mem + (1 - beta) q (per individual, all genes,
          every generation, initialised with the first q); winner and bump are taken from q_mem.
The closed-loop simulator is the one validated in 4A (``stage4a_preliminary.Simulator``); with F0 settings
this code path consumes the random stream exactly as the 4A simulator ('check' verifies it seed by seed).
Outputs in data/benchmarks/runs/stage4b/_preliminary/.
"""
import csv
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

import stage4a_preliminary as S4A  # noqa: E402
from algorithms.pareto.diversity import crowding_distance  # noqa: E402
from algorithms.pareto.dominance import fast_nondominated_sort  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct  # noqa: E402
from benchmarks.diagnostics import mean_pairwise_jsd  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "runs", "stage4b", "_preliminary")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stage4b_target_memory.yaml")
F, L = S4A.F, S4A.L


def front_of(G, Fv, M):
    if not len(G):
        return G, Fv
    idx = fast_nondominated_sort(Fv, ["min"] * M)[0]
    return G[idx], Fv[idx]


class Simulator4B(S4A.Simulator):
    def run(self, rule="mode", c=1, seed=1, source="archive", W=1, K=5, beta=0.0, T=99, Nq=5, R=4):
        rng = np.random.default_rng(seed)
        q = S4A.qu(c)
        P = np.full((Nq, L, F), 1.0 / F)
        qmem = None
        seq_rows, seq_F = [], []
        arch_G, arch_F = np.zeros((0, L), int), np.zeros((0, self.M))
        window = []                                    # (G, F) of the unique new genotypes of each generation
        seen = set()
        tvs, fm10 = [], None
        prev_el, jac, n_el, pool_n = [None] * Nq, [], [], []
        for gen in range(T + 1):
            S = np.array([[rng.choice(F, p=P[k, l]) for l in range(L)] for _ in range(R) for k in range(Nq)])
            iota = rng.random()
            Fb = np.empty((len(S), self.M))
            for i, s in enumerate(S):
                row = self.row_of[tuple(int(x) for x in s)]
                seq_rows.append(row)
                Fb[i] = rng.random(self.M) if self.neutral else self.ctx["Fmin"][row]
            seq_F.append(Fb)
            new = [i for i, s in enumerate(map(tuple, S)) if s not in seen and not seen.add(s)]
            arch_G, arch_F = front_of(np.vstack([arch_G, S[new]]), np.vstack([arch_F, Fb[new]]), self.M)
            first = {}
            for i, s in enumerate(map(tuple, S)):         # window: every request, oldest value per genotype
                first.setdefault(s, i)
            idx = sorted(first.values())
            window = (window + [(S[idx], Fb[idx])])[-W:]
            if gen == 0:
                continue
            u = gen - 1
            if source == "archive":
                pG, pF = arch_G, arch_F
            elif source == "window":
                wG = np.vstack([w[0] for w in window])
                wF = np.vstack([w[1] for w in window])
                _, keep = np.unique(wG, axis=0, return_index=True)
                keep = np.sort(keep)
                pG, pF = front_of(wG[keep], wF[keep], self.M)
            else:
                raise ValueError(source)
            cd = crowding_distance(pF, list(range(len(pF))))
            order = np.argsort(cd)[::-1]
            pool_G, pool_F = pG[order], pF[order]
            pool_n.append(len(pool_G))
            eta_u, mu = A.schedule(u, T, F, q)
            g01 = self.helper._normalize_objectives_01(pool_F)
            cons = self.helper._quantile_thresholds(g01)
            elites = []
            for k in range(Nq):
                lam = self.helper._ref_dirs[self.helper._ind_to_dir[k]]
                Ek = pool_G[self.helper.elite_indices(g01, cons, lam, K)]
                elites.append(Ek)
                es = {tuple(e) for e in Ek}
                n_el.append(len(es))
                if prev_el[k] is not None:
                    jac.append(len(es & prev_el[k]) / len(es | prev_el[k]))
                prev_el[k] = es
            if beta > 0:
                qfull = np.stack([A.histogram_rows(elites[k], np.arange(L), F) for k in range(Nq)])
                qmem = qfull if qmem is None else beta * qmem + (1 - beta) * qfull
            old = P.copy()
            sel = rng.random((Nq, L)) <= eta_u
            if rule != "frozen":
                for k in range(Nq):
                    cols = np.flatnonzero(sel[k])
                    if not cols.size:
                        continue
                    Q = qmem[k, cols] if beta > 0 else A.histogram_rows(elites[k], cols, F)
                    P[k, cols] = S4A.apply_rule(rule, P[k, cols], Q, iota * mu, rng)
            tvs.append(float(S4A.tv(P, old).mean()))
            if gen == 10:
                fm10 = self.front_mass(P)
        rows = np.asarray(seq_rows)
        rec = {"entropy_last": S4A.hnorm(P), "share_maxp_gt_0p8": float(np.mean(P.max(-1) > 0.8)),
               "jsd_between_individuals": mean_pairwise_jsd(P),
               "tv_per_gen_mean": float(np.mean(tvs)), "tv_per_gen_first10": float(np.mean(tvs[:10])),
               "share_entries_le_0p01_last": float(np.mean(P <= 0.01)),
               "elite_jaccard_consecutive": float(np.mean(jac)), "elite_distinct": float(np.mean(n_el)),
               "pool_size_mean": float(np.mean(pool_n)),
               "distinct_total": int(len(np.unique(rows))),
               "duplicate_fraction": 1 - len(np.unique(rows)) / len(rows)}
        if not self.neutral:
            Fall = np.vstack(seq_F)
            rec["front_mass_ratio_g10"] = fm10 / self.uni
            rec["front_mass_ratio_last"] = self.front_mass(P) / self.uni
            for U in (500, 1000):
                r, Fu, ok = first_distinct(rows, Fall, n_distinct=U)
                rec[f"reached_{U}"] = int(ok)
                if ok:
                    rec[f"igd_plus_{U}"] = I.igd_plus_to_front(Fu, self.ctx["ref"])
                    rec[f"hv_ratio_{U}"] = I.hv_ratio(Fu, self.ctx["ref"])
                    rec[f"front_found_{U}"] = I.exact_front_found(r, Fu, self.ctx["ref"])
            r, Fu, _ = first_distinct(rows, Fall, n_requests=2000)
            rec["igd_plus_sol2000"] = I.igd_plus_to_front(Fu, self.ctx["ref"])
        return rec


def cells():
    with open(MATRIX) as f:
        mx = yaml.safe_load(f)
    out = [(name, spec.get("source"), spec.get("W", 1), spec["K"], spec["beta"], c, "mode")
           for name, spec in mx["factors"].items() for c in mx["step_scale"]["c"]]
    return out + [("E0sim", "archive", 1, 5, 0.0, 1, "frozen")]


def check():
    """F0 reproduces the 4A closed-loop A1 runs seed by seed (identical random stream)."""
    with open(os.path.join(ROOT, "data", "benchmarks", "runs", "stage4a", "_preliminary", "closed_per_seed.csv")) as f:
        ref = [r for r in csv.DictReader(f) if r["rule"] == "mode" and r["c"] in ("1", "4")]
    bad = 0
    sims = {}
    for r in ref:
        if int(r["seed"]) > 3:
            continue
        key = (r["instance"], r["neutral"] == "True")
        sim = sims.setdefault(key, Simulator4B(S4A.PROTOS[key[0]], key[1]))
        got = sim.run("mode", int(r["c"]), int(r["seed"]))
        for k in ("entropy_last", "distinct_total", "duplicate_fraction", "igd_plus_500"):
            if r.get(k) not in (None, "") and not np.isclose(float(r[k]), float(got[k]), rtol=0, atol=1e-12):
                bad += 1
                print("MISMATCH", r["instance"], r["neutral"], r["c"], r["seed"], k, r[k], got[k])
    print("P0 check:", "OK" if not bad else f"{bad} mismatches", f"({len([r for r in ref if int(r['seed']) <= 3])} runs)")
    return bad == 0


def run_all(seeds=range(1, 11)):
    rows = []
    for inst, proto in S4A.PROTOS.items():
        for neutral in (True, False):
            sim = Simulator4B(proto, neutral)
            for name, source, W, K, beta, c, rule in cells():
                for s in seeds:
                    rows.append({"instance": inst, "neutral": neutral, "cell": name, "c": c, "seed": s,
                                 **sim.run(rule, c, s, source=source, W=W, K=K, beta=beta)})
            print(inst, "neutral" if neutral else "signal", "done", flush=True)
    S4A.write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    return rows


KEYS = ["entropy_last", "share_maxp_gt_0p8", "jsd_between_individuals", "tv_per_gen_first10", "tv_per_gen_mean",
        "share_entries_le_0p01_last", "elite_jaccard_consecutive", "elite_distinct", "pool_size_mean",
        "distinct_total", "duplicate_fraction", "front_mass_ratio_g10", "front_mass_ratio_last", "reached_500",
        "reached_1000", "igd_plus_500", "igd_plus_1000", "hv_ratio_500", "front_found_500", "front_found_1000",
        "igd_plus_sol2000"]


def summary():
    with open(os.path.join(OUT, "per_seed.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in KEYS:
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    S4A.write_csv(os.path.join(OUT, "summary.csv"), S4A.summarise(rows, KEYS, ["instance", "neutral", "cell", "c"]))


def main():
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1] if len(sys.argv) > 1 else "run"
    if part == "check":
        sys.exit(0 if check() else 1)
    if part == "run":
        run_all()
    if part in ("run", "summary"):
        summary()
    gate()


def gate():
    """Apply the frozen preliminary criteria (matrix `preliminary.gate`) to summary.csv."""
    with open(os.path.join(OUT, "summary.csv")) as f:
        sm = list(csv.DictReader(f))

    def get(inst, neutral, cell, c, key):
        for r in sm:
            if (r["instance"], r["neutral"], r["cell"], r["c"]) == (inst, str(neutral), cell, str(c)):
                v = r.get(key)
                return float(v) if v not in (None, "") else None
        raise KeyError((inst, neutral, cell, c))

    insts = list(S4A.PROTOS)
    out = []
    for name, _, _, _, _, c, rule in cells():
        if rule == "frozen":
            continue
        rec = {"cell": name, "c": c}
        rec["N"] = all(get(i, True, name, c, "entropy_last_median") >= 0.5
                       and get(i, True, name, c, "share_maxp_gt_0p8_median") < 0.25 for i in insts)
        rec["D"] = all(get(i, False, name, c, "reached_1000_sum") >= 9
                       and get(i, False, name, c, "duplicate_fraction_median") <= 0.25 for i in insts)
        q5 = [get(i, False, name, c, "igd_plus_500_median") <= 0.9 * get(i, False, "F0", 1, "igd_plus_500_median")
              for i in insts]
        q10 = [(get(i, False, name, c, "igd_plus_1000_median") or np.inf)
               <= get(i, False, "F0", 1, "igd_plus_1000_median") for i in insts]
        rec["Q"] = sum(q5) >= 2 and sum(q10) >= 2
        rec["L"] = sum(get(i, False, name, c, "front_mass_ratio_g10_median")
                       >= 1.25 * get(i, False, "F0", 1, "front_mass_ratio_g10_median") for i in insts) >= 2
        rec["GO"] = rec["N"] and rec["D"] and rec["Q"] and rec["L"]
        rec["igd500_by_instance"] = [round(get(i, False, name, c, "igd_plus_500_median"), 5) for i in insts]
        out.append(rec)
    S4A.write_csv(os.path.join(OUT, "gate.csv"), out)
    for r in out:
        print(r)
    return out


if __name__ == "__main__":
    main()
