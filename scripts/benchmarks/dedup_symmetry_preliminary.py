"""Symmetry test, preliminary (offline): E3 (c = 1, 4) and E0 with and without the X1 duplicate elimination.

    python scripts/benchmarks/dedup_symmetry_preliminary.py [check|run|summary|gate]

Closed-loop simulator of 4A/4B (rule A1, original target, no crossover). Duplicate elimination copies
benchmarks/dedup.py: a round = one call of the sampler (Nq*R samples from the current PMFs, the analogue of one
NSGA mating round); samples already evaluated (whole history) or repeated in the batch are rejected; at most
RETRY = 50 rounds per generation, generation 0 included; missing slots are filled with the last round's samples
(forced duplicates). Without dedup the code path and the random stream are those of 4B ('check').
Outputs in data/benchmarks/runs/dedup_symmetry/_preliminary/.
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
import stage4b_preliminary as S4B  # noqa: E402
from algorithms.pareto.diversity import crowding_distance  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "runs", "dedup_symmetry", "_preliminary")
MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "dedup_symmetry.yaml")
F, L, K = S4A.F, S4A.L, 5
RETRY = 50


class SimulatorDedup(S4B.Simulator4B):
    def run(self, rule="mode", c=1, seed=1, dedup=False, T=99, Nq=5, R=4):
        rng = np.random.default_rng(seed)
        q = S4A.qu(c)
        P = np.full((Nq, L, F), 1.0 / F)
        seq_rows, seq_F = [], []
        arch_G, arch_F = np.zeros((0, L), int), np.zeros((0, self.M))
        seen = set()
        st = {"rounds": 0, "candidates": 0, "rejected": 0, "forced": 0}
        tvs, fm10 = [], None

        def draw():
            return np.array([[rng.choice(F, p=P[k, l]) for l in range(L)] for _ in range(R) for k in range(Nq)])

        for gen in range(T + 1):
            if not dedup:
                S = draw()
            else:
                kept, batch, last, rounds = [], set(), None, 0
                n = Nq * R
                while len(kept) < n and rounds < RETRY:
                    last = draw()
                    rounds += 1
                    for s in last:
                        st["candidates"] += 1
                        key = tuple(int(x) for x in s)
                        if key in seen or key in batch:
                            st["rejected"] += 1
                            continue
                        kept.append(s.copy())
                        batch.add(key)
                        if len(kept) == n:
                            break
                forced = n - len(kept)
                kept.extend(last[i].copy() for i in range(forced))
                st["forced"] += forced
                st["rounds"] += rounds
                S = np.array(kept)
            iota = rng.random()
            Fb = np.empty((len(S), self.M))
            for i, s in enumerate(S):
                row = self.row_of[tuple(int(x) for x in s)]
                seq_rows.append(row)
                Fb[i] = rng.random(self.M) if self.neutral else self.ctx["Fmin"][row]
            seq_F.append(Fb)
            new = [i for i, s in enumerate(map(tuple, S)) if s not in seen and not seen.add(s)]
            arch_G, arch_F = S4B.front_of(np.vstack([arch_G, S[new]]), np.vstack([arch_F, Fb[new]]), self.M)
            if gen == 0:
                continue
            u = gen - 1
            cd = crowding_distance(arch_F, list(range(len(arch_F))))
            order = np.argsort(cd)[::-1]
            pool_G, pool_F = arch_G[order], arch_F[order]
            eta_u, mu = A.schedule(u, T, F, q)
            g01 = self.helper._normalize_objectives_01(pool_F)
            cons = self.helper._quantile_thresholds(g01)
            old = P.copy()
            sel = rng.random((Nq, L)) <= eta_u
            if rule != "frozen":
                for k in range(Nq):
                    cols = np.flatnonzero(sel[k])
                    if not cols.size:
                        continue
                    lam = self.helper._ref_dirs[self.helper._ind_to_dir[k]]
                    Ek = pool_G[self.helper.elite_indices(g01, cons, lam, K)]
                    P[k, cols] = S4A.apply_rule(rule, P[k, cols], A.histogram_rows(Ek, cols, F), iota * mu, rng)
            tvs.append(float(S4A.tv(P, old).mean()))
            if gen == 10:
                fm10 = self.front_mass(P)
        rows = np.asarray(seq_rows)
        req = len(rows)
        rec = {"entropy_last": S4A.hnorm(P), "share_maxp_gt_0p8": float(np.mean(P.max(-1) > 0.8)),
               "tv_per_gen_first10": float(np.mean(tvs[:10])),
               "requests_total": req, "distinct_total": int(len(np.unique(rows))),
               "duplicate_fraction": 1 - len(np.unique(rows)) / req,
               "sampling_rounds": st["rounds"] if dedup else (T + 1),
               "candidate_samples": st["candidates"] if dedup else req,
               "rejected_samples": st["rejected"], "forced_duplicates": st["forced"],
               "forced_share": st["forced"] / req,
               "resampling_cost": (st["candidates"] if dedup else req) / req}
        if not self.neutral:
            Fall = np.vstack(seq_F)
            rec["front_mass_ratio_g10"] = fm10 / self.uni
            for U in (500, 1000):
                r, Fu, ok = first_distinct(rows, Fall, n_distinct=U)
                rec[f"reached_{U}"] = int(ok)
                rec[f"requests_to_{U}"] = requests_to_reach(rows, U) or ""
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
    return [(n, "frozen" if s.get("frozen") else "mode", s.get("c", 1), s["dedup"]) for n, s in mx["cells"].items()]


def check():
    """Cells without dedup reproduce the 4B F0 / E0sim runs seed by seed."""
    with open(os.path.join(ROOT, "data", "benchmarks", "runs", "stage4b", "_preliminary", "per_seed.csv")) as f:
        ref = [r for r in csv.DictReader(f) if (r["cell"], r["c"]) in (("F0", "1"), ("F0", "4"), ("E0sim", "1"))
               and int(r["seed"]) <= 2]
    sims, bad = {}, 0
    for r in ref:
        key = (r["instance"], r["neutral"] == "True")
        sim = sims.setdefault(key, SimulatorDedup(S4A.PROTOS[key[0]], key[1]))
        got = sim.run("frozen" if r["cell"] == "E0sim" else "mode", int(r["c"]), int(r["seed"]))
        for k in ("entropy_last", "distinct_total", "duplicate_fraction", "igd_plus_500"):
            if r.get(k) not in (None, "") and not np.isclose(float(r[k]), float(got[k]), rtol=0, atol=1e-12):
                bad += 1
                print("MISMATCH", r["instance"], r["neutral"], r["cell"], r["c"], r["seed"], k, r[k], got[k])
    print("P0 check:", "OK" if not bad else f"{bad} mismatches", f"({len(ref)} runs)")
    return bad == 0


def run_all(seeds=range(1, 11)):
    rows = []
    for inst, proto in S4A.PROTOS.items():
        for neutral in (True, False):
            sim = SimulatorDedup(proto, neutral)
            for name, rule, c, dedup in cells():
                for s in seeds:
                    rows.append({"instance": inst, "neutral": neutral, "cell": name, "c": c, "seed": s,
                                 **sim.run(rule, c, s, dedup=dedup)})
            print(inst, "neutral" if neutral else "signal", "done", flush=True)
    S4A.write_csv(os.path.join(OUT, "per_seed.csv"), rows)


KEYS = ["entropy_last", "share_maxp_gt_0p8", "tv_per_gen_first10", "requests_total", "distinct_total",
        "duplicate_fraction", "sampling_rounds", "candidate_samples", "rejected_samples", "forced_duplicates",
        "forced_share", "resampling_cost", "front_mass_ratio_g10", "reached_500", "reached_1000", "requests_to_500",
        "requests_to_1000", "igd_plus_500", "igd_plus_1000", "hv_ratio_500", "hv_ratio_1000", "front_found_500",
        "front_found_1000", "igd_plus_sol2000"]


def summary():
    with open(os.path.join(OUT, "per_seed.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in KEYS:
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    S4A.write_csv(os.path.join(OUT, "summary.csv"), S4A.summarise(rows, KEYS, ["instance", "neutral", "cell"]))


def gate():
    with open(os.path.join(OUT, "summary.csv")) as f:
        sm = list(csv.DictReader(f))

    def get(inst, neutral, cell, key):
        for r in sm:
            if (r["instance"], r["neutral"], r["cell"]) == (inst, str(neutral), cell):
                v = r.get(key)
                return float(v) if v not in (None, "") else None
        raise KeyError((inst, neutral, cell))

    insts = list(S4A.PROTOS)
    out = []
    for name, rule, c, dedup in cells():
        rec = {"cell": name}
        rec["S_novelty"] = all((get(i, False, name, "reached_1000_sum") or 0) >= 9
                               and get(i, False, name, "forced_share_median") <= 0.05 for i in insts)
        rec["S_learning"] = (sum(get(i, False, name, "igd_plus_500_median")
                                 <= 0.9 * get(i, False, "E0D", "igd_plus_500_median") for i in insts) >= 2
                             and sum((get(i, False, name, "front_mass_ratio_g10_median") or 0) >= 1.25
                                     for i in insts) >= 2)
        rec["S_quality"] = sum(get(i, False, name, "igd_plus_500_median") <= get(i, False, "E3c1", "igd_plus_500_median")
                               and (get(i, False, name, "igd_plus_1000_median") or np.inf)
                               <= get(i, False, "E3c1", "igd_plus_1000_median") for i in insts) >= 2
        rec["neutral_fixation"] = [bool(get(i, True, name, "entropy_last_median") < 0.5
                                        or get(i, True, name, "share_maxp_gt_0p8_median") >= 0.25) for i in insts]
        rec["GO"] = name in ("E3c1D", "E3c4D") and rec["S_novelty"] and rec["S_learning"] and rec["S_quality"]
        out.append(rec)
        print(rec)
    S4A.write_csv(os.path.join(OUT, "gate.csv"), out)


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


if __name__ == "__main__":
    main()
