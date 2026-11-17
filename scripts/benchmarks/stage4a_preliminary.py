"""Stage 4A, preliminary tests (offline, no engine change): mode update vs full-histogram update.

    python scripts/benchmarks/stage4a_preliminary.py [math|synthetic|replay|closed|all]

Nothing here changes MOQNAS. The mode rule is the engine's own ``QPopulationNetwork._update`` (via
``benchmarks.pmf_audit.engine_step``); the distribution rule is p <- p + rho (q - p) with the step
calibrated to the same nominal displacement as the engine's bump:

    delta = iota * mu * max(q)               (engine bump of the winner, TV it would move)
    rho   = min(1, delta / TV(q, p))         (distribution update moves min(delta, TV(q, p)) in TV)

then the historical bounds [min_prob, max_prob] and renormalisation (``pmf_audit.convex_step``).

Parts (outputs in data/benchmarks/runs/stage4a/_preliminary/):
  math       expected one-step drift of each rule under neutral targets (K samples of p itself):
             sharpening gain d pi / d p of the mode rule at the uniform PMF, martingale property and
             heterozygosity decay of the distribution rule, fixed point under a persistent target.
  synthetic  open-loop replays of one quantum individual: neutral fresh targets, persistent random
             targets refreshed with probability r per generation, informative single-mode targets.
  replay     open-loop replays of the guiding pools recorded by real runs (E3 / neutral E3), both
             rules started from the uniform PMF with the same random stream.
  closed     closed-loop offline simulator of E3 without crossover (Nq=5, R=4, 99 updates, cumulative
             archive front, MOEADHelper top-K elites per direction, engine schedules) on the benchmark
             tables (lookup only, no training) and on neutral i.i.d. U(0,1) objectives. Validated by
             reproducing the X2 neutral fixation pattern of the mode rule before it is used.
Seeds 1-10 of this simulator are independent of benchmark seeds; reserved data are never read.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmarks"))

from algorithms.pareto.diversity import crowding_distance  # noqa: E402
from algorithms.pareto.dominance import fast_nondominated_sort  # noqa: E402
from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.budget import first_distinct  # noqa: E402

OUT = os.path.join(ROOT, "data", "benchmarks", "runs", "stage4a", "_preliminary")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs")
F, L, K = 5, 6, 5
MAXP, MINP = 0.9, 0.01 / 5
PROTOS = {"T-2b": "tss_c10_acc_edgegpu", "T-3": "tss_c10_acc_flops_edgegpu",
          "T-4": "tss_c10_acc_flops_edgegpu_pixel3"}
C_LIST = (1, 4, 8)


def qu(c=1.0, eta=None):
    out = {"quantum_rate_schedule": "cosine", "max_update_schedule": "cosine",
           "quantum_rate_schedule_params": {"start": 0.25, "end": 0.1},
           "max_update_schedule_params": {"start": float(c), "end": 0.8 * float(c)}}
    if eta is not None:
        out["quantum_rate_schedule_params"] = {"start": eta, "end": eta}
    return out


def tv(a, b):
    return 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum(-1)


def dist_step(P_rows, Q_rows, delta):
    """Full-histogram update with the nominal displacement of the mode rule."""
    d = np.maximum(tv(Q_rows, P_rows), 1e-12)
    rho = np.minimum(1.0, np.asarray(delta, float) / d)
    return A.convex_step(P_rows, Q_rows, rho, MAXP, MINP)


def apply_rule(rule, P_rows, Q_rows, iota_mu, rng):
    if rule == "mode":
        return A.engine_step(P_rows, Q_rows, iota_mu, rng, MAXP, MINP)[0]
    if rule == "dist":
        return dist_step(P_rows, Q_rows, iota_mu * np.maximum(Q_rows.max(1), 1e-8))
    raise ValueError(rule)


def hnorm(P):
    return float((A.entropy_rows(P) / np.log(P.shape[-1])).mean())


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ math --


def part_math(rng=np.random.default_rng(0), n=200_000):
    """Monte Carlo of the exact one-step expectations (no approximation in the rules)."""
    out = {}
    # 1) mode rule: probability that category a wins (argmax of a K-sample histogram, random ties)
    eps = 0.02
    for name, p in (("uniform", np.full(F, 0.2)), ("tilted", np.array([0.2 + eps] + [0.2 - eps / 4] * 4))):
        S = rng.choice(F, size=(n, K), p=p)
        H = np.stack([np.bincount(s, minlength=F) for s in S]) / K
        w = np.argmax(H + rng.uniform(0, 1e-6, size=H.shape), axis=1)
        out[f"pi_win_{name}"] = np.bincount(w, minlength=F) / n
        out[f"E_q_{name}"] = H.mean(0)
        out[f"E_qmax_{name}"] = float(H.max(1).mean())
        out[f"E_tv_q_p_{name}"] = float(tv(H, p).mean())
    out["mode_gain_dpi_dp"] = float((out["pi_win_tilted"][0] - 0.2) / eps)
    out["hist_gain_dEq_dp"] = float((out["E_q_tilted"][0] - 0.2) / eps)
    # 2) expected one-step change of p_a (a = tilted category) under both rules, delta = 0.05
    for rule in ("mode", "dist"):
        p = np.array([0.2 + eps] + [0.2 - eps / 4] * 4)
        P = np.tile(p, (n, 1))
        S = rng.choice(F, size=(n, K), p=p)
        Q = np.stack([np.bincount(s, minlength=F) for s in S]) / K
        P1 = apply_rule(rule, P, Q, 0.05 / 1.0, rng) if rule == "mode" else dist_step(P, Q, 0.05 * Q.max(1))
        out[f"{rule}_E_dp_tilted"] = float((P1[:, 0] - p[0]).mean())
        out[f"{rule}_E_tv_step"] = float(tv(P1, P).mean())
        out[f"{rule}_E_dH_step"] = float((1 - (P1 ** 2).sum(1)).mean() - (1 - (p ** 2).sum()))
    # 3) persistent target: entropy of the fixed point of the distribution rule = histogram of K elites
    S = rng.choice(F, size=(n, K))
    Q = np.stack([np.bincount(s, minlength=F) for s in S]) / K
    Qc = np.clip(Q, MINP, MAXP)
    Qc /= Qc.sum(1, keepdims=True)
    out["persistent_fixed_point_entropy_norm"] = hnorm(Qc)
    out["persistent_fixed_point_share_maxp_gt_0p8"] = float(np.mean(Qc.max(1) > 0.8))
    out["persistent_mode_fixed_point_entropy_norm"] = hnorm(A.mode_pmf(np.zeros((1, 1), int), F)[0:1])
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}


# ------------------------------------------------------------- synthetic --


def one_individual(target, rule, c, seed, T=99, r=0.1):
    """Open-loop replay of one quantum individual (L genes) with the engine schedules."""
    rng = np.random.default_rng(seed)
    q = qu(c)
    P = np.full((L, F), 1.0 / F)
    E = rng.integers(0, F, size=(K, L))
    pat = rng.integers(0, F, size=L)
    tvs, hit = [], -1
    for u in range(T):
        eta, mu = A.schedule(u, T, F, q)
        iota = rng.random()
        if target == "neutral_fresh":
            E = A.elite_gen_neutral(K)(P, rng)
        elif target == "neutral_persistent":       # archive-like: the elite set is refreshed slowly
            for k in range(K):
                if rng.random() < r:
                    E[k] = [rng.choice(F, p=P[l]) for l in range(L)]
        elif target == "informative":
            E = A.elite_gen_single(pat, noise=0.3, K=K)(P, rng)
        cols = np.flatnonzero(rng.random(L) <= eta)
        if cols.size:
            Q = A.histogram_rows(E, cols, F)
            old = P[cols].copy()
            P[cols] = apply_rule(rule, P[cols], Q, iota * mu, rng)
            tvs.append(float(tv(P[cols], old).sum() / L))
        else:
            tvs.append(0.0)
        if target == "informative" and hit < 0 and P[np.arange(L), pat].mean() >= 0.5:
            hit = u + 1
    rec = {"entropy_last": hnorm(P), "share_maxp_gt_0p8": float(np.mean(P.max(1) > 0.8)),
           "tv_per_gen_mean": float(np.mean(tvs)), "tv_per_gen_first10": float(np.mean(tvs[:10]))}
    if target == "informative":
        rec["p_target_last"] = float(P[np.arange(L), pat].mean())
        rec["gen_p_target_ge_0p5"] = hit
    return rec


def part_synthetic(seeds=range(1, 201)):
    rows = []
    for target in ("neutral_fresh", "neutral_persistent", "informative"):
        for rule in ("mode", "dist"):
            for c in C_LIST:
                for s in seeds:
                    rows.append({"target": target, "rule": rule, "c": c, "seed": s,
                                 **one_individual(target, rule, c, s)})
    return rows


# ---------------------------------------------------------------- replay --


def part_replay():
    """Replay the recorded guiding pools of real runs (E3 and neutral E3, stage 2), both rules."""
    rows = []
    for inst, proto in PROTOS.items():
        for vdir, neutral in (("moqnas_topk_directed_noxover", False),
                              ("moqnas_topk_directed_noxover__neutral", True)):
            for seed in range(1, 11):
                run = A.load_run(os.path.join(RUNS, "stage2", proto, vdir, f"seed_{seed:03d}"))
                h = A.helper_for(run)
                el = {g: A.direction_elites(run, h, g) for g in run.gens}
                for rule in ("mode", "dist"):
                    for c in C_LIST:
                        rng = np.random.default_rng(seed)
                        q = qu(c)
                        P = np.full((5, L, F), 1.0 / F)
                        T = len(run.gens)
                        tvs = []
                        for u, g in enumerate(run.gens):
                            eta, mu = A.schedule(u, T, F, q)
                            iota = rng.random()
                            old = P.copy()
                            for i in range(5):
                                cols = np.flatnonzero(rng.random(L) <= eta)
                                if cols.size:
                                    Q = A.histogram_rows(el[g][i], cols, F)
                                    P[i, cols] = apply_rule(rule, P[i, cols], Q, iota * mu, rng)
                            tvs.append(float(tv(P, old).mean()))
                        rows.append({"instance": inst, "neutral": neutral, "seed": seed, "rule": rule, "c": c,
                                     "entropy_last": hnorm(P),
                                     "share_maxp_gt_0p8": float(np.mean(P.max(-1) > 0.8)),
                                     "tv_per_gen_mean": float(np.mean(tvs)),
                                     "tv_per_gen_first10": float(np.mean(tvs[:10]))})
    return rows


# ---------------------------------------------------------------- closed --


class Simulator:
    """Closed-loop offline model of E3 without crossover (benchmark mode, lookup only)."""

    def __init__(self, proto, neutral):
        from pmf_historical_audit import protocol_context
        self.ctx = protocol_context(proto)
        self.neutral = neutral
        self.M = self.ctx["M"]
        G = self.ctx["G"]
        self.row_of = {tuple(int(x) for x in g): i for i, g in enumerate(G)}
        run = A.load_run(os.path.join(RUNS, "stage2", proto, "moqnas_topk_directed_noxover", "seed_001"))
        self.helper = A.helper_for(run)
        self.helper.objective_sense = ["min"] * self.M      # objectives are passed in min-form
        self.front_G = {tuple(int(x) for x in g) for g in self.ctx["front_G"]}
        self.uni = len(self.front_G) / F ** L

    def run(self, rule, c, seed, T=99, Nq=5, R=4, eta=None):
        rng = np.random.default_rng(seed)
        q = qu(c, eta)
        P = np.full((Nq, L, F), 1.0 / F)
        seq_rows, seq_F = [], []
        arch_G, arch_F = np.zeros((0, L), int), np.zeros((0, self.M))
        seen = set()
        tvs, fm10 = [], None
        for gen in range(T + 1):
            S = np.array([[rng.choice(F, p=P[k, l]) for l in range(L)] for _ in range(R) for k in range(Nq)])
            iota = rng.random()
            Fb = np.empty((len(S), self.M))
            for i, s in enumerate(S):
                row = self.row_of[tuple(int(x) for x in s)]
                seq_rows.append(row)
                Fb[i] = rng.random(self.M) if self.neutral else self.ctx["Fmin"][row]
            seq_F.append(Fb)
            # archive: cumulative front of evaluated genotypes, oldest member per genotype
            new = [i for i, s in enumerate(map(tuple, S)) if s not in seen and not seen.add(s)]
            arch_G = np.vstack([arch_G, S[new]])
            arch_F = np.vstack([arch_F, Fb[new]])
            front = fast_nondominated_sort(arch_F, ["min"] * self.M)[0]
            arch_G, arch_F = arch_G[front], arch_F[front]
            if gen == 0:
                continue                               # no update after generation 0 (engine)
            u = gen - 1
            cd = crowding_distance(arch_F, list(range(len(arch_F))))
            order = np.argsort(cd)[::-1]
            pool_G, pool_F = arch_G[order], arch_F[order]
            eta_u, mu = A.schedule(u, T, F, q)
            g01 = self.helper._normalize_objectives_01(pool_F)
            cons = self.helper._quantile_thresholds(g01)
            old = P.copy()
            sel = rng.random((Nq, L)) <= eta_u
            for k in range(Nq):
                cols = np.flatnonzero(sel[k])
                if not cols.size:
                    continue
                lam = self.helper._ref_dirs[self.helper._ind_to_dir[k]]
                Ek = pool_G[self.helper.elite_indices(g01, cons, lam, K)]
                Q = A.histogram_rows(Ek, cols, F)
                P[k, cols] = apply_rule(rule, P[k, cols], Q, iota * mu, rng)
            tvs.append(float(tv(P, old).mean()))
            if gen == 10:
                fm10 = self.front_mass(P)
        rows = np.asarray(seq_rows)
        rec = {"entropy_last": hnorm(P), "share_maxp_gt_0p8": float(np.mean(P.max(-1) > 0.8)),
               "tv_per_gen_mean": float(np.mean(tvs)), "tv_per_gen_first10": float(np.mean(tvs[:10])),
               "share_entries_le_0p01_last": float(np.mean(P <= 0.01)),
               "collision_prob_last": float(np.mean(np.prod((P ** 2).sum(-1), axis=-1))),
               "distinct_total": int(len(np.unique(rows))),
               "duplicate_fraction": 1 - len(np.unique(rows)) / len(rows)}
        if not self.neutral:
            Fall = np.vstack(seq_F)
            rec["front_mass_ratio_g10"] = fm10 / self.uni
            rec["front_mass_ratio_last"] = self.front_mass(P) / self.uni
            for U in (500, 1000):
                r, Fb, ok = first_distinct(rows, Fall, n_distinct=U)
                rec[f"reached_{U}"] = int(ok)
                if ok:
                    rec[f"igd_plus_{U}"] = I.igd_plus_to_front(Fb, self.ctx["ref"])
                    rec[f"front_found_{U}"] = I.exact_front_found(r, Fb, self.ctx["ref"])
            r, Fb, _ = first_distinct(rows, Fall, n_requests=2000)
            rec["igd_plus_sol2000"] = I.igd_plus_to_front(Fb, self.ctx["ref"])
        return rec

    def front_mass(self, P):
        G = np.array(sorted(self.front_G))
        return float(np.mean([A.set_mass(P[k], G) for k in range(P.shape[0])]))


def part_closed(seeds=range(1, 11)):
    rows = []
    for inst, proto in PROTOS.items():
        for neutral in (True, False):
            sim = Simulator(proto, neutral)
            for rule in ("mode", "dist"):
                for c in C_LIST:
                    for s in seeds:
                        rows.append({"instance": inst, "neutral": neutral, "rule": rule, "c": c, "seed": s,
                                     **sim.run(rule, c, s)})
                print(inst, "neutral" if neutral else "signal", rule, "done", flush=True)
    return rows


def summarise(rows, keys, group):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    for gk, sub in groups.items():
        rec = dict(zip(group, gk))
        rec["n"] = len(sub)
        for k in keys:
            v = [r[k] for r in sub if r.get(k) not in (None, "") and not (isinstance(r[k], float) and np.isnan(r[k]))]
            if v:
                rec[f"{k}_median"] = float(np.median(v))
                if k.startswith("reached_") or k.startswith("gen_"):
                    rec[f"{k}_n"] = len(v)
                    rec[f"{k}_sum"] = float(np.sum(np.asarray(v) > 0)) if k.startswith("gen_") else float(np.sum(v))
        out.append(rec)
    return out


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    if part in ("math", "all"):
        with open(os.path.join(OUT, "math.json"), "w") as f:
            json.dump(part_math(), f, indent=1)
    if part in ("synthetic", "all"):
        rows = part_synthetic()
        write_csv(os.path.join(OUT, "synthetic_per_seed.csv"), rows)
        write_csv(os.path.join(OUT, "synthetic_summary.csv"),
                  summarise(rows, ["entropy_last", "share_maxp_gt_0p8", "tv_per_gen_mean", "tv_per_gen_first10",
                                   "p_target_last", "gen_p_target_ge_0p5"], ["target", "rule", "c"]))
    if part in ("replay", "all"):
        rows = part_replay()
        write_csv(os.path.join(OUT, "replay_per_seed.csv"), rows)
        write_csv(os.path.join(OUT, "replay_summary.csv"),
                  summarise(rows, ["entropy_last", "share_maxp_gt_0p8", "tv_per_gen_mean", "tv_per_gen_first10"],
                            ["instance", "neutral", "rule", "c"]))
    if part in ("closed", "all"):
        rows = part_closed()
        write_csv(os.path.join(OUT, "closed_per_seed.csv"), rows)
        write_csv(os.path.join(OUT, "closed_summary.csv"),
                  summarise(rows, ["entropy_last", "share_maxp_gt_0p8", "tv_per_gen_mean", "tv_per_gen_first10",
                                   "share_entries_le_0p01_last", "collision_prob_last", "distinct_total", "duplicate_fraction", "front_mass_ratio_g10",
                                   "front_mass_ratio_last", "reached_500", "reached_1000", "igd_plus_500",
                                   "igd_plus_1000", "front_found_500", "igd_plus_sol2000"],
                            ["instance", "neutral", "rule", "c"]))


if __name__ == "__main__":
    main()
