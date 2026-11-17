"""PMF learning audit: read-only analyses of saved runs and controlled offline tests.

    python scripts/benchmarks/pmf_historical_audit.py native    <native data root>
    python scripts/benchmarks/pmf_historical_audit.py landscape
    python scripts/benchmarks/pmf_historical_audit.py bench
    python scripts/benchmarks/pmf_historical_audit.py synthetic
    python scripts/benchmarks/pmf_historical_audit.py replay
    python scripts/benchmarks/pmf_historical_audit.py contrasts
        [--out data/benchmarks/reports/pmf_historical_audit]

- ``native``: inventory of every historical run directory (configuration from
  ``log_params_evolution.txt``, contents of ``data_QNAS.pkl``) and, where the
  PMFs exist, their temporal dynamics and the positional/effective
  (NoOp-stripped) structure of the saved guiding population.
- ``landscape``: structure of the exact Pareto front of each TSS instance
  (marginals, dependence between edges against a permutation null, pattern
  enrichment, mass that product or mixture PMFs can put on the front).
- ``bench``: stage 2/3 benchmark runs: PMF dynamics, mass of the exact front
  under the learned PMFs, replay check of the update targets, consensus and
  information discarded by ``argmax``, pattern frequency in evaluated
  children against the product expectation, distance of children to the
  archive.
- ``synthetic``: open-loop replay of synthetic guiding sets (single mode,
  incompatible modes, dependent genes, independent genes, neutral) and a
  closed-loop toy problem with a known dependency; engine rule vs the
  manuscript's convex rule vs frozen.
- ``replay``: real guiding sequences (recomputed from saved archives) replayed
  through the engine rule and the convex rule from a uniform PMF.

Nothing is trained, searched again or written outside ``--out``; historical
directories are opened read-only. Seeds of every random test are fixed.
"""
import argparse
import ast
import csv
import glob
import json
import os
import pickle
import re
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks import pmf_audit as A  # noqa: E402
from benchmarks.diagnostics import holm, mean_pairwise_jsd  # noqa: E402
from benchmarks.pareto_tools import to_min  # noqa: E402
from benchmarks.spaces import get_space  # noqa: E402
from benchmarks.table import BenchmarkTable  # noqa: E402

DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "benchmarks", "reports", "pmf_historical_audit")
RUNS = os.path.join(PROJECT_ROOT, "data", "benchmarks", "runs")
PROTOCOLS = ("tss_c10_acc_edgegpu", "tss_c10_acc_flops_edgegpu", "tss_c10_acc_flops_edgegpu_pixel3")
CODES = {"moqnas_frozen_noxover": "E0", "moqnas_globalk_noxover": "E1", "moqnas_topk_orig_noxover": "E2",
         "moqnas_topk_directed_noxover": "E3", "moqnas_frozen_xover": "E4", "moqnas_topk_orig_xover": "E5",
         "moqnas_topk_directed_xover": "E6"}
CHECK_GENS = (1, 10, 25, 50, 75, 99)


def code_of(variant):
    neutral = variant.endswith("__neutral")
    base = variant.replace("__neutral", "")
    geo = ""
    for g in ("_g1", "_g2"):
        if base.endswith(g):
            base, geo = base[: -len(g)], "-" + g[1:].upper()
    return CODES.get(base, base) + geo + ("n" if neutral else "")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{d}f}"


def md_table(rows, cols, d=3):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c), d) if not isinstance(r.get(c), str) else r.get(c) for c in cols) + " |")
    return out


def med(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.median(v)) if v else float("nan")


# ================================================================ native ===

CFG_KEYS = ("elite_mode", "k_elites", "en_pop_crossover", "pop_crossover_method", "pop_crossover_rate",
            "crossover_frequency", "mo_crossover_strategy", "num_quantum_ind", "repetition", "max_generations",
            "max_num_nodes", "update_quantum_gen", "update_quantum_rate", "enforce_noop_in_update",
            "noop_max_prob", "truncate_after_noop", "min_active_len", "dataset", "num_objectives", "objectives",
            "seed", "moead_q_low", "topP_mult", "ref_dir_method", "intensity_min", "intensity_max",
            "quantum_rate_schedule", "max_update_schedule", "replace_method", "save_data_freq")


def read_native_config(path):
    text = open(path, errors="replace").read()
    cfg = {}
    for k in ("fn_list", "initial_probs"):
        m = re.search(rf"^\s*{k}:\s*(\[.*?\])\s*$", text, re.M)
        try:
            cfg[k] = ast.literal_eval(m.group(1)) if m else None
        except (ValueError, SyntaxError):
            cfg[k] = None
    for k in CFG_KEYS:
        m = re.search(rf"^\s*{k}:\s*(.+?)\s*$", text, re.M)
        cfg[k] = m.group(1) if m else ""
    return cfg


def family_of(rel):
    parts = rel.split(os.sep)
    if parts[0] == "medmnist":
        return "/".join(parts[:2])
    if parts[0] in ("moqnas", "qnas", "ga", "nsga"):
        return "/".join(parts[:2])
    return parts[0]


def pmf_dynamics(Ps, P0):
    """Temporal statistics of a sequence of (Nq, L, F) PMFs."""
    F = Ps[0].shape[-1]
    H = [float((A.entropy_rows(P) / np.log(F)).mean()) for P in Ps]
    last = Ps[-1]
    Hl = A.entropy_rows(last) / np.log(F)
    am = np.stack([P.argmax(-1) for P in Ps])                         # (T, Nq, L)
    flips = (np.diff(am, axis=0) != 0).sum(axis=0)
    mid = am[len(am) // 2]
    changed = [int(not np.allclose(a, b, atol=1e-12)) for a, b in zip(Ps, Ps[1:])]
    rows_changed = [float(np.mean(np.abs(a - b).max(-1) > 1e-12)) for a, b in zip(Ps, Ps[1:])]
    maxp = last.max(-1)
    return {
        "entropy_first": H[0], "entropy_last": H[-1],
        "entropy_gene_min_last": float(Hl.min()), "entropy_gene_p10_last": float(np.quantile(Hl, 0.1)),
        "maxp_max_last": float(maxp.max()), "maxp_mean_last": float(maxp.mean()),
        "share_rows_maxp_gt_0p5_last": float(np.mean(maxp > 0.5)),
        "share_rows_maxp_gt_0p8_last": float(np.mean(maxp > 0.8)),
        "tv_from_initial_last": float(0.5 * np.abs(last - P0).sum(-1).mean()),
        "argmax_flips_per_row": float(flips.mean()),
        "share_rows_argmax_stable_mid_to_last": float(np.mean(mid == am[-1])),
        "jsd_between_individuals_last": mean_pairwise_jsd(last) if last.shape[0] > 1 else float("nan"),
        "share_transitions_changed": float(np.mean(changed)) if changed else float("nan"),
        "rows_changed_per_transition": float(np.mean(rows_changed)) if rows_changed else float("nan"),
    }


def pool_structure(pool, F, noop):
    """Positional vs effective (NoOp-stripped) structure of a saved guiding population."""
    pool = np.asarray(pool, dtype=int)
    if pool.ndim != 2 or not len(pool):
        return {}
    pos_H = float(np.mean([A.entropy_rows(np.bincount(pool[:, l], minlength=F)[None] / len(pool))[0]
                           for l in range(pool.shape[1])]) / np.log(F))
    out = {"pool_size": int(len(pool)), "pool_distinct_positional": int(len(np.unique(pool, axis=0))),
           "pool_positional_entropy": pos_H}
    if noop is None:
        return out
    eff = [A.strip_noop(g, noop) for g in pool]
    Lmax = max(len(e) for e in eff) if eff else 0
    out["pool_distinct_effective"] = len(set(eff))
    out["pool_share_positional_duplicates_of_effective"] = 1 - len(set(eff)) / max(1, len(set(map(tuple, pool))))
    out["pool_noop_share"] = float(np.mean(pool == noop))
    out["pool_effective_len_mean"] = float(np.mean([len(e) for e in eff]))
    if Lmax:
        pad = np.full((len(eff), Lmax), F, dtype=int)                     # F = "absent" symbol
        for i, e in enumerate(eff):
            pad[i, :len(e)] = e
        Hs = []
        for l in range(Lmax):
            c = np.bincount(pad[:, l], minlength=F + 1)
            Hs.append(A.entropy_rows(c[None] / c.sum())[0] / np.log(F + 1))
        nonnoop = pool[pool != noop]
        out["pool_effective_entropy"] = float(np.mean(Hs))
        out["pool_positional_entropy_with_absent"] = pos_H * np.log(F) / np.log(F + 1)
        # how much the operator at an effective index moves across positions
        shift = []
        for e, g in zip(eff, pool):
            idx = [i for i, x in enumerate(g) if int(x) != noop]
            shift.append(np.mean([p - k for k, p in enumerate(idx)]) if idx else 0.0)
        out["pool_mean_position_shift"] = float(np.mean(shift))
        out["pool_nonnoop_ops"] = int(nonnoop.size)
    return out


def cmd_native(args):
    root = os.path.abspath(args.root)
    dirs = sorted({os.path.dirname(p) for pat in ("data_QNAS.pkl", "log_params_evolution.txt", "pareto_history.pkl")
                   for p in glob.glob(os.path.join(root, "**", pat), recursive=True)})
    rows = []
    for d in dirs:
        rel = os.path.relpath(d, root)
        r = {"run": rel, "family": family_of(rel)}
        r["has_data_qnas"] = os.path.exists(os.path.join(d, "data_QNAS.pkl"))
        r["has_log_params"] = os.path.exists(os.path.join(d, "log_params_evolution.txt"))
        r["has_pareto_history"] = os.path.exists(os.path.join(d, "pareto_history.pkl"))
        r["has_unique_networks"] = os.path.exists(os.path.join(d, "unique_networks.pkl"))
        r["has_log_qnas"] = os.path.exists(os.path.join(d, "log_QNAS.txt"))
        cfg = read_native_config(os.path.join(d, "log_params_evolution.txt")) if r["has_log_params"] else {}
        for k in CFG_KEYS:
            r[k] = cfg.get(k, "")
        fns = cfg.get("fn_list") or []
        r["num_functions"] = len(fns)
        noop = fns.index("no_op") if "no_op" in fns else None
        ip = cfg.get("initial_probs")
        r["initial_noop_prob"] = (ip[noop] if (ip and noop is not None and len(ip) == len(fns)) else "")
        r["initial_pmf_uniform"] = bool(ip and np.allclose(ip, 1 / len(ip))) if ip else (not ip and bool(fns))
        r["status"] = "no_pmf_file"
        if r["has_data_qnas"]:
            try:
                with open(os.path.join(d, "data_QNAS.pkl"), "rb") as f:
                    data = pickle.load(f)
            except Exception as e:                                             # noqa: BLE001
                r["status"] = f"unreadable: {type(e).__name__}"
                rows.append(r)
                continue
            gens = sorted(k for k in data if isinstance(k, (int, np.integer)))
            r["generations_recorded"] = len(gens)
            r["first_gen"], r["last_gen"] = (int(gens[0]), int(gens[-1])) if gens else ("", "")
            try:
                mg = int(float(cfg.get("max_generations") or 0))
            except ValueError:
                mg = 0
            r["reached_max_generations"] = bool(gens and mg and gens[-1] >= mg)
            have = [g for g in gens if data[g].get("net_probs") is not None]
            r["generations_with_pmf"] = len(have)
            r["has_net_pop"] = bool(gens and data[gens[-1]].get("net_pop") is not None)
            r["has_fitnesses"] = bool(gens and data[gens[-1]].get("fitnesses") is not None)
            if len(have) >= 2:
                Ps = [np.asarray(data[g]["net_probs"], dtype=float) for g in have]
                Fn = Ps[0].shape[-1]
                P0 = (np.tile(np.asarray(ip, float), Ps[0].shape[:2] + (1,)) if ip and len(ip) == Fn
                      else np.full_like(Ps[0], 1.0 / Fn))
                r["num_quantum_ind_saved"], r["genes"] = Ps[0].shape[0], Ps[0].shape[1]
                r.update(pmf_dynamics([P0] + Ps, P0))
                r["status"] = "pmf_history"
                if r["has_net_pop"]:
                    r.update(pool_structure(data[have[-1]]["net_pop"], Fn, noop))
            elif len(have) == 1:
                r["status"] = "single_pmf_snapshot"
            else:
                r["status"] = "no_pmf_in_file"
            del data
        rows.append(r)
        print(f"{r['status']:>28}  {rel}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "native_inventory.csv"), rows)

    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    lines = ["# Inventario y dinámica de PMF en experimentos nativos", "",
             f"Raíz: `{root}` (solo lectura). {len(rows)} directorios de ejecución; "
             f"{sum(r['status'] == 'pmf_history' for r in rows)} con historia temporal de PMF.", "",
             "| familia | n | con historia PMF | ilegibles | dataset | elite | cruce | Nq | R | gens | τu | L | F | "
             "p0(NoOp) | H inicial | H final | H gen mín | filas maxp>0.5 | cambios argmax/fila | estable mitad→final | "
             "JSD entre individuos | TV desde inicio |", "|" + "---|" * 22]
    for f_, rs in sorted(fam.items()):
        ok = [r for r in rs if r["status"] == "pmf_history"]
        bad = sum(r["status"].startswith("unreadable") for r in rs)

        def mode(k):
            v = [str(r.get(k, "")) for r in rs if str(r.get(k, ""))]
            return max(set(v), key=v.count) if v else "—"
        lines.append("| " + " | ".join([f_, str(len(rs)), str(len(ok)), str(bad), mode("dataset"), mode("elite_mode"),
                                        mode("en_pop_crossover"), mode("num_quantum_ind"), mode("repetition"),
                                        mode("max_generations"), mode("update_quantum_gen"), mode("genes"),
                                        mode("num_functions"), fmt(med(ok, "initial_noop_prob") if ok and all(isinstance(r.get("initial_noop_prob"), float) for r in ok) else float("nan")),
                                        fmt(med(ok, "entropy_first")), fmt(med(ok, "entropy_last")),
                                        fmt(med(ok, "entropy_gene_min_last")), fmt(med(ok, "share_rows_maxp_gt_0p5_last")),
                                        fmt(med(ok, "argmax_flips_per_row"), 2), fmt(med(ok, "share_rows_argmax_stable_mid_to_last")),
                                        fmt(med(ok, "jsd_between_individuals_last")), fmt(med(ok, "tv_from_initial_last"))]) + " |")
    lines += ["", "## Estructura posicional frente a efectiva del conjunto guía final (NoOp eliminado)", "",
              "| familia | n | tamaño | distintos posicionales | distintos efectivos | duplicados posicionales | "
              "NoOp | long. efectiva | H posicional | H efectiva | desplazamiento medio |", "|" + "---|" * 11]
    for f_, rs in sorted(fam.items()):
        ok = [r for r in rs if r.get("pool_distinct_effective") is not None and r["status"] == "pmf_history"]
        if not ok:
            continue
        lines.append("| " + " | ".join([f_, str(len(ok))] + [fmt(med(ok, k), 2) for k in (
            "pool_size", "pool_distinct_positional", "pool_distinct_effective",
            "pool_share_positional_duplicates_of_effective", "pool_noop_share", "pool_effective_len_mean",
            "pool_positional_entropy_with_absent", "pool_effective_entropy", "pool_mean_position_shift")]) + " |")
    lines += ["", "## No utilizables", ""]
    for r in rows:
        if r["status"] != "pmf_history":
            lines.append(f"- `{r['run']}`: {r['status']}")
    with open(os.path.join(args.out, "native_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


# ============================================================ landscape ===

def protocol_context(proto, table=None, space=None, Gall=None):
    with open(os.path.join(PROJECT_ROOT, "benchmark_configs", "protocols", f"{proto}.yaml")) as f:
        import yaml
        pc = yaml.safe_load(f)
    table = table or BenchmarkTable.load(os.path.join(PROJECT_ROOT, pc["table"]))
    space = space or get_space(pc["space"])
    ref = I.load_reference(os.path.join(PROJECT_ROOT, "data", "benchmarks", "references", f"{proto}.json"), table)
    cols, senses = ref["objective_columns"], ref["senses"]
    Fmin = to_min(np.column_stack([table.column(c) for c in cols]), senses)
    ideal, nadir = np.asarray(ref["ideal"]), np.asarray(ref["nadir"])
    g_all = 1 - (Fmin - ideal) / np.where(nadir > ideal, nadir - ideal, 1.0)
    Gall = A.row_genotypes(table, space) if Gall is None else Gall
    front_rows = np.asarray(ref["rows"], dtype=int)
    return {"proto": proto, "table": table, "space": space, "ref": ref, "Fmin": Fmin, "g": g_all,
            "G": Gall, "front_rows": front_rows, "front_G": Gall[front_rows], "F": len(space.alphabet),
            "L": space.num_genes, "M": len(senses)}


def top_rows(ctx, lam, share=0.005):
    n = max(1, int(round(share * len(ctx["G"]))))
    return np.argsort(-(ctx["g"] @ np.asarray(lam, dtype=float)), kind="stable")[:n]


def front_patterns(ctx, min_support=0.05, seed=0):
    """Pair patterns (l1, o1, l2, o2) of the exact front: enrichment vs the table and dependence."""
    from scipy.stats import binomtest
    G, F, L = ctx["front_G"], ctx["F"], ctx["L"]
    n = len(G)
    Mg = A.marginals(G, F)
    pats = []
    for l1, l2 in combinations(range(L), 2):
        for o1 in range(F):
            for o2 in range(F):
                c = int(np.sum((G[:, l1] == o1) & (G[:, l2] == o2)))
                if c < max(3, min_support * n):
                    continue
                p_ind = Mg[l1, o1] * Mg[l2, o2]
                pats.append({"l1": l1, "o1": o1, "l2": l2, "o2": o2, "count": c, "support": c / n,
                             "enrichment_vs_table": (c / n) * F * F, "lift_vs_independent": (c / n) / p_ind,
                             "p_dep": binomtest(c, n, p_ind, alternative="greater").pvalue})
    for p, adj in zip(pats, holm([p["p_dep"] for p in pats])):
        p["p_dep_holm"] = adj
    return pats


def cmd_landscape(args):
    os.makedirs(args.out, exist_ok=True)
    rows, pat_rows, lines = [], [], ["# Estructura del frente exacto (CIFAR-10)", ""]
    shared = {}
    for proto in (args.protocols.split(",") if args.protocols else PROTOCOLS):
        ctx = protocol_context(proto) if not proto.startswith("tss") else \
            protocol_context(proto, shared.get("table"), shared.get("space"), shared.get("G"))
        if proto.startswith("tss"):
            shared.update(table=ctx["table"], space=ctx["space"], G=ctx["G"])
        G, F, L, M = ctx["front_G"], ctx["F"], ctx["L"], ctx["M"]
        n = len(G)
        obs, null, p = A.mi_null(G, F, n_perm=args.perm, seed=0)
        iu = np.triu_indices(L, 1)
        padj = holm(p[iu].tolist())
        tc = A.total_correlation(G, F)
        rng = np.random.default_rng(1)
        tc_null = np.mean([A.total_correlation(np.column_stack([rng.permutation(G[:, l]) for l in range(L)]), F)
                           for _ in range(200)])
        # random same-size sets from the table (frequency-matched reference for the whole space)
        rand_mi = np.mean([A.mutual_information(ctx["G"][rng.choice(len(ctx["G"]), n, replace=False)], F)[iu].mean()
                           for _ in range(50)])
        Mg = A.marginals(G, F)
        uni = n / F ** L
        prod = A.set_mass(Mg, G)
        mode = A.set_mass(A.mode_pmf(G, F), G)
        smooth = A.set_mass(A.marginals(G, F, smoothing=1.0), G)
        # direction partition of the front (engine G0 directions)
        from algorithms.qnas.helpers.configs import MOEAConfig
        from algorithms.qnas.helpers.moea_helper import MOEADHelper
        dirs = np.asarray(MOEADHelper(M, ["min"] * M, 5, MOEAConfig())._ref_dirs, dtype=float)
        gF = ctx["g"][ctx["front_rows"]]
        cos = (gF @ dirs.T) / (np.linalg.norm(gF, axis=1, keepdims=True) * np.linalg.norm(dirs, axis=1) + 1e-12)
        part = cos.argmax(1)
        gidx = [k for k in range(len(dirs)) if np.any(part == k)]
        groups = [G[part == k] for k in gidx]
        Ps = [A.marginals(g_, F, smoothing=0.0) for g_ in groups]
        w = [len(g_) / n for g_ in groups]
        mix = A.mixture_mass(Ps, w, G)
        own = [A.set_mass(P_, g_) / A.set_mass(Mg, g_) for P_, g_ in zip(Ps, groups) if A.set_mass(Mg, g_) > 0]
        tv_groups = [0.5 * np.abs(Ps[a] - Ps[b]).sum(-1).mean() for a, b in combinations(range(len(Ps)), 2)]
        # per-direction top sets of the whole table (what a direction-conditioned PMF should learn)
        dir_sets = [ctx["G"][top_rows(ctx, lam)] for lam in dirs]
        dir_prod_own = [A.set_mass(A.marginals(S, F), S) for S in dir_sets]
        dir_prod_global = [A.set_mass(Mg, S) for S in dir_sets]
        tss = ctx["space"].name == "nats_tss"
        canon = {A.tss_canonical(g_) for g_ in map(tuple, G)} if tss else {tuple(g_) for g_ in G}
        dead = float(np.mean([sum(A.tss_live_edges(g_)) < sum(int(x) != 0 for x in g_) for g_ in G])) if tss else float("nan")
        r = {"protocol": proto, "M": M, "front_size": n, "front_distinct_canonical": len(canon),
             "front_share_with_dead_edges": dead,
             "marginal_entropy_mean": float((A.entropy_rows(Mg) / np.log(F)).mean()),
             "marginal_entropy_by_edge": (A.entropy_rows(Mg) / np.log(F)).round(3).tolist(),
             "front_marginals": Mg.round(3).tolist(),
             "mi_mean_obs": float(obs[iu].mean()), "mi_mean_null": float(null[iu].mean()),
             "mi_random_table_sets": float(rand_mi),
             "pairs_mi_significant_holm": int(sum(a < 0.05 for a in padj)),
             "mi_pairs": [{"pair": [int(a), int(b)], "mi": float(obs[a, b]), "null": float(null[a, b]),
                           "p_holm": float(pa)} for (a, b), pa in zip(zip(*iu), padj)],
             "total_correlation": tc, "total_correlation_null": float(tc_null),
             "mass_uniform": uni, "mass_product_front_marginals": prod, "mass_wta_fixed_point": mode,
             "mass_product_smoothed": smooth, "mass_mixture_direction_partitions": mix,
             "direction_partition_sizes": [len(g_) for g_ in groups],
             "direction_partition_dirs": [dirs[k].round(2).tolist() for k in gidx],
             "partition_own_vs_global_product_ratio": own,
             "partition_marginal_tv_mean": float(np.mean(tv_groups)) if tv_groups else float("nan"),
             "dirset_mass_own_product": dir_prod_own, "dirset_mass_global_front_product": dir_prod_global,
             "front_largest_mass_single_genotype_under_wta_fixed_point": float(A.genotype_prob(A.mode_pmf(G, F), G).max())}
        rows.append(r)
        pats = front_patterns(ctx)
        for p_ in pats:
            p_["protocol"] = proto
        pat_rows += pats
        sig = [p_ for p_ in pats if p_["p_dep_holm"] < 0.05]
        alpha = ctx["space"].alphabet
        lines += [f"## {proto} (M = {M}, frente {n}, {len(canon)} genotipos funcionalmente distintos; TSS: aristas no funcionales anuladas)", "",
                  f"- Entropía normalizada de las marginales del frente por arista: {r['marginal_entropy_by_edge']}",
                  f"- Información mutua media entre aristas: {r['mi_mean_obs']:.3f} nats (nulo por permutación "
                  f"{r['mi_mean_null']:.3f}; conjuntos aleatorios de la tabla {rand_mi:.3f}); pares significativos "
                  f"(Holm) {r['pairs_mi_significant_holm']} de 15.",
                  f"- Correlación total {tc:.3f} nats (nulo {tc_null:.3f}).",
                  f"- Masa del frente en una muestra: uniforme {uni:.2e}; producto de marginales del frente "
                  f"{prod:.3e} ({prod / uni:.1f}× uniforme); punto fijo de «el ganador se lo lleva todo» "
                  f"{mode:.3e} ({mode / uni:.1f}×); mezcla de {len(groups)} productos por región "
                  f"{mix:.3e} ({mix / uni:.1f}×).",
                  f"- Regiones del frente (direcciones G0): tamaños {r['direction_partition_sizes']}; "
                  f"direcciones {r['direction_partition_dirs']}; TV media entre sus marginales {r['partition_marginal_tv_mean']:.3f}; masa de cada región bajo "
                  f"su propio producto / bajo el producto global: {[round(x, 1) for x in own]}.",
                  f"- Proporción del frente con aristas no funcionales: {dead:.2f}.",
                  f"- Patrones de pares con dependencia positiva significativa (Holm < 0.05): {len(sig)} de {len(pats)} "
                  "con soporte ≥ 5 %.", ""]
        for p_ in sorted(sig, key=lambda x: -x["lift_vs_independent"])[:10]:
            lines.append(f"  - aristas {p_['l1']}={alpha[p_['o1']]} y {p_['l2']}={alpha[p_['o2']]}: soporte "
                         f"{p_['support']:.2f}, enriquecimiento frente a la tabla {p_['enrichment_vs_table']:.1f}×, "
                         f"lift frente a independencia {p_['lift_vs_independent']:.2f}, p Holm {p_['p_dep_holm']:.1e}")
        lines.append("")
    suffix = "" if not args.protocols else "_" + args.tag
    write_csv(os.path.join(args.out, f"landscape{suffix}.csv"), rows)
    write_csv(os.path.join(args.out, f"front_patterns{suffix}.csv"), pat_rows)
    with open(os.path.join(args.out, f"landscape{suffix}.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(args.out, f"landscape{suffix}_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ================================================================ bench ===

def bench_dirs():
    out = []
    for stage in ("stage2", "stage3"):
        for proto in PROTOCOLS:
            for v in sorted(glob.glob(os.path.join(RUNS, stage, proto, "moqnas_*"))):
                for d in sorted(glob.glob(os.path.join(v, "seed_*"))):
                    if os.path.exists(os.path.join(d, "data_QNAS.pkl")):
                        out.append((stage, proto, d))
    return out


def analyze_bench_run(stage, proto, d, ctx, patterns):
    run = A.load_run(d)
    eff = run.eff
    Nq, F = eff["num_quantum_ind"], ctx["F"]
    variant = run.meta["variant"]["name"] + ("__neutral" if run.meta.get("neutral_objectives") else "")
    P0 = A.previous_pmf(run, run.gens[0])
    seq = [P0] + [run.P[g] for g in run.gens]
    out = {"stage": stage, "protocol": proto, "variant": variant, "code": code_of(variant), "seed": run.meta["seed"],
           "elite_mode": eff["elite_mode"], "frozen": bool(run.meta["variant"].get("freeze_pmf"))}
    out.update(pmf_dynamics(seq, P0))
    # mass of the exact front and of each individual's own-direction top set under the PMFs
    uni_front = len(ctx["front_G"]) / F ** ctx["L"]
    dir_sets = [ctx["G"][top_rows(ctx, eff["reference_directions"][eff["individual_to_direction"][k]])] for k in range(Nq)]
    uni_dir = len(dir_sets[0]) / F ** ctx["L"]
    fm, om = [], []
    for P in seq:
        fm.append(float(np.mean([A.set_mass(P[k], ctx["front_G"]) for k in range(Nq)])) / uni_front)
        om.append(float(np.mean([A.set_mass(P[k], dir_sets[k]) for k in range(Nq)])) / uni_dir)
    gens_all = [0] + list(run.gens)
    for g in CHECK_GENS:
        if g in gens_all:
            i = gens_all.index(g)
            out[f"front_mass_ratio_g{g}"] = fm[i]
            out[f"own_dir_mass_ratio_g{g}"] = om[i]
    out["front_mass_ratio_last"], out["own_dir_mass_ratio_last"] = fm[-1], om[-1]
    out["front_mass_ratio_max"] = float(np.max(fm))
    # cross-individual: mass of other individuals' direction sets (specialisation usefulness)
    last = seq[-1]
    cross = [A.set_mass(last[k], dir_sets[j]) / uni_dir for k in range(Nq) for j in range(Nq) if j != k]
    out["other_dir_mass_ratio_last"] = float(np.mean(cross))

    # trace: children per generation
    tr = run.trace
    order = np.lexsort((tr["position"], tr["generation"]))
    gen_, pos_, row_ = tr["generation"][order], tr["position"][order], tr["row"][order]
    G_child = ctx["G"][row_]
    front_set = set(ctx["front_rows"].tolist())
    seen, hits_by_gen = set(), defaultdict(int)
    first_hit = np.zeros(len(row_), dtype=bool)
    dup = np.zeros(len(row_), dtype=bool)
    for i, r_ in enumerate(row_):
        dup[i] = r_ in seen
        if r_ in front_set and r_ not in seen:
            first_hit[i] = True
            hits_by_gen[int(gen_[i])] += 1
        seen.add(int(r_))
    cum = np.cumsum([hits_by_gen.get(g, 0) for g in gens_all])
    tot = cum[-1]
    out["front_hits"] = int(tot)
    out["gen_half_front_hits"] = int(gens_all[int(np.searchsorted(cum, tot / 2))]) if tot else -1
    gain = fm[-1] - fm[0]
    out["gen_half_front_mass_gain"] = (int(gens_all[int(np.argmax(np.asarray(fm) - fm[0] >= gain / 2))])
                                       if gain > 0 else -1)
    out["share_children_duplicates"] = float(dup.mean())

    # pattern frequency in children against the product expectation of their quantum parents
    pat = [(p["l1"], p["o1"], p["l2"], p["o2"]) for p in patterns]
    obs_p = exp_p = obs_1 = exp_1 = obs_2 = exp_2 = 0.0
    dist = defaultdict(int)
    dist_hits = defaultdict(int)
    for g in gens_all[2:]:
        m = gen_ == g
        if not m.any():
            continue
        Pu = A.previous_pmf(run, g)
        Gc, par = G_child[m], pos_[m] % Nq
        for (l1, o1, l2, o2) in pat:
            a, b = Gc[:, l1] == o1, Gc[:, l2] == o2
            pa, pb = Pu[par, l1, o1], Pu[par, l2, o2]
            obs_p += np.sum(a & b)
            exp_p += np.sum(pa * pb)
            obs_1 += a.sum()
            exp_1 += pa.sum()
            obs_2 += b.sum()
            exp_2 += pb.sum()
        prev = run.pool.get(g - 1)
        if prev is not None and len(prev):
            dmin = (Gc[:, None, :] != prev[None, :, :]).sum(-1).min(1)
            for x, h in zip(dmin, first_hit[m]):
                dist[min(int(x), 3)] += 1
                if h:
                    dist_hits[min(int(x), 3)] += 1
    if exp_p > 0:
        out["pattern_obs_over_exp"] = obs_p / exp_p
        out["pattern_marginal_product_ratio"] = (obs_1 / exp_1) * (obs_2 / exp_2) if exp_1 and exp_2 else float("nan")
        out["pattern_joint_excess"] = out["pattern_obs_over_exp"] / out["pattern_marginal_product_ratio"]
    tot_d = sum(dist.values())
    for k in range(4):
        out[f"child_dist_archive_{k if k < 3 else 'ge3'}"] = dist.get(k, 0) / max(1, tot_d)
    tot_h = sum(dist_hits.values())
    out["front_hits_after_gen1"] = tot_h
    for k in range(4):
        out[f"front_hit_dist_archive_{k if k < 3 else 'ge3'}"] = dist_hits.get(k, 0) / tot_h if tot_h else float("nan")

    # replay of the targets (moead_topk only) and information discarded by argmax
    if eff["elite_mode"] == "moead_topk" and not out["frozen"]:
        helper = A.helper_for(run)
        agree = n_unique = n_changed = n_tie = 0
        qmax, qH, minority, iotas = [], [], [], []
        qu = eff["quantum_update"]
        for u, g in enumerate(run.gens):
            el = A.direction_elites(run, helper, g)
            before, after = A.previous_pmf(run, g), run.P[g]
            _, mu = A.schedule(u, qu["schedule_total_updates"], F, qu)
            iota_rows = []
            for k in range(Nq):
                Q = A.histogram_rows(el[k], range(ctx["L"]), F)
                qmax += Q.max(1).tolist()
                qH += (A.entropy_rows(Q) / np.log(F)).tolist()
                srt = np.sort(Q, axis=1)
                minority += (srt[:, -2] >= 0.4).tolist()
                for l in range(ctx["L"]):
                    dlt = after[k, l] - before[k, l]
                    if np.abs(dlt).max() <= 1e-12:
                        continue
                    n_changed += 1
                    w_obs = int(np.argmax(dlt))
                    top = np.flatnonzero(Q[l] == Q[l].max())
                    if len(top) == 1:
                        n_unique += 1
                        agree += int(w_obs == top[0])
                    else:
                        n_tie += 1
                    if after[k, l].max() < eff["quantum_update"]["max_prob_cap"] - 1e-9 and before[k, l].min() > 3 * qu["min_prob"]:
                        iota_rows.append(dlt[w_obs] / (mu * Q[l].max()))
            if iota_rows:
                iotas.append(float(np.median(iota_rows)))
        out.update({"replay_rows_changed": n_changed, "replay_unique_argmax": n_unique, "replay_ties": n_tie,
                    "replay_agreement": agree / n_unique if n_unique else float("nan"),
                    "q_consensus_mean": float(np.mean(qmax)), "q_discarded_mass_mean": float(1 - np.mean(qmax)),
                    "q_entropy_mean": float(np.mean(qH)), "q_share_consensus_1": float(np.mean(np.asarray(qmax) >= 1 - 1e-12)),
                    "q_share_second_op_ge_0p4": float(np.mean(minority)),
                    "iota_estimates": iotas})
    return out


def cmd_bench(args):
    os.makedirs(args.out, exist_ok=True)
    pats_all = []
    pat_file = os.path.join(args.out, "front_patterns.csv")
    if not os.path.exists(pat_file):
        raise SystemExit("run the 'landscape' command first (front_patterns.csv)")
    with open(pat_file) as f:
        pats_all = list(csv.DictReader(f))
    ctxs, shared, rows = {}, {}, []
    for stage, proto, d in bench_dirs():
        if proto not in ctxs:
            ctxs[proto] = protocol_context(proto, shared.get("table"), shared.get("space"), shared.get("G"))
            shared.update(table=ctxs[proto]["table"], space=ctxs[proto]["space"], G=ctxs[proto]["G"])
        pats = [{k: int(p[k]) for k in ("l1", "o1", "l2", "o2")} for p in pats_all
                if p["protocol"] == proto and float(p["enrichment_vs_table"]) >= 2.0]
        try:
            r = analyze_bench_run(stage, proto, d, ctxs[proto], pats)
        except Exception as e:                                                   # noqa: BLE001
            r = {"stage": stage, "protocol": proto, "run": d, "error": f"{type(e).__name__}: {e}"}
        r["run"] = os.path.relpath(d, PROJECT_ROOT)
        rows.append(r)
        print(r.get("code", "?"), proto, r.get("seed"), r.get("error", ""), flush=True)
    write_csv(os.path.join(args.out, "bench_runs.csv"), rows)
    with open(os.path.join(args.out, "bench_runs.json"), "w") as f:
        json.dump(rows, f)
    bench_summary(rows, args.out)


BENCH_COLS = ["entropy_last", "entropy_gene_min_last", "maxp_max_last", "share_rows_maxp_gt_0p5_last",
              "argmax_flips_per_row", "share_rows_argmax_stable_mid_to_last", "tv_from_initial_last",
              "front_mass_ratio_g25", "front_mass_ratio_g99", "own_dir_mass_ratio_g99", "other_dir_mass_ratio_last",
              "front_hits", "gen_half_front_hits", "gen_half_front_mass_gain"]
MECH_COLS = ["q_consensus_mean", "q_discarded_mass_mean", "q_share_second_op_ge_0p4", "q_share_consensus_1",
             "replay_agreement", "replay_ties", "pattern_obs_over_exp", "pattern_joint_excess",
             "child_dist_archive_0", "child_dist_archive_1", "child_dist_archive_2", "child_dist_archive_ge3",
             "front_hit_dist_archive_ge3", "share_children_duplicates"]


def bench_summary(rows, out):
    groups = defaultdict(list)
    for r in rows:
        if "error" not in r:
            groups[(r["protocol"], r["code"])].append(r)
    lines = ["# PMF en las ejecuciones de benchmark (etapas 2 y 3)", "",
             "Medianas por variante y protocolo (10 semillas; 5 en los controles neutros de la etapa 3). "
             "Masa del frente = probabilidad de que una muestra de la PMF caiga en el frente exacto, "
             "dividida por la de la PMF uniforme; promedio sobre individuos cuánticos.", ""]
    for proto in PROTOCOLS:
        g_ = sorted([k for k in groups if k[0] == proto], key=lambda k: k[1])
        if not g_:
            continue
        lines += [f"## {proto}", "", "### Dinámica y masa aprendida", ""]
        tab = [dict({"variante": k[1], "n": len(groups[k])}, **{c: med(groups[k], c) for c in BENCH_COLS}) for k in g_]
        lines += md_table(tab, ["variante", "n"] + BENCH_COLS, 3) + ["", "### Mecanismo", ""]
        tab = [dict({"variante": k[1]}, **{c: med(groups[k], c) for c in MECH_COLS}) for k in g_]
        lines += md_table(tab, ["variante"] + MECH_COLS, 3) + [""]
    iotas = [x for r in rows for x in (r.get("iota_estimates") or [])]
    if iotas:
        from scipy.stats import kstest
        ks_u = kstest(iotas, "uniform")
        ks_b = kstest(iotas, "beta", args=(2, 5, 0.5, 0.5))
        lines += ["## Intensidad efectiva estimada a partir de los cambios de PMF", "",
                  f"{len(iotas)} actualizaciones. Cuantiles 5/25/50/75/95 %: "
                  f"{np.quantile(iotas, [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()}. "
                  f"KS frente a U(0, 1): D = {ks_u.statistic:.3f}, p = {ks_u.pvalue:.2g}; frente a "
                  f"0.5 + 0.5·Beta(2, 5) (`_sample_intensity`): D = {ks_b.statistic:.3f}, p = {ks_b.pvalue:.2g}.", ""]
    with open(os.path.join(out, "bench_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ============================================================ synthetic ===

BENCH_QU = {"quantum_rate_schedule": "cosine", "max_update_schedule": "cosine",
            "quantum_rate_schedule_params": {"start": 0.25, "end": 0.1},
            "max_update_schedule_params": {"start": 1.0, "end": 0.8}}


def cmd_synthetic(args):
    os.makedirs(args.out, exist_ok=True)
    L, F, T, seeds = 6, 5, 99, range(args.seeds)
    A_pat, B_pat = np.array([1, 2, 3, 1, 2, 3]), np.array([3, 1, 2, 4, 4, 1])
    q_ind = np.array([0.5, 0.25, 0.15, 0.05, 0.05])
    scen = {
        "single_mode": A.elite_gen_single(A_pat, noise=0.1),
        "two_modes_50_50": A.elite_gen_modes([A_pat, B_pat]),
        "two_modes_60_40": A.elite_gen_modes([A_pat, B_pat], [0.6, 0.4]),
        "dependent_pair": A.elite_gen_modes([[1, 1, 3, 1, 2, 3], [2, 2, 3, 1, 2, 3]]),
        "independent": A.elite_gen_independent(q_ind, L),
        "neutral_self_sampling": A.elite_gen_neutral(),
    }
    rows = []
    for name, fn in scen.items():
        for rule in ("wta", "convex", "frozen"):
            for s in seeds:
                rng = np.random.default_rng(1000 * s + 7)
                P, _ = A.replay(fn, L, F, T, rule, rng, BENCH_QU)
                r = {"scenario": name, "rule": rule, "seed": s,
                     "entropy": float((A.entropy_rows(P) / np.log(F)).mean()), "maxp_max": float(P.max()),
                     "p_mode_A": float(A.genotype_prob(P, [A_pat])[0]), "p_mode_B": float(A.genotype_prob(P, [B_pat])[0])}
                if name == "dependent_pair":
                    r["p_pair_match"] = float(P[0, 1] * P[1, 1] + P[0, 2] * P[1, 2])
                    r["p_pair_mismatch"] = float(P[0, 1] * P[1, 2] + P[0, 2] * P[1, 1])
                    r["p_best"] = float(A.genotype_prob(P, [[1, 1, 3, 1, 2, 3], [2, 2, 3, 1, 2, 3]]).sum())
                if name == "independent":
                    r["tv_to_target_marginals"] = float(0.5 * np.abs(P - q_ind).sum(-1).mean())
                    r["p_target_mode_gene"] = float(P[:, 0].mean())
                if name.startswith("two_modes"):
                    r["p_mixed_genotypes"] = 1 - r["p_mode_A"] - r["p_mode_B"]
                    r["share_genes_toward_A"] = float(np.mean(P[np.arange(L), A_pat] > P[np.arange(L), B_pat]))
                rows.append(r)
    write_csv(os.path.join(args.out, "synthetic_replay.csv"), rows)
    toy = []
    for rule in ("wta", "convex", "frozen"):
        for xo in (False, True):
            for s in seeds:
                rec = A.toy_closed_loop(rule, 500 + s, quantum_update=BENCH_QU, crossover=xo)
                best = [x["best"] for x in rec]
                opt = 2 * 4 + 6
                first = next((x["gen"] for x in rec if x["best"] >= opt), -1)
                last = rec[-1]
                toy.append({"rule": rule, "crossover": xo, "seed": s, "reached_optimum": first >= 0,
                            "gen_first_optimum": first, "final_best": best[-1],
                            "final_sampled_match": float(np.mean([x["sampled_match"] for x in rec[-10:]])),
                            "final_p_match_a": last["p_match_a"], "final_p_match_b": last["p_match_b"],
                            "final_p_mismatch": last["p_mismatch"],
                            "final_p_match_max_mode": max(last["p_match_a"], last["p_match_b"]),
                            "top_has_both_modes_last": last["top_has_both_modes"]})
    write_csv(os.path.join(args.out, "synthetic_toy.csv"), toy)
    lines = ["# Pruebas controladas sintéticas", "",
             f"Una PMF (L = {L}, F = {F}), {T} actualizaciones con el calendario del benchmark "
             "(η coseno 0.25→0.10, μ = 0.07·coseno 1.0→0.8, intensidad U(0, 1)), K = 5 élites por actualización, "
             f"{len(seeds)} semillas. `wta` = regla del motor (`_update` real); `convex` = Ec. (7) del manuscrito "
             "con el mismo ρ; `frozen` = sin actualización. Medianas.", ""]
    cols = ["entropy", "maxp_max", "p_mode_A", "p_mode_B", "p_mixed_genotypes", "share_genes_toward_A",
            "p_pair_match", "p_pair_mismatch", "p_best", "tv_to_target_marginals"]
    grp = defaultdict(list)
    for r in rows:
        grp[(r["scenario"], r["rule"])].append(r)
    tab = [dict({"escenario": k[0], "regla": k[1]}, **{c: med(v, c) if any(c in x for x in v) else None for c in cols})
           for k, v in grp.items()]
    lines += md_table(tab, ["escenario", "regla"] + cols, 4)
    lines += ["", "## Problema de juguete en lazo cerrado (dependencia conocida entre los genes 0 y 1)", "",
              "Óptimos: (1, 1, 3, 3, 3, 3) y (2, 2, 3, 3, 3, 3), aptitud 14. Un 1 o 2 sin pareja resta 2. "
              "Nq = 5, R = 4, K = 5 élites comunes del archivo de mejores, 100 generaciones.", ""]
    grp = defaultdict(list)
    for r in toy:
        grp[(r["rule"], r["crossover"])].append(r)
    tcols = ["reached", "gen_first_optimum", "final_sampled_match", "final_p_match_max_mode", "final_p_mismatch",
             "both_modes_in_top"]
    tab = []
    for (rule, xo), v in grp.items():
        tab.append({"regla": rule, "cruce": "sí" if xo else "no", "reached": float(np.mean([x["reached_optimum"] for x in v])),
                    "gen_first_optimum": med([x for x in v if x["gen_first_optimum"] >= 0], "gen_first_optimum"),
                    "final_sampled_match": med(v, "final_sampled_match"),
                    "final_p_match_max_mode": med(v, "final_p_match_max_mode"),
                    "final_p_mismatch": med(v, "final_p_mismatch"),
                    "both_modes_in_top": float(np.mean([x["top_has_both_modes_last"] for x in v]))})
    lines += md_table(tab, ["regla", "cruce"] + tcols, 3)
    with open(os.path.join(args.out, "synthetic_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# =============================================================== replay ===

def cmd_replay(args):
    """Real guiding sequences replayed from a uniform PMF with the engine rule and the convex rule."""
    os.makedirs(args.out, exist_ok=True)
    rows, shared = [], {}
    for proto in ("tss_c10_acc_flops_edgegpu", "tss_c10_acc_flops_edgegpu_pixel3"):
        ctx = protocol_context(proto, shared.get("table"), shared.get("space"), shared.get("G"))
        shared.update(table=ctx["table"], space=ctx["space"], G=ctx["G"])
        F, L = ctx["F"], ctx["L"]
        uni_front = len(ctx["front_G"]) / F ** L
        for variant in ("moqnas_topk_directed_noxover", "moqnas_topk_directed_xover",
                        "moqnas_topk_orig_noxover", "moqnas_topk_orig_xover"):
            for d in sorted(glob.glob(os.path.join(RUNS, "stage2", proto, variant, "seed_*"))):
                run = A.load_run(d)
                helper = A.helper_for(run)
                eff, Nq = run.eff, run.eff["num_quantum_ind"]
                qu = eff["quantum_update"]
                U = qu["schedule_total_updates"]
                elites = [A.direction_elites(run, helper, g) for g in run.gens]
                dir_sets = [ctx["G"][top_rows(ctx, eff["reference_directions"][eff["individual_to_direction"][k]])]
                            for k in range(Nq)]
                uni_dir = len(dir_sets[0]) / F ** L
                for rule in ("wta", "convex"):
                    rng = np.random.default_rng(run.meta["seed"])
                    P = np.full((Nq, L, F), 1.0 / F)
                    for u, el in enumerate(elites):
                        eta, mu = A.schedule(u, U, F, qu)
                        iota = rng.random()
                        sel = rng.random((Nq, L)) <= eta
                        for k in range(Nq):
                            cols = np.flatnonzero(sel[k])
                            if not cols.size:
                                continue
                            Q = A.histogram_rows(el[k], cols, F)
                            if rule == "wta":
                                P[k, cols], _ = A.engine_step(P[k, cols], Q, iota * mu, rng, qu["max_prob_cap"], qu["min_prob"])
                            else:
                                P[k, cols] = A.convex_step(P[k, cols], Q, iota * mu * np.maximum(Q.max(1), 1e-8),
                                                           qu["max_prob_cap"], qu["min_prob"])
                    # cumulative guiding information of each individual (all its elites over the run)
                    tv_cum, p_elite = [], []
                    for k in range(Nq):
                        allE = np.vstack([el[k] for el in elites])
                        Mk = A.marginals(allE, F)
                        tv_cum.append(0.5 * np.abs(P[k] - Mk).sum(-1).mean())
                        lastE = np.unique(elites[-1][k], axis=0)
                        p_elite.append(A.set_mass(P[k], lastE) / (len(lastE) / F ** L))
                    rows.append({"protocol": proto, "variant": variant, "code": code_of(variant), "seed": run.meta["seed"],
                                 "rule": rule,
                                 "front_mass_ratio": float(np.mean([A.set_mass(P[k], ctx["front_G"]) for k in range(Nq)])) / uni_front,
                                 "own_dir_mass_ratio": float(np.mean([A.set_mass(P[k], dir_sets[k]) for k in range(Nq)])) / uni_dir,
                                 "tv_to_cumulative_elite_marginals": float(np.mean(tv_cum)),
                                 "final_elites_mass_ratio": float(np.mean(p_elite)),
                                 "entropy": float((A.entropy_rows(P) / np.log(F)).mean()),
                                 "jsd_between_individuals": mean_pairwise_jsd(P)})
                logged = run.P[run.gens[-1]]
                rows.append({"protocol": proto, "variant": variant, "code": code_of(variant), "seed": run.meta["seed"],
                             "rule": "logged",
                             "front_mass_ratio": float(np.mean([A.set_mass(logged[k], ctx["front_G"]) for k in range(Nq)])) / uni_front,
                             "own_dir_mass_ratio": float(np.mean([A.set_mass(logged[k], dir_sets[k]) for k in range(Nq)])) / uni_dir,
                             "entropy": float((A.entropy_rows(logged) / np.log(F)).mean()),
                             "jsd_between_individuals": mean_pairwise_jsd(logged)})
                print(proto, variant, run.meta["seed"], flush=True)
    write_csv(os.path.join(args.out, "replay_real_elites.csv"), rows)
    from scipy.stats import wilcoxon
    lines = ["# Reproducción de las secuencias reales de élites (F.1)", "",
             "Secuencias de conjuntos guía por dirección recalculadas desde los archivos guardados de la etapa 2; "
             "cada secuencia se reproduce desde una PMF uniforme con la regla del motor (`wta`) y con la Ec. (7) del "
             "manuscrito (`convex`), con el mismo calendario, selección de genes e intensidad (semilla = semilla de la "
             "ejecución). `logged` = PMF final realmente guardada. Medianas; p = Wilcoxon pareado wta frente a convex.", ""]
    cols = ["front_mass_ratio", "own_dir_mass_ratio", "tv_to_cumulative_elite_marginals", "final_elites_mass_ratio",
            "entropy", "jsd_between_individuals"]
    grp = defaultdict(list)
    for r in rows:
        grp[(r["protocol"], r["code"], r["rule"])].append(r)
    tab = []
    for (proto, code, rule), v in sorted(grp.items()):
        t = {"protocolo": proto.replace("tss_c10_", ""), "variante": code, "regla": rule}
        t.update({c: med(v, c) if any(c in x for x in v) else None for c in cols})
        tab.append(t)
    lines += md_table(tab, ["protocolo", "variante", "regla"] + cols, 3) + ["", "Pruebas pareadas wta frente a convex:", ""]
    for proto in ("tss_c10_acc_flops_edgegpu", "tss_c10_acc_flops_edgegpu_pixel3"):
        for code in ("E2", "E3", "E5", "E6"):
            a = sorted(grp.get((proto, code, "wta"), []), key=lambda x: x["seed"])
            b = sorted(grp.get((proto, code, "convex"), []), key=lambda x: x["seed"])
            if len(a) == len(b) and a:
                for c in ("front_mass_ratio", "own_dir_mass_ratio", "tv_to_cumulative_elite_marginals"):
                    x, y = [r[c] for r in a], [r[c] for r in b]
                    p = wilcoxon(x, y).pvalue if np.any(np.asarray(x) != np.asarray(y)) else 1.0
                    lines.append(f"- {proto.replace('tss_c10_', '')} {code} {c}: wta {np.median(x):.3f}, "
                                 f"convex {np.median(y):.3f}, p = {p:.3g}")
    with open(os.path.join(args.out, "replay_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ============================================================ contrasts ===

CONTRAST_PAIRS = [("E1", "E0"), ("E2", "E0"), ("E3", "E0"), ("E2", "E2n"), ("E3", "E3n"), ("E6", "E6n"),
                  ("E3", "E2"), ("E6", "E5"), ("E5", "E2"), ("E6", "E3"), ("E4", "E0"),
                  ("E6-G2", "E6"), ("E5-G2", "E5"), ("E4-G2", "E4")]
CONTRAST_METRICS = ["front_mass_ratio_g99", "own_dir_mass_ratio_g99", "other_dir_mass_ratio_last",
                    "entropy_last", "gen_half_front_mass_gain", "pattern_obs_over_exp", "pattern_joint_excess",
                    "child_dist_archive_1", "share_children_duplicates", "q_consensus_mean"]


def cmd_contrasts(args):
    """Planned contrasts (Mann-Whitney, Holm per protocol and metric) over ``bench_runs.csv``."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "benchmarks"))
    from compare_contrasts import HEADER, contrasts
    with open(os.path.join(args.out, "bench_runs.csv")) as f:
        rows = list(csv.DictReader(f))
    out = []
    for proto in PROTOCOLS:
        rs = [dict(r, variant=r["code"]) for r in rows if r["protocol"] == proto and not r.get("error")]
        have = {r["variant"] for r in rs}
        pairs = [p for p in CONTRAST_PAIRS if p[0] in have and p[1] in have]
        out += [[proto] + r for r in contrasts(rs, pairs, CONTRAST_METRICS, family="pmf_audit")]
    with open(os.path.join(args.out, "bench_contrasts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol"] + HEADER)
        w.writerows(out)
    lines = ["# Contrastes planificados de las métricas de PMF", "",
             "Mann-Whitney bilateral, Holm dentro de cada protocolo y métrica; A12 = P(A > B). "
             "Solo se listan los contrastes con p Holm < 0.05.", "",
             "| protocolo | métrica | A | B | dif. medianas | A12 | p Holm |", "|---|---|---|---|---|---|---|"]
    for r in out:
        if r[-1] < 0.05:
            lines.append(f"| {r[0].replace('tss_c10_', '')} | {r[2]} | {r[3]} | {r[4]} | {r[7]:.3f} | {r[10]:.2f} | {r[12]:.3g} |")
    with open(os.path.join(args.out, "bench_contrasts.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("native", "landscape", "bench", "synthetic", "replay", "contrasts"))
    ap.add_argument("root", nargs="?", default=os.path.join(os.path.dirname(PROJECT_ROOT), "data"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--protocols", default="", help="landscape: comma-separated protocols (default: the three TSS)")
    ap.add_argument("--tag", default="extra", help="landscape: file suffix when --protocols is given")
    args = ap.parse_args()
    {"native": cmd_native, "landscape": cmd_landscape, "bench": cmd_bench,
     "synthetic": cmd_synthetic, "replay": cmd_replay, "contrasts": cmd_contrasts}[args.command](args)


if __name__ == "__main__":
    main()
