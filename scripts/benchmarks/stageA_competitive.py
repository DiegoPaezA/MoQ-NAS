"""Stage A competitive campaign (frozen matrix benchmark_configs/matrices/stageA_competitive.yaml).

    python scripts/benchmarks/stageA_competitive.py freeze            # pre-run checks + freeze record
    python scripts/benchmarks/stageA_competitive.py run --block block_1 --jobs 8
    python scripts/benchmarks/stageA_competitive.py verify            # per-run integrity
    python scripts/benchmarks/stageA_competitive.py analyze           # per-seed metrics, summaries, contrasts
    python scripts/benchmarks/stageA_competitive.py figures

Runs:     data/benchmarks/runs/stageA/<protocol>/<variant>/seed_XXX/  (new directory; nothing historical is touched)
Analysis: data/benchmarks/analysis/stageA/
The exact front, ideal and nadir are read only here, offline, after the runs.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks import indicators as I  # noqa: E402
from benchmarks.budget import first_distinct, requests_to_reach  # noqa: E402
from benchmarks.diagnostics import a12, bootstrap_ci_median_diff, front_regions, holm, region_recall  # noqa: E402
from benchmarks.pareto_tools import igd_plus, nondominated_mask  # noqa: E402

MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stageA_competitive.yaml")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageA")
DELTA_ERR = 1.0          # percentage points: "min FLOPs with error <= e* + delta" (frozen with the matrix record)
LOWER_IS_BETTER = {"igd_plus": True, "hv_ratio": False, "front_found": False, "hv_auc_250": False}


def load_matrix():
    with open(MATRIX) as f:
        return yaml.safe_load(f)


def seed_list(spec):
    a, b = str(spec).split("-")
    return list(range(int(a), int(b) + 1))


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def proto_path(p):
    return os.path.join(ROOT, "benchmark_configs", "protocols", p + ".yaml")


def var_path(v):
    return os.path.join(ROOT, "benchmark_configs", "variants", v + ".yaml")


def run_dir(proto, variant, seed):
    return os.path.join(RUNS, proto, variant, f"seed_{seed:03d}")


# ------------------------------------------------------------------ freeze --

def cmd_freeze(a):
    mx = load_matrix()
    seeds, reserved = set(seed_list(mx["seeds"])), set(seed_list(mx["reserved_seeds"]))
    problems = []
    if seeds & reserved:
        problems.append(f"seeds intersect reserved: {sorted(seeds & reserved)}")
    if mx.get("status") != "frozen":
        problems.append("matrix not frozen")
    rec = {"matrix_sha256": _sha(MATRIX), "seeds": sorted(seeds), "reserved_disjoint": not (seeds & reserved),
           "protocols": {}, "references": {}, "variants": {}}
    from benchmarks import variants as V
    for inst, spec in mx["instances"].items():
        pp = proto_path(spec["protocol"])
        p = V.load_yaml(pp)
        rec["protocols"][inst] = {"file": spec["protocol"], "sha256": _sha(pp), "objectives": p["objectives"],
                                  "budget_spec": V.budget_spec(p), "allow_test_in_search": p["allow_test_in_search"]}
        if p.get("allow_test_in_search"):
            problems.append(f"{inst}: test allowed in search")
        rp = os.path.join(ROOT, "data", "benchmarks", "references", spec["reference"] + ".json")
        rec["references"][inst] = {"file": spec["reference"], "sha256": _sha(rp)}
        sol = V.load_yaml(proto_path(spec["reference"]))
        if sol["objectives"] != p["objectives"] or sol["table"] != p["table"]:
            problems.append(f"{inst}: B_dist protocol and reference protocol differ in objectives/table")
    objs = [tuple(map(lambda o: o["name"], r["objectives"])) for r in rec["protocols"].values()]
    if len(set(objs)) != 1:
        problems.append("objective names differ between instances")
    for arm, s in mx["arms"].items():
        vp = var_path(s["variant"])
        if os.path.exists(vp):
            if s.get("source", "").startswith("adapter"):
                doc = V.load_yaml(vp)            # external code: schema of benchmarks.variants does not apply
                if doc.get("name") != s["variant"] or not str(doc.get("algorithm", "")).startswith("external_"):
                    problems.append(f"{arm}: adapter variant file malformed")
            else:
                V.validate_variant(V.load_yaml(vp))
            rec["variants"][arm] = {"file": s["variant"], "sha256": _sha(vp)}
        else:
            rec["variants"][arm] = {"file": s["variant"], "sha256": None, "note": "not yet available"}
            if arm in mx["execution_blocks"]["block_1"]:
                problems.append(f"block_1 arm {arm} has no variant file")
    rec["problems"] = problems
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "freeze.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("matrix_sha256", "reserved_disjoint", "problems")}, indent=1))
    if problems:
        sys.exit(1)


# --------------------------------------------------------------------- run --

ELO_PY = os.path.expanduser("~/miniconda3/envs/elo_lab/bin/python")
ADAPTED = {"lomonas": "lomonas", "ims_lomonas": "ims_lomonas"}


def _one(job):
    proto, variant, seed = job
    d = run_dir(proto, variant, seed)
    m = os.path.join(d, "run_meta.json")
    if os.path.exists(m):
        with open(m) as f:
            meta = json.load(f)
        if meta.get("status") == "ok":
            return proto, variant, seed, "skip", meta.get("wall_time_s")
    if variant in ADAPTED:                      # external code in its own environment (A-V4 validated adapter)
        import subprocess
        subprocess.run([ELO_PY, "-W", "ignore", os.path.join(ROOT, "scripts", "benchmarks", "elo_lab_adapter.py"),
                        "--method", ADAPTED[variant], "--mode", "campaign", "--seed", str(seed),
                        "--protocol", proto, "--variant", variant], check=True, capture_output=True)
        with open(m) as f:
            meta = json.load(f)
        return proto, variant, seed, meta["status"], meta.get("wall_time_s")
    from run_benchmark_search import run_one
    meta = run_one(proto_path(proto), var_path(variant), seed, RUNS)
    return proto, variant, seed, meta["status"], meta.get("wall_time_s")


def cmd_run(a):
    mx = load_matrix()
    with open(os.path.join(OUT, "freeze.json")) as f:
        fr = json.load(f)
    if fr["matrix_sha256"] != _sha(MATRIX) or fr["problems"]:
        sys.exit("matrix changed since freeze or freeze has problems")
    arms = mx["execution_blocks"][a.block] if not a.arms else a.arms.split(",")
    jobs = [(spec["protocol"], mx["arms"][arm]["variant"], s)
            for arm in arms for spec in mx["instances"].values() for s in seed_list(mx["seeds"])]
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs)):
            print(f"[{i + 1}/{len(jobs)}]", *r, flush=True)


# ------------------------------------------------------------------ verify --

def load_trace(d):
    with np.load(os.path.join(d, "eval_trace.npz")) as z:
        return {k: z[k] for k in z.files}


def to_min(objs, senses):
    F = np.asarray(objs, float).copy()
    for j, s in enumerate(senses):
        if str(s) == "max":
            F[:, j] = -F[:, j]
    return F


MOEAD_FROZEN = {"scalarization": "tchebycheff", "normalization": "population", "replacement": "leq",
                "evaluation": "steady", "eliminate_duplicates": True, "duplicate_retry_limit": 50,
                "mutation_strategy": "standard", "archive_source": "evaluated", "archive_identity": "genotype"}


def present_cells(mx):
    for arm, s in mx["arms"].items():
        for inst, spec in mx["instances"].items():
            dirs = [run_dir(spec["protocol"], s["variant"], k) for k in seed_list(mx["seeds"])]
            if all(os.path.exists(os.path.join(d, "run_meta.json")) for d in dirs):
                yield arm, inst, spec, s["variant"], dirs


def cmd_verify(a):
    mx = load_matrix()
    rows, fps = [], {}
    for arm, inst, spec, variant, dirs in present_cells(mx):
        for d in dirs:
            with open(os.path.join(d, "run_meta.json")) as f:
                m = json.load(f)
            t = load_trace(d)
            c = m["counters"]
            e = m["effective_parameters"]
            probs = []
            if m["status"] != "ok":
                probs.append("status " + m["status"])
            if c["evaluation_requests"] != len(t["row"]) or c["engine_total_eval"] != c["evaluation_requests"]:
                probs.append("request counters disagree")
            if c["evaluation_requests"] > mx["budget"]["request_cap"]:
                probs.append("cap exceeded")
            if c.get("distinct_budget") != mx["budget"]["distinct_budget"]:
                probs.append("distinct budget not applied")
            if m.get("neutral_objectives"):
                probs.append("neutral run")
            if variant.startswith("moead_"):
                bad = {k: e.get(k) for k, v in MOEAD_FROZEN.items() if e.get(k) != v}
                if bad:
                    probs.append(f"MOEA/D frozen parameters differ: {bad}")
            need = requests_to_reach(t["row"], mx["budget"]["distinct_budget"])
            fps.setdefault(inst, set()).add((m["evaluator_fingerprint"], m["protocol_hash"]))
            rows.append({"arm": arm, "instance": inst, "variant": variant, "seed": m["seed"], "status": m["status"],
                         "requests": c["evaluation_requests"], "distinct_evaluated": c["unique_architectures"],
                         "stopped_by": c.get("stopped_by"), "reached_U1000": need is not None,
                         "requests_to_U1000": need, "evaluated_after_U1000": (c["unique_architectures"] - 1000
                                                                              if need is not None else 0),
                         "rejected_duplicates": (m.get("dedup_stats") or {}).get("rejected_children",
                                                (m.get("dedup_stats") or {}).get("rejected_samples", "")),
                         "forced_duplicates": (m.get("dedup_stats") or {}).get("forced_duplicates", ""),
                         "wall_time_s": m.get("wall_time_s"), "problems": "; ".join(probs)})
    for inst, s in fps.items():
        if len(s) != 1:
            print(f"WARNING {inst}: {len(s)} evaluator/protocol fingerprints")
    os.makedirs(OUT, exist_ok=True)
    write_csv(os.path.join(OUT, "verification.csv"), rows)
    bad = [r for r in rows if r["problems"]]
    print(f"{len(rows)} runs verified; {len(bad)} with problems; fingerprints per instance: "
          f"{ {k: len(v) for k, v in fps.items()} }")
    for r in bad[:20]:
        print(r)


# ----------------------------------------------------------------- analyze --

def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _spacing(Fn):
    """Schott's spacing of a normalised non-dominated set (0 = evenly spaced); nan if < 3 points."""
    if len(Fn) < 3:
        return float("nan")
    D = np.abs(Fn[:, None, :] - Fn[None, :, :]).sum(-1)
    np.fill_diagonal(D, np.inf)
    d = D.min(1)
    return float(np.std(d, ddof=1))


def _region_igd_plus(F_min, ref, reg):

    out = {}
    nd = F_min[nondominated_mask(F_min)]
    Fn, front = I.normalize(nd, ref), I.normalize(np.asarray(ref["front"], float), ref)
    for r in np.unique(reg):
        out[r] = float(igd_plus(Fn, front[reg == r]))
    return out


def context(spec):
    from benchmarks.table import BenchmarkTable
    with open(proto_path(spec["reference"])) as f:
        p = yaml.safe_load(f)
    table = BenchmarkTable.load(os.path.join(ROOT, p["table"]))
    ref = I.load_reference(os.path.join(ROOT, "data", "benchmarks", "references", spec["reference"] + ".json"), table)
    return ref


def per_seed(mx):
    rows, refs = [], {}
    cuts = mx["budget"]["cuts_distinct"]
    for arm, inst, spec, variant, dirs in present_cells(mx):
        if inst not in refs:
            refs[inst] = context(spec)
        ref = refs[inst]
        reg = front_regions(ref)
        front = np.asarray(ref["front"], float)
        e_star = front[:, 0].min()                       # min error (minimisation form: error in %)
        for d in dirs:
            with open(os.path.join(d, "run_meta.json")) as f:
                m = json.load(f)
            t = load_trace(d)
            F = to_min(t["objectives"], t["objective_senses"])
            # error = 100 - acc: the engine maximises val_accuracy; in minimisation form F0 = -acc
            rec = {"arm": arm, "instance": inst, "variant": variant, "seed": m["seed"],
                   "requests_total": len(t["row"]), "distinct_total": int(len(np.unique(t["row"]))),
                   "wall_time_s": m.get("wall_time_s")}
            for u in cuts:
                r, Fb, reached = first_distinct(t["row"], F, n_distinct=u)
                tag = f"U{u}"
                rec[f"reached_{tag}"] = int(reached)
                rec[f"requests_to_{tag}"] = requests_to_reach(t["row"], u) or ""
                if not reached:
                    continue
                rec[f"duplicate_fraction_{tag}"] = 1 - u / rec[f"requests_to_{tag}"]
                rec[f"igd_plus_{tag}"] = I.igd_plus_to_front(Fb, ref)
                rec[f"hv_ratio_{tag}"] = I.hv_ratio(Fb, ref)
                ff = I.exact_front_found(r, Fb, ref)
                rec[f"front_found_{tag}"] = ff
                rec[f"front_coverage_{tag}"] = ff / len(ref["rows"])
                err = 100 + Fb[:, 0] if F[:, 0].max() <= 0 else Fb[:, 0]
                rec[f"best_val_error_{tag}"] = float(err.min())
                e_star_err = 100 + e_star if front[:, 0].max() <= 0 else e_star
                ok = err <= e_star_err + DELTA_ERR
                rec[f"min_flops_within_delta_{tag}"] = float(Fb[ok, 1].min()) if ok.any() else float("nan")
                nd = Fb[nondominated_mask(Fb)]
                rec[f"nd_size_{tag}"] = int(len(nd))
                rec[f"spacing_{tag}"] = _spacing(I.normalize(nd, ref))
                if u == 1000 or u == 250:
                    rr = region_recall(r, ref)
                    for k, v in zip(range(len(rr["region_found"])), rr["region_found"]):
                        if rr["region_front_sizes"][k]:
                            rec[f"region{k}_recall_{tag}"] = v / rr["region_front_sizes"][k]
                    for k, v in _region_igd_plus(Fb, ref, reg).items():
                        rec[f"region{k}_igd_plus_{tag}"] = v
                if u == 250:
                    _, Fo = _first_occurrence_order(t["row"], F, 250)
                    rec["hv_auc_250"] = I.hv_auc(Fo, ref, budget=250)
            for R in mx["budget"]["b_sol_report"]:            # complementary B_sol: request prefixes
                r, Fb, reached = first_distinct(t["row"], F, n_requests=R)
                rec[f"reached_R{R}"] = int(reached)
                if reached:
                    rec[f"igd_plus_R{R}"] = I.igd_plus_to_front(Fb, ref)
                    rec[f"hv_ratio_R{R}"] = I.hv_ratio(Fb, ref)
                    rec[f"distinct_in_R{R}"] = int(len(r))
            rows.append(rec)
    return rows, refs


def _first_occurrence_order(rows, F, u):
    seen, idx = set(), []
    for i, r in enumerate(np.asarray(rows).tolist()):
        if r not in seen:
            seen.add(r)
            idx.append(i)
            if len(seen) == u:
                break
    idx = np.asarray(idx)
    return np.asarray(rows)[idx], F[idx]


def summarize(rows, mx):
    out = []
    keys = sorted({k for r in rows for k in r if k.split("_U")[0].split("_R")[0] in (
        "igd_plus", "hv_ratio", "front_found", "front_coverage", "best_val_error", "min_flops_within_delta",
        "spacing", "nd_size", "duplicate_fraction", "requests_to", "distinct_in") or k.startswith("region") or k == "hv_auc_250"
        or k == "wall_time_s"})
    for inst in mx["instances"]:
        for arm in mx["arms"]:
            sub = [r for r in rows if r["instance"] == inst and r["arm"] == arm]
            if not sub:
                continue
            rec = {"instance": inst, "arm": arm, "variant": sub[0]["variant"], "n": len(sub)}
            for u in mx["budget"]["cuts_distinct"]:
                rec[f"reached_U{u}"] = f"{sum(r[f'reached_U{u}'] for r in sub)}/{len(sub)}"
            for R in mx["budget"]["b_sol_report"]:
                rec[f"reached_R{R}"] = f"{sum(r[f'reached_R{R}'] for r in sub)}/{len(sub)}"
            for k in keys:
                v = [r[k] for r in sub if k in r and r[k] != "" and r[k] is not None and np.isfinite(float(r[k]))]
                if len(v) == len(sub):
                    q1, med, q3 = np.percentile(np.asarray(v, float), [25, 50, 75])
                    rec[f"{k}_median"], rec[f"{k}_q1"], rec[f"{k}_q3"] = float(med), float(q1), float(q3)
                    rec[f"{k}_mean"], rec[f"{k}_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
            out.append(rec)
    return out


def contrasts(rows, mx):
    from scipy.stats import mannwhitneyu, wilcoxon
    fam = mx["contrast_families"]
    pairs = {"i_main": [(fam["i_main"]["a"], b) for b in fam["i_main"]["b"]],
             "ii_learning": [(fam["ii_learning"]["a"], b) for b in fam["ii_learning"]["b"]],
             "iii_crossover": [(fam["iii_crossover"]["a"], b) for b in fam["iii_crossover"]["b"]],
             "iv_moead_sensitivity": [tuple(p) for p in fam["iv_moead_sensitivity"]]}
    out = []
    for fname, plist in pairs.items():
        for inst in mx["instances"]:          # Holm family = (family, instance, metric) over cuts x pairs
            for metric in mx["contrast_metrics"]:
                block = []
                for u in mx["contrast_cuts"]:
                    key = f"{metric}_U{u}"
                    for a_, b_ in plist:
                        xa = {r["seed"]: r.get(key) for r in rows if r["instance"] == inst and r["arm"] == a_}
                        xb = {r["seed"]: r.get(key) for r in rows if r["instance"] == inst and r["arm"] == b_}
                        rec = {"family": fname, "instance": inst, "metric": metric, "U": u, "a": a_, "b": b_,
                               "n_a": sum(v is not None for v in xa.values()),
                               "n_b": sum(v is not None for v in xb.values())}
                        if not xa or not xb:
                            rec["status"] = "arm not run"
                            out.append(rec)
                            continue
                        if None in xa.values() or None in xb.values():
                            rec["status"] = "not reached"
                            out.append(rec)
                            continue
                        x = np.array([xa[s] for s in sorted(xa)], float)
                        y = np.array([xb[s] for s in sorted(xb)], float)
                        lo, hi = bootstrap_ci_median_diff(x, y)
                        common = sorted(set(xa) & set(xb))
                        dd = np.array([xa[s] - xb[s] for s in common])
                        pw = float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0
                        better = a12(-x, -y) if LOWER_IS_BETTER[metric] else a12(x, y)
                        rec.update(status="tested", median_a=float(np.median(x)), median_b=float(np.median(y)),
                                   ratio_medians=float(np.median(x) / np.median(y)) if np.median(y) else float("nan"),
                                   median_diff=float(np.median(x) - np.median(y)), ci_lo=lo, ci_hi=hi,
                                   a12_a_better=better, p=float(mannwhitneyu(x, y, alternative="two-sided").pvalue),
                                   p_wilcoxon_paired=pw)
                        block.append(rec)
                        out.append(rec)
                if block:
                    for r, q in zip(block, holm([r["p"] for r in block])):
                        r["p_holm"] = float(q)
                        r["significant_0.05"] = bool(q < 0.05)
    return out


def ratio_ci(rows, inst, a_, b_, key, n=5000, seed=0):
    """Bootstrap 95 % CI of median(a)/median(b) (HA1 non-inferiority)."""
    x = np.array([r[key] for r in rows if r["instance"] == inst and r["arm"] == a_ and key in r], float)
    y = np.array([r[key] for r in rows if r["instance"] == inst and r["arm"] == b_ and key in r], float)
    if len(x) == 0 or len(y) == 0:
        return None
    g = np.random.default_rng(seed)
    rs = [np.median(g.choice(x, len(x))) / np.median(g.choice(y, len(y))) for _ in range(n)]
    return float(np.median(x) / np.median(y)), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def anytime(mx, refs):
    """Median IGD+ / HV against U = 10..1000 distinct architectures (anytime curves)."""
    grid = list(range(10, 101, 10)) + list(range(125, 1001, 25))
    out = []
    for arm, inst, spec, variant, dirs in present_cells(mx):
        ref = refs[inst]
        curves = []
        for d in dirs:
            t = load_trace(d)
            F = to_min(t["objectives"], t["objective_senses"])
            r, Fo = _first_occurrence_order(t["row"], F, 1000)
            c = []
            for u in grid:
                c.append(I.igd_plus_to_front(Fo[:u], ref) if u <= len(Fo) else np.nan)
            curves.append(c)
        C = np.asarray(curves, float)
        for j, u in enumerate(grid):
            col = C[:, j]
            ok = np.isfinite(col)
            out.append({"instance": inst, "arm": arm, "U": u, "n": int(ok.sum()),
                        "igd_plus_median": float(np.median(col[ok])) if ok.all() else "",
                        "igd_plus_q1": float(np.percentile(col[ok], 25)) if ok.all() else "",
                        "igd_plus_q3": float(np.percentile(col[ok], 75)) if ok.all() else ""})
    return out


def cmd_analyze(a):
    mx = load_matrix()
    os.makedirs(OUT, exist_ok=True)
    rows, refs = per_seed(mx)
    write_csv(os.path.join(OUT, "per_seed.csv"), rows)
    summ = summarize(rows, mx)
    write_csv(os.path.join(OUT, "summary.csv"), summ)
    con = contrasts(rows, mx)
    write_csv(os.path.join(OUT, "contrasts.csv"), con)
    any_ = anytime(mx, refs)
    write_csv(os.path.join(OUT, "anytime.csv"), any_)
    ha1 = {}
    for inst in mx["instances"]:
        for u in (250, 1000):
            ha1[f"{inst}_U{u}"] = ratio_ci(rows, inst, "E6", "N3D", f"igd_plus_U{u}")
    regions = {inst: {"front_size": len(refs[inst]["rows"]),
                      "region_sizes": np.bincount(front_regions(refs[inst])).tolist()} for inst in refs}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"summary": summ, "contrasts": con, "ha1_ratio_ci": ha1, "regions": regions,
                   "delta_err_pp": DELTA_ERR, "arms_present": sorted({r["arm"] for r in rows})}, f, indent=1,
                  default=float)
    print(f"{len(rows)} runs, {len(summ)} cells, {sum(c['status'] == 'tested' for c in con)} tested contrasts; "
          f"HA1 ratio CIs: {ha1}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "run", "verify", "analyze"))
    ap.add_argument("--block", default="block_1")
    ap.add_argument("--arms", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    {"freeze": cmd_freeze, "run": cmd_run, "verify": cmd_verify, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
