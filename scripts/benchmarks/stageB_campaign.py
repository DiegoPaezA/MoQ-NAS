"""Stage B campaigns (B1 exploratory, B2 validation, B3 integration): run, analyse, evaluate the frozen gates.

    python scripts/benchmarks/stageB_campaign.py run      --matrix stageB1_exploratory [--jobs 12]
    python scripts/benchmarks/stageB_campaign.py analyze  --matrix stageB1_exploratory
    python scripts/benchmarks/stageB_campaign.py gate     --matrix stageB1_exploratory

Runs go to data/benchmarks/runs/stageB/ (never to the Stage A directories); analyses to
data/benchmarks/analysis/stageB/<matrix>/. Quality indicators reuse scripts/benchmarks/stageA_competitive.py and
learning metrics reuse stageA_learning_diagnostic / stageA_learning_competitive, unchanged. Matrices may reference
frozen Stage A runs (``stageA_runs: true`` on an arm): they are read, never re-run. The exact front, ideal and nadir
are used only here, offline.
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
from benchmarks.diagnostics import a12, bootstrap_ci_median_diff, holm  # noqa: E402

RUNS_B = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB")
RUNS_A = S.RUNS
OUT_ROOT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB")


def load_matrix(name):
    p = os.path.join(ROOT, "benchmark_configs", "matrices", name + ".yaml")
    with open(p) as f:
        mx = yaml.safe_load(f)
    mx["_path"] = p
    return mx


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def out_dir(mx):
    d = os.path.join(OUT_ROOT, mx["name"])
    os.makedirs(d, exist_ok=True)
    return d


def arm_root(spec):
    return RUNS_A if spec.get("stageA_runs") else RUNS_B


def run_dir(spec, proto, seed, neutral=False):
    v = spec["variant"] + ("__neutral" if neutral else "")
    return os.path.join(arm_root(spec), proto, v, f"seed_{seed:03d}")


# --------------------------------------------------------------------------------------------- run --

def _one(job):
    proto, variant, seed, neutral = job
    d = os.path.join(RUNS_B, proto, variant + ("__neutral" if neutral else ""), f"seed_{seed:03d}")
    m = os.path.join(d, "run_meta.json")
    if os.path.exists(m):
        with open(m) as f:
            meta = json.load(f)
        if meta.get("status") == "ok":
            return proto, variant, seed, neutral, "skip"
    import contextlib
    import io
    from run_benchmark_search import run_one
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        meta = run_one(S.proto_path(proto), S.var_path(variant), seed, RUNS_B, neutral_objectives=neutral)
    return proto, variant, seed, neutral, meta["status"]


def cmd_run(a):
    mx = load_matrix(a.matrix)
    seeds = S.seed_list(mx["seeds"])
    if set(seeds) & set(S.seed_list(mx["reserved_seeds"])):
        sys.exit("seeds intersect the reserved confirmation seeds")
    if mx.get("status") != "frozen":
        sys.exit("matrix not frozen")
    rec = {"matrix_sha256": _sha(mx["_path"]),
           "variants": {arm: _sha(S.var_path(s["variant"])) for arm, s in mx["arms"].items()}}
    od = out_dir(mx)
    fz = os.path.join(od, "freeze.json")
    if os.path.exists(fz):
        with open(fz) as f:
            old = json.load(f)
        if old != rec:
            sys.exit("matrix or variants changed since the first run of this matrix (freeze.json)")
    else:
        with open(fz, "w") as f:
            json.dump(rec, f, indent=1)
    jobs = []
    for arm, spec in mx["arms"].items():
        if spec.get("stageA_runs"):
            continue
        for inst in mx["instances"].values():
            jobs += [(inst["protocol"], spec["variant"], s, False) for s in seeds]
    for arm in mx.get("neutral_arms", []):
        jobs += [(mx["neutral_protocol"], mx["arms"][arm]["variant"], s, True) for s in seeds]
    print(f"{len(jobs)} runs", flush=True)
    with Pool(a.jobs) as pool:
        bad = 0
        for i, r in enumerate(pool.imap_unordered(_one, jobs)):
            if r[-1] not in ("ok", "skip"):
                bad += 1
                print("PROBLEM", r, flush=True)
            if (i + 1) % 100 == 0:
                print(f"[{i + 1}/{len(jobs)}]", flush=True)
    print("done; problems:", bad)


# ----------------------------------------------------------------------------------------- analyze --

def quality_rows(mx):
    """Per-seed quality indicators (Stage A definitions) for every arm with all its runs present."""
    rows, refs = [], {}
    seeds = S.seed_list(mx["seeds"])
    for arm, spec in mx["arms"].items():
        for inst, ispec in mx["instances"].items():
            dirs = [run_dir(spec, ispec["protocol"], s) for s in seeds]
            if not all(os.path.exists(os.path.join(d, "run_meta.json")) for d in dirs):
                continue
            sub = {"budget": mx["budget"], "instances": {inst: ispec}, "arms": {arm: spec}}
            S.RUNS = arm_root(spec)
            sub["seeds"] = mx["seeds"]
            r, rf = S.per_seed(sub)
            rows += r
            refs.update(rf)
    S.RUNS = RUNS_A
    return rows, refs


def _pairs(mx):
    fam = mx["contrast_families"]
    out = {}
    for name, spec in fam.items():
        if isinstance(spec, dict):
            a, b = spec["a"], spec["b"]
            a = a if isinstance(a, list) else [a]
            b = b if isinstance(b, list) else [b]
            out[name] = [(x, y) for x in a for y in b]
        else:
            out[name] = [tuple(p) for p in spec]
    return out


def contrasts(rows, mx):
    from scipy.stats import mannwhitneyu, wilcoxon
    out = []
    for fname, plist in _pairs(mx).items():
        for inst in mx["instances"]:
            for metric in mx["contrast_metrics"]:
                block = []
                for u in mx["contrast_cuts"]:
                    key = f"{metric}_U{u}"
                    for a_, b_ in plist:
                        xa = {r["seed"]: r.get(key) for r in rows if r["instance"] == inst and r["arm"] == a_}
                        xb = {r["seed"]: r.get(key) for r in rows if r["instance"] == inst and r["arm"] == b_}
                        rec = {"family": fname, "instance": inst, "metric": metric, "U": u, "a": a_, "b": b_}
                        if not xa or not xb or None in xa.values() or None in xb.values():
                            rec["status"] = "missing"
                            out.append(rec)
                            continue
                        x = np.array([xa[s] for s in sorted(xa)], float)
                        y = np.array([xb[s] for s in sorted(xb)], float)
                        lo, hi = bootstrap_ci_median_diff(x, y)
                        common = sorted(set(xa) & set(xb))
                        dd = np.array([xa[s] - xb[s] for s in common])
                        pw = float(wilcoxon(dd).pvalue) if len(dd) and np.any(dd != 0) else 1.0
                        better = a12(-x, -y) if S.LOWER_IS_BETTER[metric] else a12(x, y)
                        rec.update(status="tested", median_a=float(np.median(x)), median_b=float(np.median(y)),
                                   ratio_medians=float(np.median(x) / np.median(y)) if np.median(y) else float("nan"),
                                   ci_lo=lo, ci_hi=hi, a12_a_better=better,
                                   p=float(mannwhitneyu(x, y, alternative="two-sided").pvalue), p_wilcoxon_paired=pw)
                        block.append(rec)
                        out.append(rec)
                for r, q in zip(block, holm([r["p"] for r in block])):
                    r["p_holm"] = float(q)
                    r["significant_0.05"] = bool(q < 0.05)
    return out


def mechanics(mx, refs):
    """Locality and success of the search (offline): first 1000 distinct architectures of every run."""
    from benchmarks import pmf_audit as A
    from benchmarks.pareto_tools import nondominated_mask
    from pmf_historical_audit import protocol_context
    seeds = S.seed_list(mx["seeds"])
    out = []
    for inst, ispec in mx["instances"].items():
        ctx = protocol_context(ispec["reference"])
        front_rows = set(int(r) for r in refs[inst]["rows"]) if inst in refs else set()
        for arm, spec in mx["arms"].items():
            for s in seeds:
                d = run_dir(spec, ispec["protocol"], s)
                if not os.path.exists(os.path.join(d, "eval_trace.npz")):
                    continue
                t = S.load_trace(d)
                F = S.to_min(t["objectives"], t["objective_senses"])
                seen, order = set(), []
                for k, r in enumerate(t["row"].tolist()):
                    if r not in seen:
                        seen.add(r)
                        order.append(k)
                        if len(order) == 1000:
                            break
                arch_G, arch_F = np.zeros((0, ctx["L"]), int), np.zeros((0, F.shape[1]))
                succ, ham, near, first_hit, func = 0, [], 0, None, set()
                for n, k in enumerate(order):
                    g = ctx["G"][t["row"][k]]
                    func.add(A.tss_canonical(g))
                    if len(arch_G):
                        h = int(np.min(np.sum(arch_G != g, axis=1)))
                        ham.append(h)
                        near += h <= 1
                    f = F[k]
                    dominated = np.any(np.all(arch_F <= f, axis=1) & np.any(arch_F < f, axis=1)) if len(arch_F) else False
                    if not dominated:
                        succ += 1
                        keep = ~(np.all(f <= arch_F, axis=1) & np.any(f < arch_F, axis=1)) if len(arch_F) else np.zeros(0, bool)
                        same = np.all(arch_G == g, axis=1) if len(arch_G) else np.zeros(0, bool)
                        if not same.any():
                            arch_G = np.vstack([arch_G[keep], g])
                            arch_F = np.vstack([arch_F[keep], f])
                    if first_hit is None and int(t["row"][k]) in front_rows:
                        first_hit = n + 1
                out.append({"instance": inst, "arm": arm, "seed": s, "success_rate": succ / len(order),
                            "hamming_median": float(np.median(ham)), "near_le1": near / max(1, len(order) - 1),
                            "archive_final": int(len(arch_G)), "first_front_hit_U": first_hit,
                            "functional_novelty": len(func) / len(order)})
    return out


def learning(mx, neutral=False):
    """Learning metrics (Stage A definitions) of every MoQ-NAS arm; neutral twins truncated at neutral_generation."""
    import stageA_learning_competitive as LC   # patches pmf_audit.load_run (complete generations only)
    from benchmarks import pmf_audit as A
    from pmf_historical_audit import protocol_context
    from stageA_learning_diagnostic import analyze
    seeds = S.seed_list(mx["seeds"])
    out = []
    base_load = A.load_run
    if neutral:
        gmax = int(mx["neutral_generation"])

        def trunc(d):
            run = base_load(d)
            run.gens = [g for g in run.gens if g <= gmax]
            return run
        A.load_run = trunc
    try:
        targets = ([(mx["neutral_protocol"], "P-EF200", mx["instances"]["P-EF200"]["reference"])] if neutral else
                   [(i["protocol"], k, i["reference"]) for k, i in mx["instances"].items()])
        arms = mx.get("neutral_arms", []) if neutral else list(mx["arms"])
        for proto, inst, ref in targets:
            ctx = protocol_context(ref)
            for arm in arms:
                spec = mx["arms"][arm]
                for s in seeds:
                    d = run_dir(spec, proto, s, neutral=neutral)
                    if not os.path.exists(os.path.join(d, "data_QNAS.pkl")):
                        continue
                    r = analyze(d, ctx)
                    c, extra = LC.curves_and_extra(d, ctx)
                    r.update(extra, instance=inst, arm=arm, seed=s, neutral=neutral)
                    out.append(r)
    finally:
        A.load_run = base_load
    return out


def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _medians(rows, keys, by=("instance", "arm")):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    out = []
    for g, sub in groups.items():
        rec = dict(zip(by, g))
        rec["n"] = len(sub)
        for k in keys:
            v = [float(r[k]) for r in sub if r.get(k) not in (None, "") and np.isfinite(float(r[k]))]
            rec[k] = float(np.median(v)) if v else None
        out.append(rec)
    return out


def cmd_analyze(a):
    mx = load_matrix(a.matrix)
    od = out_dir(mx)
    rows, refs = quality_rows(mx)
    _write_csv(os.path.join(od, "per_seed.csv"), rows)
    summ = S.summarize(rows, {"instances": mx["instances"], "arms": mx["arms"], "budget": mx["budget"]})
    _write_csv(os.path.join(od, "summary.csv"), summ)
    con = contrasts(rows, mx)
    _write_csv(os.path.join(od, "contrasts.csv"), con)
    mech = mechanics(mx, refs)
    _write_csv(os.path.join(od, "mechanics_per_seed.csv"), mech)
    mmed = _medians(mech, ["success_rate", "hamming_median", "near_le1", "archive_final", "first_front_hit_U",
                           "functional_novelty"])
    _write_csv(os.path.join(od, "mechanics_medians.csv"), mmed)
    lk = ["elite_life", "recall_now", "recall_ml", "recall_gap", "recall_past10", "p_regen_best", "concentration",
          "own_dir_lift", "misplaced_share", "jsd_pmf", "distinct_geno", "distinct_func", "front_mass_last",
          "entropy_last", "op_persistence"]
    lrn = learning(mx)
    _write_csv(os.path.join(od, "learning_per_seed.csv"), lrn)
    _write_csv(os.path.join(od, "learning_medians.csv"), _medians(lrn, lk))
    if mx.get("neutral_arms"):
        neu = learning(mx, neutral=True)
        _write_csv(os.path.join(od, "neutral_per_seed.csv"), neu)
        _write_csv(os.path.join(od, "neutral_medians.csv"), _medians(neu, lk))
    print("analysis written to", od)


# -------------------------------------------------------------------------------------------- gate --

def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cmd_gate(a):
    mx = load_matrix(a.matrix)
    od = out_dir(mx)
    con = _read(os.path.join(od, "contrasts.csv"))
    summ = {(r["instance"], r["arm"]): r for r in _read(os.path.join(od, "summary.csv"))}
    mech = {(r["instance"], r["arm"]): r for r in _read(os.path.join(od, "mechanics_medians.csv"))}
    lrn = {(r["instance"], r["arm"]): r for r in _read(os.path.join(od, "learning_medians.csv"))}
    neu = {r["arm"]: r for r in _read(os.path.join(od, "neutral_medians.csv"))} if mx.get("neutral_arms") else {}
    insts = list(mx["instances"])

    def c(fam, inst, a_, b_, u, metric="igd_plus"):
        for r in con:
            if (r["family"], r["instance"], r["a"], r["b"], r["U"], r["metric"]) == (fam, inst, a_, b_, str(u), metric):
                return r
        return None

    def better(r, a12min=0.0):
        return r is not None and r.get("status") == "tested" and r["significant_0.05"] == "True" and \
            _f(r["median_a"]) < _f(r["median_b"]) and _f(r["a12_a_better"]) >= a12min

    def g1(arm):
        ok = []
        for inst in insts:
            r250, r1000 = c("f1_vs_E3", inst, arm, "E3", 250), c("f1_vs_E3", inst, arm, "E3", 1000)
            if r250 is None or r1000 is None:
                return None
            ok.append((better(r250, 0.71) and _f(r1000["ratio_medians"]) <= 1.05) or
                      (better(r1000, 0.71) and _f(r250["ratio_medians"]) <= 1.05))
        return all(ok)

    def g2(a_, b_, fam="f2_isolation"):
        for u in (250, 1000):
            for i, inst in enumerate(insts):
                other = insts[1 - i]
                r, ro = c(fam, inst, a_, b_, u), c(fam, other, a_, b_, u)
                if better(r) and ro is not None and _f(ro["ratio_medians"]) <= 1.0:
                    return True
        return False

    def g3(arm):
        if arm not in neu or "E3" not in neu:
            return None
        n, e = neu[arm], neu["E3"]
        return _f(n["concentration"]) <= _f(e["concentration"]) + 0.02 and _f(n["own_dir_lift"]) <= 1.5 * _f(e["own_dir_lift"])

    def g4(arm, kind):
        ok = True
        for inst in insts:
            s, e, m, me = summ.get((inst, arm)), summ.get((inst, "E3")), mech.get((inst, arm)), mech.get((inst, "E3"))
            if s is None:
                return None
            ok &= s["reached_U1000"] == "20/20"
            dup = _f(s.get("duplicate_fraction_U1000_median"))
            ok &= dup <= (0.25 if kind == "variation" else 1.5 * _f(e["duplicate_fraction_U1000_median"]))
            ok &= _f(m["functional_novelty"]) >= 0.9 * _f(me["functional_novelty"])
        return ok

    def g5(arm):
        e, r = lrn.get(("P-EF200", "E3")), lrn.get(("P-EF200", arm))
        if e is None or r is None:
            return None
        return _f(r["recall_gap"]) <= 0.5 * _f(e["recall_gap"]) and _f(r["p_regen_best"]) >= 2 * _f(e["p_regen_best"])

    cand = {"S2": ("variation", [("S2", "U1"), ("S2", "S2-FROZEN")]),
            "S1-EAG": ("variation", [("S1-EAG", "U1")]),
            "S3-AHK": ("update", [("S3-AHK", "S3-DCGA")]),
            "S3-DCGA": ("update", []),
            "S5-A03": ("update", "E3"), "S5-A10": ("update", "E3")}
    res = {}
    for arm, (kind, iso) in cand.items():
        if arm not in mx["arms"]:
            continue
        g2v = g1(arm) if iso == "E3" else (all(g2(x, y) for x, y in iso) if iso else None)
        res[arm] = {"G1_quality_vs_E3": g1(arm), "G2_isolation": g2v, "G3_neutral_drift": g3(arm),
                    "G4_efficiency_diversity": g4(arm, kind), "G5_learning_CB1": g5(arm) if kind == "update" else "n/a"}
        req = [res[arm][k] for k in ("G1_quality_vs_E3", "G3_neutral_drift", "G4_efficiency_diversity")]
        if kind == "update":
            req.append(res[arm]["G5_learning_CB1"])
        if arm in ("S2", "S1-EAG", "S3-AHK", "S5-A03", "S5-A10"):
            req.append(res[arm]["G2_isolation"])
        res[arm]["passes_B1"] = all(v is True for v in req)
    # controls: report G1 only (they are not candidates)
    for arm in ("U1", "S2-FROZEN"):
        if arm in mx["arms"]:
            res[arm] = {"G1_quality_vs_E3 (control, informative only)": g1(arm),
                        "G3_neutral_drift": g3(arm) if arm in neu else "n/a"}
    with open(os.path.join(od, "gate_B1.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "gate"])
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
