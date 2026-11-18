"""Stage B1b campaign (docs/stages/stageB1b_design.md v2; record: docs/stages/stageB1b.md).

    python scripts/benchmarks/stageB1b_campaign.py audit_b1           # audit of the inherited B1 artefacts
    python scripts/benchmarks/stageB1b_campaign.py plan               # job list and counts (no run)
    python scripts/benchmarks/stageB1b_campaign.py freeze             # freeze.json (matrix, variants, reuse)
    python scripts/benchmarks/stageB1b_campaign.py verify_r1 [--jobs N]   # representative replay of reused runs
    python scripts/benchmarks/stageB1b_campaign.py run [--block lineB|neutral|lineA] [--jobs N]
    python scripts/benchmarks/stageB1b_campaign.py analyze            # CSVs, contrasts, CIs, classification

New runs go to data/benchmarks/runs/stageB1b/ (verification replays to runs/stageB1b/_verify/); reused B1 runs are
read from data/benchmarks/runs/stageB/ after their provenance is checked, never copied or re-written. Analyses go to
data/benchmarks/analysis/stageB1b/. Quality, mechanics and learning indicators are the unchanged Stage A / B1 code
(stageA_competitive.per_seed, stageB_campaign.mechanics / learning / contrasts); this script only adds the
reuse resolution, the bootstrap CI of the ratio of medians and the pre-registered classification rules.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import stageA_competitive as S  # noqa: E402
import stageB_campaign as SB  # noqa: E402

MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stageB1b_exploratory.yaml")
B1_MATRIX = os.path.join(ROOT, "benchmark_configs", "matrices", "stageB1_exploratory.yaml")
B1_ANALYSIS = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB", "stageB1_exploratory")
RUNS_B1 = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageB1b")
VERIFY = os.path.join(RUNS, "_verify")
FAILED = os.path.join(RUNS, "_failed_attempts")
OUT = os.path.join(ROOT, "data", "benchmarks", "analysis", "stageB1b")
ELO_PY = os.path.expanduser("~/miniconda3/envs/elo_lab/bin/python")


# ------------------------------------------------------------------------------------------ helpers --

def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_matrix(path=None):
    with open(path or MATRIX) as f:
        return yaml.safe_load(f)


def seeds(spec):
    return S.seed_list(spec)


def write_csv(path, rows):
    SB._write_csv(path, rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def null_concentration(K=5, F=5, genes=30, n=200000, seed=0, laplace=1.0):
    """Run-level concentration (1 - mean normalised entropy, stageA_learning_diagnostic definition) of the S5
    estimate q = (c + laplace) / (K + F laplace) when the K elites are i.i.d. uniform (no information, no drift)."""
    from stageA_learning_diagnostic import _entropy_norm
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    chunk = 20000
    for a in range(0, n, chunk):
        m = min(chunk, n - a)
        c = rng.multinomial(K, [1.0 / F] * F, size=(m, genes))
        q = (c + laplace) / (K + F * laplace)
        Pc = np.clip(q, 1e-12, 1)
        out[a:a + m] = 1 - (-(Pc * np.log(Pc)).sum(-1) / np.log(F)).mean(-1)
    # consistency with the diagnostic's estimator (same formula, one draw)
    assert abs(_entropy_norm(q[0]) - float((-(np.clip(q[0], 1e-12, 1) * np.log(np.clip(q[0], 1e-12, 1))).sum(-1)
                                            / np.log(F)).mean())) < 1e-12
    return out


def ratio_ci(x, y, level=0.95, B=10000, seed=0):
    """Percentile bootstrap CI of median(x)/median(y); independent resampling per arm (design §8)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    mx = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    my = np.median(y[rng.integers(0, len(y), (B, len(y)))], axis=1)
    r = mx / my
    a = (1 - level) / 2
    return float(np.median(x) / np.median(y)), float(np.quantile(r, a)), float(np.quantile(r, 1 - a))


def ratio_ci_bca(x, y, level=0.95, B=10000, seed=0):
    """BCa bootstrap CI of median(x)/median(y) on the log scale (sensitivity analysis only; the frozen rules use
    the percentile interval of ``ratio_ci``, whose coverage was checked by simulation: docs/stages/stageB1b.md)."""
    from scipy.stats import norm
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    mx = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    my = np.median(y[rng.integers(0, len(y), (B, len(y)))], axis=1)
    lr = np.log(mx / my)
    t = np.log(np.median(x) / np.median(y))
    z0 = norm.ppf(np.clip(np.mean(lr < t), 1e-6, 1 - 1e-6))
    jx = [np.log(np.median(np.delete(x, i)) / np.median(y)) for i in range(len(x))]
    jy = [np.log(np.median(x) / np.median(np.delete(y, i))) for i in range(len(y))]
    j = np.array(jx + jy)
    d = j.mean() - j
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5 + 1e-300)
    a = (1 - level) / 2
    qs = [norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))) for z in (norm.ppf(a), norm.ppf(1 - a))]
    lo, hi = np.exp(np.quantile(lr, qs))
    return float(np.exp(t)), float(lo), float(hi)


def diff_ci(x, y, level=0.95, B=10000, seed=0):
    """Percentile bootstrap CI of median(x) - median(y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    mx = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    my = np.median(y[rng.integers(0, len(y), (B, len(y)))], axis=1)
    d = mx - my
    a = (1 - level) / 2
    return float(np.median(x) - np.median(y)), float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


# ---------------------------------------------------------------------------------- run resolution --

def b1_reference():
    """Provenance of the B1 runs that B1b may reuse: digest and variant hashes recorded by B1."""
    with open(os.path.join(B1_ANALYSIS, "freeze.json")) as f:
        fz = json.load(f)
    b1 = load_matrix(B1_MATRIX)
    return fz, {s["variant"]: fz["variants"][arm] for arm, s in b1["arms"].items()}


def is_reused(mx, spec, seed):
    r = spec.get("reuse")
    return bool(r) and seed in seeds(mx["reuse"]["seeds"])


def run_dir(mx, spec, proto, seed, neutral=False):
    root = RUNS_B1 if is_reused(mx, spec, seed) else RUNS
    return os.path.join(root, proto, spec["variant"] + ("__neutral" if neutral else ""), f"seed_{seed:03d}")


def jobs(mx, block=None):
    """New runs only: (block, runner, protocol, variant, seed, neutral)."""
    out = []
    lb, la = mx["lineB"], mx["lineA"]
    if block in (None, "lineB"):
        for arm, spec in lb["arms"].items():
            for inst in mx["instances"].values():
                out += [("lineB", "engine", inst["protocol"], spec["variant"], s, False)
                        for s in seeds(lb["seeds"]) if not is_reused(mx, spec, s)]
    if block in (None, "neutral"):
        for arm in lb["neutral_arms"]:
            spec = lb["arms"][arm]
            out += [("neutral", "engine", mx["neutral_protocol"], spec["variant"], s, True)
                    for s in seeds(lb["seeds"]) if not is_reused(mx, spec, s)]
    if block in (None, "lineA"):
        for arm, spec in la["arms"].items():
            for inst in mx["instances"].values():
                out += [("lineA", spec.get("runner", "engine"), inst["protocol"], spec["variant"], s, False)
                        for s in seeds(la["seeds"]) if not is_reused(mx, spec, s)]
    # a run is listed once even if two lines share it (none do in v2; kept for safety)
    seen, uniq = set(), []
    for j in out:
        if j[1:] not in seen:
            seen.add(j[1:])
            uniq.append(j)
    return uniq


def verify_jobs(mx):
    v = mx["verify_r1"]
    out = []
    for var in v["variants"]:
        for inst in mx["instances"].values():
            out += [("verify", "engine", inst["protocol"], var, s, False) for s in v["seeds"]]
    for var in v["neutral_variants"]:
        out += [("verify", "engine", mx["neutral_protocol"], var, s, True) for s in v["seeds"]]
    return out


# ----------------------------------------------------------------------------------- execution --

def _log_attempt(rec):
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, "_attempts.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def _execute(job, root):
    block, runner, proto, variant, seed, neutral = job
    d = os.path.join(root, proto, variant + ("__neutral" if neutral else ""), f"seed_{seed:03d}")
    m = os.path.join(d, "run_meta.json")
    if os.path.exists(m):
        with open(m) as f:
            meta = json.load(f)
        if meta.get("status") == "ok":
            return job, "skip", meta.get("wall_time_s")
    last = None
    for attempt in (1, 2):                        # one retry for a transient failure, same configuration and seed
        if os.path.exists(d):                     # an incomplete directory is kept aside, never overwritten
            dest = os.path.join(FAILED, f"{proto}__{variant}{'__neutral' if neutral else ''}__s{seed:03d}__"
                                         f"{int(time.time() * 1000)}")
            os.makedirs(FAILED, exist_ok=True)
            shutil.move(d, dest)
        t0 = time.time()
        try:
            if runner == "elo_lab":
                p = subprocess.run([ELO_PY, "-W", "ignore", os.path.join(HERE, "elo_lab_adapter.py"),
                                    "--method", variant, "--mode", "campaign", "--seed", str(seed),
                                    "--protocol", proto, "--variant", variant, "--out", root],
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    raise RuntimeError(p.stderr[-2000:])
                with open(m) as f:
                    meta = json.load(f)
            else:
                from run_benchmark_search import run_one
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    meta = run_one(S.proto_path(proto), S.var_path(variant), seed, root, neutral_objectives=neutral)
            status = meta.get("status")
        except Exception as e:                    # noqa: BLE001 (recorded, retried once)
            status, last = "error", repr(e)[-2000:]
        _log_attempt({"job": list(job), "root": os.path.relpath(root, ROOT), "attempt": attempt, "status": status,
                      "error": last if status != "ok" else None, "seconds": round(time.time() - t0, 2)})
        if status == "ok":
            return job, "ok", meta.get("wall_time_s")
    return job, f"FAILED: {last}", None


def _exec_new(job):
    return _execute(job, RUNS)


def _exec_verify(job):
    return _execute(job, VERIFY)


def _pool(fn, js, n):
    bad = []
    with Pool(n) as pool:
        for i, (job, st, wt) in enumerate(pool.imap_unordered(fn, js)):
            if st not in ("ok", "skip"):
                bad.append((job, st))
                print("PROBLEM", job, st, flush=True)
            if (i + 1) % 50 == 0 or i + 1 == len(js):
                print(f"[{i + 1}/{len(js)}]", flush=True)
    return bad


# ----------------------------------------------------------------------------------- provenance --

def check_reused(mx):
    """Every reused run: status ok, B1 source digest, B1 variant hash equal to the current file, seed/protocol."""
    fz, vsha = b1_reference()
    digest = mx["reuse"]["source_digest"]
    problems, n = [], 0
    cells = []
    lb, la = mx["lineB"], mx["lineA"]
    for spec in lb["arms"].values():
        for inst in mx["instances"].values():
            cells += [(spec, inst["protocol"], s, False) for s in seeds(lb["seeds"]) if is_reused(mx, spec, s)]
    for arm in lb["neutral_arms"]:
        spec = lb["arms"][arm]
        cells += [(spec, mx["neutral_protocol"], s, True) for s in seeds(lb["seeds"]) if is_reused(mx, spec, s)]
    for spec in la["arms"].values():
        for inst in mx["instances"].values():
            cells += [(spec, inst["protocol"], s, False) for s in seeds(la["seeds"]) if is_reused(mx, spec, s)]
    done = set()
    for spec, proto, s, neu in cells:
        d = run_dir(mx, spec, proto, s, neu)
        if d in done:
            continue
        done.add(d)
        n += 1
        mp = os.path.join(d, "run_meta.json")
        if not os.path.exists(mp) or not os.path.exists(os.path.join(d, "eval_trace.npz")):
            problems.append(f"missing artefacts: {d}")
            continue
        with open(mp) as f:
            meta = json.load(f)
        if meta.get("status") != "ok":
            problems.append(f"status {meta.get('status')}: {d}")
        if meta["code"]["source_digest"] != digest:
            problems.append(f"digest {meta['code']['source_digest'][:8]}: {d}")
        if meta["seed"] != s or bool(meta.get("neutral_objectives")) != neu:
            problems.append(f"seed/neutral mismatch: {d}")
        if sha(S.var_path(spec["variant"])) != vsha.get(spec["variant"]):
            problems.append(f"variant file changed since B1: {spec['variant']}")
    return {"reused_runs_checked": n, "problems": sorted(set(problems))}


def cmd_freeze(a):
    mx = load_matrix()
    if mx.get("status") != "frozen":
        sys.exit("matrix not frozen")
    used = set(seeds(mx["lineB"]["seeds"])) | set(seeds(mx["lineA"]["seeds"])) | set(mx["verify_r1"]["seeds"])
    if used & set(seeds(mx["reserved_seeds"])):
        sys.exit("seeds intersect the reserved confirmation seeds")
    variants = sorted({s["variant"] for s in mx["lineB"]["arms"].values()} |
                      {s["variant"] for s in mx["lineA"]["arms"].values()})
    from benchmarks.provenance import code_state
    rec = {"matrix_sha256": sha(MATRIX),
           "variants": {v: sha(S.var_path(v)) for v in variants},
           "protocols": {p: sha(S.proto_path(p)) for p in sorted({i["protocol"] for i in mx["instances"].values()} |
                                                                     {mx["neutral_protocol"]})},
           "reuse": {"root": os.path.relpath(RUNS_B1, ROOT), "source_digest": mx["reuse"]["source_digest"],
                     "seeds": mx["reuse"]["seeds"], "b1_freeze_sha256": sha(os.path.join(B1_ANALYSIS, "freeze.json"))},
           "code_at_freeze": code_state(),
           "new_runs": len(jobs(mx)), "verify_runs": len(verify_jobs(mx))}
    chk = check_reused(mx)
    rec["reuse"]["check"] = chk
    os.makedirs(OUT, exist_ok=True)
    fz = os.path.join(OUT, "freeze.json")
    if os.path.exists(fz):
        with open(fz) as f:
            old = json.load(f)
        keep = ("matrix_sha256", "variants", "protocols", "reuse")
        if any(old[k] != rec[k] for k in keep if k != "reuse") or old["reuse"]["source_digest"] != rec["reuse"]["source_digest"]:
            sys.exit("matrix, variants or protocols changed since freeze.json was written")
        print("freeze.json already present and consistent")
    else:
        with open(fz, "w") as f:
            json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("matrix_sha256", "new_runs", "verify_runs")}, indent=1),
          json.dumps(chk, indent=1))
    if chk["problems"]:
        sys.exit(1)


def _check_frozen():
    mx = load_matrix()
    fz = os.path.join(OUT, "freeze.json")
    if mx.get("status") != "frozen" or not os.path.exists(fz):
        sys.exit("run `freeze` first")
    with open(fz) as f:
        rec = json.load(f)
    if rec["matrix_sha256"] != sha(MATRIX) or any(sha(S.var_path(v)) != h for v, h in rec["variants"].items()) \
            or any(sha(S.proto_path(p)) != h for p, h in rec["protocols"].items()):
        sys.exit("matrix, variants or protocols changed since freeze.json")
    if rec["reuse"]["check"]["problems"]:
        sys.exit("reused runs failed their provenance check")
    return mx


def cmd_plan(a):
    mx = load_matrix()
    js = jobs(mx)
    from collections import Counter
    c = Counter(j[0] for j in js)
    print(json.dumps({"new_runs_by_block": dict(c), "new_runs": len(js), "verify_runs": len(verify_jobs(mx)),
                      "total": len(js) + len(verify_jobs(mx))}, indent=1))


def cmd_run(a):
    mx = _check_frozen()
    if not os.path.exists(os.path.join(OUT, "verify_r1.json")) or not json.load(
            open(os.path.join(OUT, "verify_r1.json")))["identical"]:
        sys.exit("V-R1 has not passed: run verify_r1 first")
    js = jobs(mx, a.block)
    print(f"{len(js)} runs", flush=True)
    bad = _pool(_exec_new, js, a.jobs)
    print("done; problems:", len(bad))


def same_artifacts(da, db):
    """Bit identity of two runs: every eval_trace array, final archive, PMF history."""
    diffs = []
    za, zb = np.load(os.path.join(da, "eval_trace.npz")), np.load(os.path.join(db, "eval_trace.npz"))
    if sorted(za.files) != sorted(zb.files):
        diffs.append("trace keys")
    for k in za.files:
        if k in zb.files and not np.array_equal(za[k], zb[k]):
            diffs.append(f"trace:{k}")
    ma, mb = json.load(open(os.path.join(da, "run_meta.json"))), json.load(open(os.path.join(db, "run_meta.json")))
    for k in ("final_archive", "counters", "effective_parameters"):
        if ma.get(k) != mb.get(k):
            diffs.append(f"meta:{k}")
    from tests.benchmarks._helpers import load_qnas_data
    pa, pb = load_qnas_data(da), load_qnas_data(db)
    if sorted(pa) != sorted(pb) or any(not np.array_equal(pa[g]["net_probs"], pb[g]["net_probs"]) for g in pa):
        diffs.append("pmf history")
    return diffs


def cmd_verify_r1(a):
    mx = _check_frozen()
    js = verify_jobs(mx)
    bad = _pool(_exec_verify, js, a.jobs)
    res = {"runs": len(js), "execution_problems": [str(b) for b in bad], "comparisons": []}
    ok = not bad
    for _, _, proto, var, s, neu in js:
        tag = var + ("__neutral" if neu else "")
        dv = os.path.join(VERIFY, proto, tag, f"seed_{s:03d}")
        do = os.path.join(RUNS_B1, proto, tag, f"seed_{s:03d}")
        diffs = same_artifacts(do, dv) if os.path.exists(dv) else ["not run"]
        ok &= not diffs
        res["comparisons"].append({"protocol": proto, "variant": tag, "seed": s, "identical": not diffs, "diffs": diffs})
    from benchmarks.provenance import code_state
    res["code"] = code_state()
    res["identical"] = bool(ok)
    with open(os.path.join(OUT, "verify_r1.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("V-R1 identical:", ok, f"({sum(c['identical'] for c in res['comparisons'])}/{len(js)})")
    if not ok:
        sys.exit(1)


# -------------------------------------------------------------------------------------- audit --

def _igd_plus_indep(F_min, front, ideal, nadir):
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    A = (F_min - ideal) / span
    Z = (front - ideal) / span
    nd = np.ones(len(A), bool)
    for i in range(len(A)):
        if np.any(np.all(A <= A[i], axis=1) & np.any(A < A[i], axis=1)):
            nd[i] = False
    A = A[nd]
    d = np.sqrt((np.maximum(A[None, :, :] - Z[:, None, :], 0) ** 2).sum(-1)).min(1)
    return float(d.mean())


def _hv2_indep(F_min, ideal, nadir, ref_point, hv_star):
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    A = (F_min - ideal) / span
    A = A[np.all(A < ref_point, axis=1)]
    if len(A) == 0:
        return 0.0
    A = A[np.argsort(A[:, 0], kind="stable")]
    hv, best2 = 0.0, ref_point[1]
    for i, p in enumerate(A):
        if p[1] < best2:
            nxt = ref_point[0]
            hv += (nxt - p[0]) * (best2 - p[1])
            best2 = p[1]
    return hv / hv_star


def _first_distinct_indep(rows, F, u):
    seen, idx = set(), []
    for k, r in enumerate(rows.tolist()):
        if r not in seen:
            seen.add(r)
            idx.append(k)
            if len(idx) == u:
                return F[idx], k + 1
    return None, None


def cmd_audit_b1(a):
    """Audit of the inherited B1 artefacts (no run is re-executed)."""
    b1 = load_matrix(B1_MATRIX)
    fz, vsha = b1_reference()
    rep = {"checks": {}, "discrepancies": []}
    # 1 integrity / provenance of the 600 runs
    seeds_b1 = seeds(b1["seeds"])
    cells = [(spec["variant"], i["protocol"], False) for spec in b1["arms"].values() for i in b1["instances"].values()]
    cells += [(b1["arms"][arm]["variant"], b1["neutral_protocol"], True) for arm in b1["neutral_arms"]]
    n, bad, digests = 0, [], set()
    for var, proto, neu in cells:
        vdoc = yaml.safe_load(open(S.var_path(var)))
        for s in seeds_b1:
            d = os.path.join(RUNS_B1, proto, var + ("__neutral" if neu else ""), f"seed_{s:03d}")
            n += 1
            try:
                meta = json.load(open(os.path.join(d, "run_meta.json")))
                z = np.load(os.path.join(d, "eval_trace.npz"))
                c = meta["counters"] if isinstance(meta["counters"], dict) else None
                digests.add(meta["code"]["source_digest"])
                cond = [meta["status"] == "ok", meta["seed"] == s, bool(meta["neutral_objectives"]) == neu,
                        meta["variant"].get("stageB") == vdoc.get("stageB"),
                        meta["variant"]["name"] == vdoc["name"],
                        meta["effective_parameters"].get("stageB") == vdoc.get("stageB"),
                        len(z["row"]) == (c["evaluation_requests"] if c else len(z["row"])),
                        len(z["row"]) <= 2000]
                if not neu:
                    cond.append(len(np.unique(z["row"])) >= 1000)
                if not all(cond):
                    bad.append((d, cond))
            except Exception as e:  # noqa: BLE001
                bad.append((d, repr(e)))
    rep["checks"]["runs"] = {"n": n, "problems": [str(b) for b in bad][:20], "n_problems": len(bad),
                             "source_digests": sorted(digests)}
    # 2 configuration hashes
    rep["checks"]["matrix_and_variants_vs_freeze"] = {
        "matrix": sha(B1_MATRIX) == fz["matrix_sha256"],
        "variants": all(sha(S.var_path(v)) == h for v, h in vsha.items())}
    # 3 independent recomputation of IGD+ and HV ratio from the traces
    ps = read_csv(os.path.join(B1_ANALYSIS, "per_seed.csv"))
    worst = {"igd_plus": 0.0, "hv_ratio": 0.0}
    refs = {}
    for r in ps:
        inst = r["instance"]
        ispec = b1["instances"][inst]
        if inst not in refs:
            refs[inst] = json.load(open(os.path.join(ROOT, "data", "benchmarks", "references",
                                                     ispec["reference"] + ".json")))
        ref = refs[inst]
        front, ideal, nadir = (np.asarray(ref[k], float) for k in ("front", "ideal", "nadir"))
        d = os.path.join(RUNS_B1, ispec["protocol"], r["variant"], f"seed_{int(r['seed']):03d}")
        z = np.load(os.path.join(d, "eval_trace.npz"))
        F = np.asarray(z["objectives"], float).copy()
        for j, sense in enumerate(z["objective_senses"]):
            if str(sense) == "max":
                F[:, j] = -F[:, j]
        for u in (100, 250, 1000):
            Fu, need = _first_distinct_indep(z["row"], F, u)
            if Fu is None:
                continue
            ig = _igd_plus_indep(Fu, front, ideal, nadir)
            hv = _hv2_indep(Fu, ideal, nadir, np.asarray(ref["ref_point"], float), ref["hv_star"])
            worst["igd_plus"] = max(worst["igd_plus"], abs(ig - float(r[f"igd_plus_U{u}"])))
            worst["hv_ratio"] = max(worst["hv_ratio"], abs(hv - float(r[f"hv_ratio_U{u}"])))
            if int(float(r[f"requests_to_U{u}"])) != need:
                rep["discrepancies"].append(f"requests_to_U{u} {d}")
    rep["checks"]["independent_indicators_max_abs_diff"] = worst
    # 4 independent recomputation of medians, ratios, Mann-Whitney, Holm and A12
    from scipy.stats import mannwhitneyu
    con = read_csv(os.path.join(B1_ANALYSIS, "contrasts.csv"))
    val = {}
    for r in ps:
        for u in (100, 250, 1000):
            for m in ("igd_plus", "hv_ratio"):
                val.setdefault((r["instance"], r["arm"], m, u), {})[int(r["seed"])] = float(r[f"{m}_U{u}"])
    worst_c = {"p": 0.0, "p_holm": 0.0, "ratio": 0.0, "a12": 0.0}
    blocks = {}
    for r in con:
        if r.get("status") != "tested":
            continue
        x = np.array(list(val[(r["instance"], r["a"], r["metric"], int(r["U"]))].values()))
        y = np.array(list(val[(r["instance"], r["b"], r["metric"], int(r["U"]))].values()))
        p = mannwhitneyu(x, y, alternative="two-sided").pvalue
        lower = r["metric"] == "igd_plus"
        gt = (x[:, None] < y[None, :]) if lower else (x[:, None] > y[None, :])
        a12v = (gt.sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y))
        worst_c["p"] = max(worst_c["p"], abs(p - float(r["p"])))
        worst_c["ratio"] = max(worst_c["ratio"], abs(np.median(x) / np.median(y) - float(r["ratio_medians"])))
        worst_c["a12"] = max(worst_c["a12"], abs(a12v - float(r["a12_a_better"])))
        blocks.setdefault((r["family"], r["instance"], r["metric"]), []).append((p, float(r["p_holm"])))
    for blk in blocks.values():
        ps_ = np.array([b[0] for b in blk])
        order = np.argsort(ps_)
        m = len(ps_)
        adj = np.empty(m)
        run = 0.0
        for k, i in enumerate(order):
            run = max(run, min(1.0, (m - k) * ps_[i]))
            adj[i] = run
        worst_c["p_holm"] = max(worst_c["p_holm"], float(np.max(np.abs(adj - np.array([b[1] for b in blk])))))
    rep["checks"]["independent_statistics_max_abs_diff"] = worst_c
    # 5 summary medians used by stageB.md (IGD+ U250/U1000, duplicates U1000)
    summ = {(r["instance"], r["arm"]): r for r in read_csv(os.path.join(B1_ANALYSIS, "summary.csv"))}
    med = {}
    for (inst, arm, m, u), dct in val.items():
        if m == "igd_plus" and u in (250, 1000):
            med[f"{inst}|{arm}|U{u}"] = round(float(np.median(list(dct.values()))), 4)
    for (inst, arm), r in summ.items():
        med[f"{inst}|{arm}|dup1000"] = round(float(r["duplicate_fraction_U1000_median"]), 3)
    rep["recomputed_medians"] = med
    # 6 learning / neutral CSV re-derivation (same code, scratch output) for a deterministic subset
    rep["checks"]["learning_rederivation"] = _rederive_learning(b1)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "audit_b1.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep["checks"], indent=1))
    print("discrepancies:", rep["discrepancies"][:10])


def _rederive_learning(b1):
    """Recompute the learning metrics of 2 seeds per MoQ-NAS arm (informative P-EF200 and neutral) with the B1 code
    and compare with the stored CSVs (detects stale or hand-edited CSVs)."""
    import stageA_learning_competitive as LC  # noqa: F401  (patch of pmf_audit.load_run, as in B1)
    from benchmarks import pmf_audit as A
    from pmf_historical_audit import protocol_context
    from stageA_learning_diagnostic import analyze
    stored = {(r["arm"], r["instance"], int(r["seed"])): r for r in read_csv(os.path.join(B1_ANALYSIS,
                                                                                         "learning_per_seed.csv"))}
    stored_n = {(r["arm"], int(r["seed"])): r for r in read_csv(os.path.join(B1_ANALYSIS, "neutral_per_seed.csv"))}
    keys = ("recall_gap", "p_regen_best", "concentration", "own_dir_lift", "misplaced_share")
    worst, n = 0.0, 0
    ctx = protocol_context(b1["instances"]["P-EF200"]["reference"])
    for arm in b1["neutral_arms"]:
        var = b1["arms"][arm]["variant"]
        for s in (21, 40):
            d = os.path.join(RUNS_B1, b1["instances"]["P-EF200"]["protocol"], var, f"seed_{s:03d}")
            r = analyze(d, ctx)
            for k in keys:
                a_, b_ = fnum(r.get(k)), fnum(stored[(arm, "P-EF200", s)].get(k))
                if a_ is not None and b_ is not None:
                    worst = max(worst, abs(a_ - b_))
            n += 1
            base = A.load_run

            def trunc(dd, _b=base):
                run = _b(dd)
                run.gens = [g for g in run.gens if g <= int(b1["neutral_generation"])]
                return run
            A.load_run = trunc
            try:
                r = analyze(os.path.join(RUNS_B1, b1["neutral_protocol"], var + "__neutral", f"seed_{s:03d}"), ctx)
            finally:
                A.load_run = base
            for k in keys:
                a_, b_ = fnum(r.get(k)), fnum(stored_n[(arm, s)].get(k))
                if a_ is not None and b_ is not None:
                    worst = max(worst, abs(a_ - b_))
            n += 1
    return {"runs": n, "max_abs_diff": worst}


# ----------------------------------------------------------------------------------- analysis --

def _fake(mx, arms, seed_spec):
    return {"instances": mx["instances"], "arms": arms, "seeds": seed_spec, "budget": mx["budget"],
            "neutral_protocol": mx["neutral_protocol"], "neutral_generation": mx["neutral_generation"],
            "contrast_metrics": mx["contrast_metrics"], "contrast_cuts": mx["contrast_cuts"]}


def quality(mx, arms, seed_spec):
    rows, refs = [], {}
    ss = seeds(seed_spec)
    for arm, spec in arms.items():
        for inst, ispec in mx["instances"].items():
            # group seeds by the root they live in (reused B1 runs vs new runs)
            groups = {}
            for s in ss:
                groups.setdefault(RUNS_B1 if is_reused(mx, spec, s) else RUNS, []).append(s)
            for root, sl in groups.items():
                lo, hi = min(sl), max(sl)
                assert sl == list(range(lo, hi + 1))
                S.RUNS = root
                sub = {"budget": mx["budget"], "instances": {inst: ispec}, "arms": {arm: {"variant": spec["variant"]}},
                       "seeds": f"{lo}-{hi}"}
                r, rf = S.per_seed(sub)
                if len(r) != len(sl):
                    raise RuntimeError(f"incomplete cell {arm} {inst} {lo}-{hi}: {len(r)} rows")
                rows += r
                refs.update(rf)
    S.RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA")
    return rows, refs


def add_ratio_ci(con, rows, level, B, seed):
    vals = {}
    for r in rows:
        vals.setdefault((r["instance"], r["arm"]), []).append(r)
    for c in con:
        if c.get("status") != "tested":
            continue
        key = f"{c['metric']}_U{c['U']}"
        x = [float(r[key]) for r in vals[(c["instance"], c["a"])]]
        y = [float(r[key]) for r in vals[(c["instance"], c["b"])]]
        _, lo, hi = ratio_ci(x, y, level, B, seed)
        c[f"ratio_ci{int(level * 100)}_lo"], c[f"ratio_ci{int(level * 100)}_hi"] = lo, hi
    return con


def _get(con, fam, inst, a_, b_, u, metric="igd_plus"):
    for r in con:
        if (r["family"], r["instance"], r["a"], r["b"], int(r["U"]), r["metric"]) == (fam, inst, a_, b_, u, metric):
            return r
    raise KeyError((fam, inst, a_, b_, u, metric))


def classify_quality(con, fam, a_, b_, primary="P-EF200", replication="P-EF12"):
    """Design v2 §10.2 (IGD+, lower is better)."""
    p1000, p250 = _get(con, fam, primary, a_, b_, 1000), _get(con, fam, primary, a_, b_, 250)
    r1000 = _get(con, fam, replication, a_, b_, 1000)
    rp, rp250, rr = float(p1000["ratio_medians"]), float(p250["ratio_medians"]), float(r1000["ratio_medians"])
    sig_p = float(p1000["p_holm"]) < 0.05
    rep_worse = float(r1000["p_holm"]) < 0.05 and rr > 1
    supported = rp <= 0.95 and sig_p and rp250 <= 1.00 and rr <= 1.05 and not rep_worse
    if supported:
        cls = "apoyado y replicado" if (rr <= 0.95 and float(r1000["p_holm"]) < 0.05) else "apoyado"
    elif float(p1000["ratio_ci95_lo"]) > 0.95:
        cls = "contradicho"
    else:
        cls = "no concluyente"
    return {"class": cls, "P-EF200_r1000": rp, "P-EF200_ci95": [float(p1000["ratio_ci95_lo"]),
                                                                    float(p1000["ratio_ci95_hi"])],
            "P-EF200_p_holm_1000": float(p1000["p_holm"]), "P-EF200_a12_1000": float(p1000["a12_a_better"]),
            "P-EF200_r250": rp250, "P-EF200_p_holm_250": float(p250["p_holm"]),
            "P-EF12_r1000": rr, "P-EF12_ci95": [float(r1000["ratio_ci95_lo"]), float(r1000["ratio_ci95_hi"])],
            "P-EF12_p_holm_1000": float(r1000["p_holm"])}


def classify_lineA(con, comp, B, seed, rows):
    p = _get(con, "LA", "P-EF200", "U1", comp, 1000)
    q = _get(con, "LA", "P-EF12", "U1", comp, 1000)
    r, rq = float(p["ratio_medians"]), float(q["ratio_medians"])
    x = [float(t["igd_plus_U1000"]) for t in rows if t["instance"] == "P-EF200" and t["arm"] == "U1"]
    y = [float(t["igd_plus_U1000"]) for t in rows if t["instance"] == "P-EF200" and t["arm"] == comp]
    _, lo99, hi99 = ratio_ci(x, y, 0.99, B, seed)
    sig, sigq = float(p["p_holm"]) < 0.05, float(q["p_holm"]) < 0.05
    ni = hi99 < 1.10
    if sig and r < 1 and not (sigq and rq > 1):
        cls = "superior"
    elif sig and r > 1:
        cls = "inferior"
    elif ni:
        cls = "no inferior (margen 10 %)"
    else:
        cls = "sin diferencias estadísticamente detectables"
    return {"class": cls, "non_inferior_10pct": ni, "P-EF200_r1000": r, "P-EF200_ci99": [lo99, hi99],
            "P-EF200_ci95": [float(p["ratio_ci95_lo"]), float(p["ratio_ci95_hi"])],
            "P-EF200_p_holm": float(p["p_holm"]), "P-EF200_a12": float(p["a12_a_better"]),
            "P-EF12_r1000": rq, "P-EF12_p_holm": float(q["p_holm"])}


def cmd_analyze(a):
    mx = _check_frozen()
    os.makedirs(OUT, exist_ok=True)
    bs = mx["bootstrap"]
    lb, la = mx["lineB"], mx["lineA"]
    SB.run_dir = lambda spec, proto, seed, neutral=False: run_dir(mx, spec, proto, seed, neutral)
    res = {}
    # ---- quality
    rowsB, refs = quality(mx, lb["arms"], lb["seeds"])
    rowsA, _ = quality(mx, la["arms"], la["seeds"])
    write_csv(os.path.join(OUT, "lineB_per_seed.csv"), rowsB)
    write_csv(os.path.join(OUT, "lineA_per_seed.csv"), rowsA)
    write_csv(os.path.join(OUT, "lineB_summary.csv"),
              S.summarize(rowsB, {"instances": mx["instances"], "arms": lb["arms"], "budget": mx["budget"]}))
    write_csv(os.path.join(OUT, "lineA_summary.csv"),
              S.summarize(rowsA, {"instances": mx["instances"], "arms": la["arms"], "budget": mx["budget"]}))
    famB = {k: v for k, v in mx["families"].items() if k in ("P1", "P2", "S1", "S2")}
    famA = {k: v for k, v in mx["families"].items() if k in ("LA", "CTX")}
    conB = SB.contrasts(rowsB, dict(_fake(mx, lb["arms"], lb["seeds"]), contrast_families=famB))
    conA = SB.contrasts(rowsA, dict(_fake(mx, la["arms"], la["seeds"]), contrast_families=famA))
    conB = add_ratio_ci(conB, rowsB, 0.95, bs["replicates"], bs["seed"])
    conA = add_ratio_ci(conA, rowsA, 0.95, bs["replicates"], bs["seed"])
    write_csv(os.path.join(OUT, "lineB_contrasts.csv"), conB)
    write_csv(os.path.join(OUT, "lineA_contrasts.csv"), conA)
    # ---- mechanics and learning (line B: MoQ-NAS arms)
    fB = _fake(mx, lb["arms"], lb["seeds"])
    mech = SB.mechanics(fB, refs)
    write_csv(os.path.join(OUT, "lineB_mechanics_per_seed.csv"), mech)
    mk = ["success_rate", "hamming_median", "near_le1", "archive_final", "first_front_hit_U", "functional_novelty"]
    write_csv(os.path.join(OUT, "lineB_mechanics_medians.csv"), SB._medians(mech, mk))
    lk = ["elite_life", "recall_now", "recall_ml", "recall_gap", "recall_past10", "p_regen_best", "concentration",
          "own_dir_lift", "misplaced_share", "jsd_pmf", "distinct_geno", "distinct_func", "front_mass_last",
          "entropy_last", "op_persistence"]
    lrn = SB.learning(fB)
    write_csv(os.path.join(OUT, "lineB_learning_per_seed.csv"), lrn)
    write_csv(os.path.join(OUT, "lineB_learning_medians.csv"), SB._medians(lrn, lk))
    neu = SB.learning(dict(fB, neutral_arms=lb["neutral_arms"]), neutral=True)
    write_csv(os.path.join(OUT, "neutral_per_seed.csv"), neu)
    write_csv(os.path.join(OUT, "neutral_medians.csv"), SB._medians(neu, lk))
    # ---- origin of the archive (feedback variation -> archive -> elites)
    orig = archive_origin(mx, lb, refs)
    write_csv(os.path.join(OUT, "lineB_archive_origin.csv"), orig)
    res = evaluate(mx, rowsB, rowsA, conB, conA, mech, lrn, neu, orig)
    with open(os.path.join(OUT, "results_B1b.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res["hypotheses"], indent=1, default=float))


def archive_origin(mx, lb, refs):
    """Share of the non-dominated set of the first 1000 distinct architectures (P-EF200 and P-EF12) whose first
    evaluation came from a variation child (generation >= 1, position < round(rho R) Nq) vs a PMF draw."""
    out = []
    for inst, ispec in mx["instances"].items():
        for arm, spec in lb["arms"].items():
            for s in seeds(lb["seeds"]):
                d = run_dir(mx, spec, ispec["protocol"], s)
                z = np.load(os.path.join(d, "eval_trace.npz"))
                F = S.to_min(z["objectives"], z["objective_senses"])
                seen, idx = set(), []
                for k, r in enumerate(z["row"].tolist()):
                    if r not in seen:
                        seen.add(r)
                        idx.append(k)
                        if len(idx) == 1000:
                            break
                idx = np.array(idx)
                Fi = F[idx]
                nd = np.array([not np.any(np.all(Fi <= f, axis=1) & np.any(Fi < f, axis=1)) for f in Fi])
                var = (z["generation"][idx] >= 1) & (z["position"][idx] < 10)
                has_var = "variation" in (yaml.safe_load(open(S.var_path(spec["variant"]))).get("stageB") or {})
                out.append({"instance": inst, "arm": arm, "seed": s,
                            "share_distinct_from_variation_slots": float(var.mean()) if has_var else 0.0,
                            "share_front_from_variation_slots": float(var[nd].mean()) if has_var else 0.0,
                            "nd_size": int(nd.sum())})
    return out


def evaluate(mx, rowsB, rowsA, conB, conA, mech, lrn, neu, orig):
    lb = mx["lineB"]
    bs = mx["bootstrap"]
    res = {"hypotheses": {}, "quality": {}, "neutral": {}, "efficiency": {}, "lineA": {}, "learning": {}}
    # quality contrasts
    q = {"P1": classify_quality(conB, "P1", "B6", "B5"), "P2": classify_quality(conB, "P2", "B5", "B2"),
         "S1": classify_quality(conB, "S1", "B6", "B4"), "S2a": classify_quality(conB, "S2", "B2", "B1"),
         "S2b": classify_quality(conB, "S2", "B4", "B3")}
    res["quality"] = q
    # neutral: E1 excess over the null, E2 (N1), E3 misleading signal
    null = null_concentration()
    nmean, nq95, nq99 = float(null.mean()), float(np.quantile(null, 0.95)), float(np.quantile(null, 0.99))
    by = {}
    for r in neu:
        by.setdefault(r["arm"], []).append(r)
    e1 = {}
    for arm, rs in by.items():
        c = np.array([float(r["concentration"]) for r in rs])
        m, lo, hi = diff_ci(c, np.zeros(1) + nmean, 0.95, bs["replicates"], bs["seed"])
        e1[arm] = {"n": len(c), "concentration_median": float(np.median(c)), "excess_median": m,
                   "excess_ci95": [lo, hi], "share_above_null_q99": float(np.mean(c > nq99)),
                   "own_dir_lift_median": float(np.median([float(r["own_dir_lift"]) for r in rs]))}
    res["neutral"]["null"] = {"mean": nmean, "sd": float(null.std()), "q95": nq95, "q99": nq99}
    res["neutral"]["E1"] = e1
    from scipy.stats import mannwhitneyu
    from benchmarks.diagnostics import holm
    e2 = {}
    pairs = mx["families"]["N1"]
    ps = []
    for a_, b_ in pairs:
        x = [float(r["concentration"]) for r in by[a_.rstrip("n")]]
        y = [float(r["concentration"]) for r in by[b_.rstrip("n")]]
        d, lo, hi = diff_ci(x, y, 0.95, bs["replicates"], bs["seed"])
        p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
        ps.append(p)
        e2[a_] = {"vs": b_, "d_median": d, "ci95": [lo, hi], "p": p}
    for (a_, _), ph in zip(pairs, holm(ps)):
        e = e2[a_]
        e["p_holm"] = float(ph)
        marg = mx["criteria"]["E2_margin"]
        e["class"] = ("apoyado (sin concentración adicional)" if e["ci95"][1] <= marg else
                      "contradicho (concentración adicional)" if (e["d_median"] > marg and ph < 0.05) else
                      "no concluyente")
    res["neutral"]["E2"] = e2
    lrnB = {}
    for r in lrn:
        lrnB.setdefault((r["instance"], r["arm"]), []).append(r)
    e3 = {}
    lift_ref = e1["B1"]["own_dir_lift_median"]
    for arm in ("B5", "B6", "B2"):
        mis = [fnum(r["misplaced_share"]) for r in lrnB[("P-EF200", arm)]]
        mis = float(np.median([m for m in mis if m is not None]))
        a_ = e1[arm]["own_dir_lift_median"] > mx["criteria"]["E3_lift_factor"] * lift_ref
        b_ = mis > mx["criteria"]["E3_misplaced"]
        e3[arm] = {"neutral_own_dir_lift": e1[arm]["own_dir_lift_median"], "E3n_lift": lift_ref,
                   "misplaced_share_P-EF200": mis, "a_apparent_useful_mass": bool(a_), "b_misplaced": bool(b_),
                   "misleading": bool(a_ or b_)}
    res["neutral"]["E3"] = e3
    # efficiency / diversity C4
    n_b = len(seeds(lb["seeds"]))
    mechB = {}
    for r in mech:
        mechB.setdefault((r["instance"], r["arm"]), []).append(r)
    c4 = {}
    for arm in lb["arms"]:
        ok = True
        det = {}
        for inst in mx["instances"]:
            rs = [r for r in rowsB if r["instance"] == inst and r["arm"] == arm]
            reached = sum(int(r["reached_U1000"]) for r in rs)
            req = [float(r["requests_to_U1000"]) for r in rs if r["requests_to_U1000"] != ""]
            fn = float(np.median([r["functional_novelty"] for r in mechB[(inst, arm)]]))
            fn3 = float(np.median([r["functional_novelty"] for r in mechB[(inst, "B1")]]))
            okk = reached == n_b and max(req) <= 2000 and fn >= 0.9 * fn3
            ok &= okk
            det[inst] = {"reached": f"{reached}/{n_b}", "requests_to_U1000_median": float(np.median(req)),
                         "requests_to_U1000_max": float(max(req)),
                         "wall_time_median": float(np.median([float(r["wall_time_s"]) for r in rs])),
                         "functional_novelty": fn, "functional_novelty_E3": fn3, "ok": bool(okk)}
        c4[arm] = {"ok": bool(ok), **det}
    res["efficiency"] = c4
    # line A
    for comp in mx["families"]["LA"]["b"]:
        res["lineA"][comp] = classify_lineA(conA, comp, bs["replicates"], bs["seed"], rowsA)
    ctx = _get(conA, "CTX", "P-EF200", "E6", "U1", 1000)
    res["lineA"]["CTX_E6_vs_U1"] = {"P-EF200_r1000": float(ctx["ratio_medians"]), "p_holm": float(ctx["p_holm"]),
                                    "ci95": [float(ctx["ratio_ci95_lo"]), float(ctx["ratio_ci95_hi"])]}
    # learning medians (for the report)
    keys = ("recall_now", "recall_ml", "recall_gap", "p_regen_best", "concentration", "own_dir_lift",
            "misplaced_share")
    for (inst, arm), rs in lrnB.items():
        res["learning"][f"{inst}|{arm}"] = {k: float(np.nanmedian([fnum(r[k]) if fnum(r[k]) is not None else np.nan
                                                                    for r in rs])) for k in keys}
    # sensitivity: BCa intervals for the decision cells (the frozen rules use the percentile interval)
    sens = {}
    vb = {}
    for r in rowsB:
        vb.setdefault((r["instance"], r["arm"]), []).append(float(r["igd_plus_U1000"]))
    for tag, (a_, b_) in {"P1": ("B6", "B5"), "P2": ("B5", "B2"), "S1": ("B6", "B4"), "S2a": ("B2", "B1"),
                          "S2b": ("B4", "B3")}.items():
        for inst in mx["instances"]:
            r, lo, hi = ratio_ci_bca(vb[(inst, a_)], vb[(inst, b_)], 0.95, bs["replicates"], bs["seed"])
            sens[f"{tag}|{inst}|U1000"] = {"ratio": r, "bca95": [lo, hi]}
    va = {}
    for r in rowsA:
        va.setdefault((r["instance"], r["arm"]), []).append(float(r["igd_plus_U1000"]))
    for comp in mx["families"]["LA"]["b"]:
        r, lo, hi = ratio_ci_bca(va[("P-EF200", "U1")], va[("P-EF200", comp)], 0.99, bs["replicates"], bs["seed"])
        sens[f"LA|U1/{comp}|P-EF200|U1000"] = {"ratio": r, "bca99": [lo, hi]}
    res["sensitivity_bca"] = sens
    res["archive_origin"] = {}
    for r in orig:
        res["archive_origin"].setdefault(f"{r['instance']}|{r['arm']}", []).append(r["share_front_from_variation_slots"])
    res["archive_origin"] = {k: float(np.median(v)) for k, v in res["archive_origin"].items()}
    # hypotheses
    H = res["hypotheses"]
    H["HB1 (B6 vs B5)"] = q["P1"]["class"]
    H["HB2 (B5 vs B2)"] = q["P2"]["class"]
    H["HB3 (B6 vs B4)"] = q["S1"]["class"]
    H["HB4 (B2 vs B1)"] = q["S2a"]["class"]
    # HB5 states the absence of an S2 advantage under E3: supported when an improvement >= 5 % is excluded
    hb5 = q["S2b"]["class"]
    H["HB5 (B4 vs B3: S2 no mejor que U1 con E3)"] = ("apoyada" if hb5 == "contradicho" else
                                                       "contradicha" if hb5.startswith("apoyado") else "no concluyente")
    e2c = [e2[k]["class"] for k in e2]
    mis = any(e3[k]["misleading"] for k in ("B5", "B6"))
    H["HB6 (estabilidad B5n/B6n)"] = ("contradicha" if (mis or any(c.startswith("contradicho") for c in e2c)) else
                                     "apoyada" if all(c.startswith("apoyado") for c in e2c) else "no concluyente")
    H["HA (U1 vs competidores)"] = {k: v["class"] for k, v in res["lineA"].items() if k != "CTX_E6_vs_U1"}
    # scenario (§10.7)
    p1s, p2s = q["P1"]["class"].startswith("apoyado"), q["P2"]["class"].startswith("apoyado")
    lineA_fav = any(v["class"] in ("superior", "no inferior (margen 10 %)") for k, v in res["lineA"].items()
                    if k != "CTX_E6_vs_U1")

    def unstable(arm):
        return e2[arm + "n"]["class"].startswith("contradicho") or e3[arm]["misleading"] or not c4[arm]["ok"]

    def stable(arm):
        return e2[arm + "n"]["class"].startswith("apoyado") and not e3[arm]["misleading"] and c4[arm]["ok"]
    if p1s and stable("B6"):
        scen = "B"
    elif (p1s and unstable("B6")) or (p2s and unstable("B5")):
        scen = "C"
    elif (p2s or lineA_fav) and not p1s:
        scen = "A"
    elif p1s:
        scen = "B incompleto (P1 apoyado; estabilidad no concluyente)"
    else:
        scen = "ninguno (sin mejora apoyada)"
    res["confirmation_candidates"] = {
        arm: bool(cond and stable(arm)) for arm, cond in (("B6", p1s), ("B5", p2s))}
    res["scenario"] = scen
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit_b1", "plan", "freeze", "verify_r1", "run", "analyze"])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--block", choices=["lineB", "neutral", "lineA"], default=None)
    a = ap.parse_args()
    {"audit_b1": cmd_audit_b1, "plan": cmd_plan, "freeze": cmd_freeze, "verify_r1": cmd_verify_r1, "run": cmd_run,
     "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
