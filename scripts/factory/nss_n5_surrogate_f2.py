"""S2 modeling of the F2 surrogate (plan v2 §5-§6): fit the candidates on TRAIN, choose on VALIDATION, leave-one-family-out on
train+val, learning curve and its stop rule. The sealed test is never read: the labels come only from the merged S2 directory
(roles train / val) and from the calibration architectures without an F3 label; any C004 or F3 architecture in them stops the
run. The F1 surrogate behind the multifidelity feature uses the F1 TRAIN rows only. Acceptance criteria on the test (and A8)
are NOT computed here. Refuses to overwrite its output.

``--stage s3`` (S3 addendum §3): adds the merged S3 labels (random block: train + val; active block C005: train only), keeps the
sealed front test out as well, and reports the learning curve on all of train+val and on the random part alone (informative)
plus the selected model on the S2 validation rows. The default stage is s2, unchanged.

    python scripts/factory/nss_n5_surrogate_f2.py [--stage s2|s3] [--out PATH]
"""
import argparse
import glob
import json
import os
import pickle
import sys
import warnings

import numpy as np
from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.catalog.selection import dominant_family
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import f2 as F
from benchmark_factory.surrogate import models as M
from benchmark_factory.surrogate.features import feature_names, featurize
from nss_n5_f2_noise_analysis import percent
import nss_n5_f2_s2_shard as S

F1_FILES = ("n4_catalog_c10.json", "n5_c003_f1_c10.json")
F1_HGB = {"learning_rate": 0.06, "max_iter": 700, "max_leaf_nodes": 8, "min_samples_leaf": 10, "l2_regularization": 0.0}  # version 1


def f1_train_rows(files):
    """{arch_id: accuracy} of the F1 TRAIN role only: the other roles are dropped before their accuracy is touched."""
    return {r["arch_id"]: r["acc"] for f in files for r in json.load(open(f))["rows"] if r["role"] == "train"}


def s2_rows(matrices, directory):
    """[(arch_id, role, accuracy, instance)] of the merged S2 results; stops on any result outside train / val."""
    jobs = {r["job_id"]: r for m in matrices for r in m["jobs"]}
    wanted = {j for j, r in jobs.items() if r["role"] in ("train", "val")}
    out, seen = [], set()
    for f in sorted(glob.glob(os.path.join(directory, "results", "*", "*", "result.json"))):
        job = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if job not in wanted:
            raise SystemExit(f"result {job} is not a train/val job: the sealed test must not be here")
        r = json.load(open(f))
        row = jobs[job]
        if r["status"] != "completed" or r["contract"]["arch_id"] != row["arch_id"] or job in seen:
            raise SystemExit(f"result {job} does not match its job")
        seen.add(job)
        out.append((row["arch_id"], row["role"], percent(r["metrics"]["val_accuracy"]), r["env"].get("instance_id")))
    if seen != wanted:
        raise SystemExit(f"{len(wanted - seen)} train/val jobs have no result")
    return out


def calibration_rows(f2_rows, f3_ids):
    """The calibration architectures usable for fitting (plan §2.3): without an F3 label and with F1 role train or val."""
    return [(r["arch_id"], r["role"], float(r["f2"]), "calibration") for r in f2_rows
            if r["arch_id"] not in f3_ids and r["role"] in ("train", "val")]


def load_data(p, ana, s3):
    """The fitting data of a stage (train / val only; any sealed or F3 architecture stops the run), with the features."""
    root = os.path.dirname(p["queue"])
    ref = C.load_noise_reference(os.path.join(ana, "n5_label_noise_f2_c10.json"))
    matrices = [json.load(open(os.path.join(p["queue"], f"{S.shard_name(k)}_matrix.json"))) for k in range(S.SHARDS)]
    cat = os.path.join(p["catalog"], "NSS-v1a")
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003") for r in store.read_batch(os.path.join(cat, f"{b}.jsonl"))}
    test_ids = {r["arch_id"] for r in store.read_batch(os.path.join(cat, "C004.jsonl"))}
    active, is_active, s2_val = {}, None, None
    if s3:
        active = {r["arch_id"]: r for r in store.read_batch(os.path.join(cat, "C005.jsonl"))}
        recs.update({a: r for a, r in active.items() if r["surrogate_role"] == "train"})
        test_ids |= {a for a, r in active.items() if r["surrogate_role"] == "front_test"}
    f3_ids = {r["arch_id"] for r in json.load(open(os.path.join(ana, "n5_calibration_f3_c10.json")))["rows"]}
    main_rows = s2_rows(matrices, os.path.join(root, "vast", "merged_n5_f2_s2"))
    extra = calibration_rows(json.load(open(os.path.join(ana, "n5_calibration_f2_c10.json")))["rows"], f3_ids)
    more = []
    if s3:
        more = s2_rows([json.load(open(os.path.join(p["queue"], f"{S.shard_name(k, 's3')}_matrix.json"))) for k in range(S.SHARDS)],
                       os.path.join(root, "vast", "merged_n5_f2_s3"))
    rows = sorted(main_rows + extra + more)
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) & (test_ids | f3_ids):
        sys.exit("repeated, test or F3 architectures among the fitting data")
    role = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    inst = np.array([str(r[3]) for r in rows])
    tr, va = role == "train", role == "val"
    flops = np.array([recs[i]["static"]["flops"] for i in ids], dtype=float)
    fam = np.array([dominant_family(recs[i]["spec"]) for i in ids])
    feat = lambda i: featurize(recs[i]["spec"], recs[i]["static"]["flops"], recs[i]["static"]["params"])
    X1 = np.stack([feat(i) for i in ids])
    out = {"plan": "NSS_surrogate_validation_plan_v2.md sections 5-6", "n": {"train": int(tr.sum()), "val": int(va.sum()),
           "s2": len(main_rows), "calibration": len(extra)}, "features": len(feature_names()), "noise_reference": ref}
    if s3:
        earlier = {r[0] for r in main_rows + extra}
        is_active = np.array([i in active for i in ids])
        s2_val = va & np.array([i in earlier for i in ids])
        out["plan"] += " + S3 addendum section 3"
        out["n"].update(s3=len(more), active=int(is_active.sum()))
        if np.any(is_active & ~tr):
            sys.exit("an active-block architecture outside the training role")

    f1 = f1_train_rows([os.path.join(ana, f) for f in F1_FILES])
    f1_ids = sorted(f1)
    Xf = np.stack([feat(i) for i in f1_ids])
    yf = np.array([f1[i] for i in f1_ids])
    f1_factory = lambda: F.Stack(F1_HGB)
    pred_f1 = F.f1_feature(Xf, yf, f1_ids, X1, ids, f1_factory)
    X = {"v1": X1, "v1+f1": np.column_stack([X1, pred_f1])}
    out["f1_feature"] = {"f1_train_rows": len(f1_ids), "rho_with_f2_trainval": C.spearman(y, pred_f1)}
    print("data", out["n"], "F1 rows", len(f1_ids), flush=True)
    return dict(ref=ref, recs=recs, ids=ids, y=y, tr=tr, va=va, inst=inst, flops=flops, fam=fam, X=X, X1=X1, feat=feat, out=out,
                f1_ids=f1_ids, Xf=Xf, yf=yf, f1_factory=f1_factory, main_rows=main_rows, extra=extra, active=active,
                is_active=is_active, s2_val=s2_val)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stage", choices=("s2", "s3"), default="s2")
    a = ap.parse_args(argv)
    s3 = a.stage == "s3"
    warnings.filterwarnings("ignore")
    p = paths(a.base) if a.base else paths()
    root = os.path.dirname(p["queue"])
    ana = os.path.join(root, "analysis")
    dest = a.out or os.path.join(ana, "n5_surrogate_f2_s3_c10.json" if s3 else "n5_surrogate_f2_c10.json")
    if os.path.exists(dest):
        sys.exit("output exists, not overwritten: " + dest)
    d = load_data(p, ana, s3)
    ref, recs, ids, y, tr, va, flops, fam, X, out = (d[k] for k in ("ref", "recs", "ids", "y", "tr", "va", "flops", "fam", "X", "out"))
    inst, main_rows, extra = d["inst"], d["main_rows"], d["extra"]
    f1_ids, Xf, yf, f1_factory, X1, feat = (d[k] for k in ("f1_ids", "Xf", "yf", "f1_factory", "X1", "feat"))
    if s3:
        active, is_active, s2_val = d["active"], d["is_active"], d["s2_val"]

    hgb, validation, fitted = {}, {}, {}
    for fs in F.FEATURE_SETS:
        hgb[fs], mae = F.tune_hgb(X[fs][tr], y[tr])
        print(f"[{fs}] HGB {hgb[fs]} train MAE {mae:.3f}", flush=True)
        for family in F.FAMILIES:
            name = f"{family}|{fs}"
            factory = lambda family=family, fs=fs: F.make(family, hgb[fs])
            m = factory().fit(X[fs][tr], y[tr])
            mu, sd = m.predict(X[fs][va])
            scale = M.calibrate_scale(y[va], mu, sd, C.THRESHOLDS_V2["interval_level"])
            validation[name] = {**F.scores(y[va], mu, flops[va], ref), "interval_scale": scale,
                                "cv_train": F.cv_support(factory, X[fs][tr], y[tr])}
            fitted[name] = m
            v = validation[name]
            print(f"{name:24} val rho {v['rho']:.4f} mae {v['mae']:.3f} dom {v['dominance_error']:.3f} | cv rho {v['cv_train']['rho']:.4f} "
                  f"mae {v['cv_train']['mae']:.3f}", flush=True)
    out["hgb_params"] = hgb
    out["validation"] = validation
    best = F.select(validation)
    family, fs = best.split("|")
    factory = lambda: F.make(family, hgb[fs])
    out["selected"] = {"name": best, "family": family, "features": fs, "interval_scale": validation[best]["interval_scale"]}
    out["limits_for_the_test"] = {"A1_rho": max(C.THRESHOLDS_V2["A1_rho"], C.THRESHOLDS_V2["A1_rho_over_seed_rho"] * ref["rho"]),
                                  "A4_dominance": max(C.THRESHOLDS_V2["A4_dominance_floor"], C.THRESHOLDS_V2["A4_dominance_over_seed"] * ref["dominance_error"]),
                                  "A6_mae": C.THRESHOLDS_V2["A6_mae_over_sigma"] * ref["sigma"]}
    mu = fitted[best].predict(X[fs][va])[0]
    res = y[va] - mu
    out["val_residual_by_instance"] = {i: {"n": int((inst[va] == i).sum()), "mean": float(res[inst[va] == i].mean())} for i in sorted(set(inst[va]))}
    print("selected", best, flush=True)

    pool = tr | va
    lofo, strict = {}, {}
    f1_fam = np.array([dominant_family(recs[i]["spec"]) for i in f1_ids])
    for f in sorted(set(fam[pool])):
        hold, rest = pool & (fam == f), pool & (fam != f)
        lofo[str(f)] = C.spearman(y[hold], factory().fit(X[fs][rest], y[rest]).predict(X[fs][hold])[0])
        if fs == "v1+f1":                       # information: the F1 surrogate does not see the held-out family either
            k = f1_fam != f
            q = F.f1_feature(Xf[k], yf[k], [i for i, u in zip(f1_ids, k) if u], X1, ids, f1_factory)
            Xs = np.column_stack([X1, q])
            strict[str(f)] = C.spearman(y[hold], factory().fit(Xs[rest], y[rest]).predict(Xs[hold])[0])
        print("lofo", f, round(lofo[str(f)], 3), round(strict.get(str(f), float("nan")), 3), flush=True)
    out["A7"] = C.lofo_verdict(lofo)
    if strict:
        out["A7_strict_information"] = C.lofo_verdict(strict)

    out["learning_curve"] = F.learning_curve(factory, X[fs][pool], y[pool])
    out["learning_curve"]["stop_threshold"] = 0.01
    out["learning_curve"]["enlarge_random_block"] = bool(out["learning_curve"]["delta"] >= 0.01)
    if s3:                                      # informative only
        rand = pool & ~is_active
        out["learning_curve_random_only"] = F.learning_curve(factory, X[fs][rand], y[rand])
        out["selected_on_s2_val"] = {"n": int(s2_val.sum()), **F.scores(y[s2_val], fitted[best].predict(X[fs][s2_val])[0], flops[s2_val], ref)}
    json.dump(out, open(dest, "w"), indent=1)
    pickle.dump({"model": fitted[best], "selected": out["selected"], "feature_names": feature_names() + (["f1_prediction"] if fs == "v1+f1" else []),
                 "f1_model": f1_factory().fit(Xf, yf) if fs == "v1+f1" else None}, open(dest.replace(".json", ".pkl"), "wb"))
    print(json.dumps({k: out[k] for k in ("selected", "limits_for_the_test", "A7", "learning_curve", "learning_curve_random_only",
                                          "selected_on_s2_val") if k in out}, indent=1))


if __name__ == "__main__":
    main()
