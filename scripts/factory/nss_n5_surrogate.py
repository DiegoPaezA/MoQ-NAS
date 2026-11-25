"""N5: train and validate the F1 surrogate on the N4 labels (criteria A1-A7 of NSS_surrogate_validation_plan.md, fixed before
any label existed). Model selection uses ONLY the 50 validation architectures; the 50 test architectures are scored once, for the
final model, after the choice is written to the output. LOFO (A7) uses train+val only.

    python scripts/factory/nss_n5_surrogate.py [--out data/factory/analysis/n5_surrogate_c10.json]
"""
import argparse
import json
import os
import pickle

import numpy as np
from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.catalog.selection import dominant_family
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import models as M
from benchmark_factory.surrogate.features import feature_names, featurize

SEED_SD = 0.35       # N3 between-seed sd of the F1 accuracy (points), plan A6


def load(p, labels_paths):
    labels = {r["arch_id"]: r for lp in labels_paths for r in json.load(open(lp))["rows"]}
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003") for r in store.read_batch(os.path.join(p["catalog"], "NSS-v1a", f"{b}.jsonl"))}
    ids = sorted(labels)
    X = np.stack([featurize(recs[i]["spec"], recs[i]["static"]["flops"], recs[i]["static"]["params"]) for i in ids])
    y = np.array([labels[i]["acc"] for i in ids])
    role = np.array([labels[i]["role"] for i in ids])
    flops = np.array([recs[i]["static"]["flops"] for i in ids], dtype=float)
    fam = np.array([dominant_family(recs[i]["spec"]) for i in ids])
    return ids, X, y, role, flops, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--labels", nargs="+", default=None, help="label files (default: N4 catalog + C003, 1500 architectures; plan enmienda 1)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    ids, X, y, role, flops, fam = load(p, a.labels or [os.path.join(ana, "n4_catalog_c10.json"), os.path.join(ana, "n5_c003_f1_c10.json")])
    tr, va, te = (role == "train"), (role == "val"), (role == "test")
    names = feature_names()
    cost_cols = [i for i, n in enumerate(names) if n.startswith(("log_", "depth."))]     # baseline: cost and depth only
    out = {"n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "features": len(names), "seed_sd": SEED_SD,
           "thresholds": C.THRESHOLDS, "validation": {}}

    # ---- model selection on the 50 validation architectures (test untouched)
    fitted = {}
    for name in M.NAMES:
        m = M.make(name).fit(X[tr], y[tr])
        mu, sd = m.predict(X[va])
        fitted[name] = m
        out["validation"][name] = {"rho": C.spearman(y[va], mu), "mae": float(np.mean(np.abs(y[va] - mu)))}
    base = M.make("ridge").fit(X[tr][:, cost_cols], y[tr])
    bmu = base.predict(X[va][:, cost_cols])[0]
    out["validation"]["baseline_cost_depth_ridge"] = {"rho": C.spearman(y[va], bmu), "mae": float(np.mean(np.abs(y[va] - bmu)))}
    w = [1.0 / out["validation"][n]["mae"] ** 2 for n in M.NAMES]
    ens = M.Ensemble([fitted[n] for n in M.NAMES], w)
    mu, sd = ens.predict(X[va])
    out["validation"]["ensemble"] = {"rho": C.spearman(y[va], mu), "mae": float(np.mean(np.abs(y[va] - mu))), "weights": dict(zip(M.NAMES, map(float, ens.w)))}
    cands = {n: out["validation"][n] for n in (*M.NAMES, "ensemble")}
    best = max(cands, key=lambda n: (round(cands[n]["rho"], 6), -cands[n]["mae"]))        # validation rho, ties by MAE
    final = ens if best == "ensemble" else fitted[best]
    mu, sd = final.predict(X[va])
    scale = M.calibrate_scale(y[va], mu, sd, C.THRESHOLDS["interval_level"])                # interval scale from validation only
    out["selected"] = {"model": best, "interval_scale": scale}

    # ---- A7: leave-one-family-out on train+val (test never used)
    pool = tr | va
    rhos = {}
    for f in sorted(set(fam[pool])):
        hold = pool & (fam == f)
        rest = pool & (fam != f)
        if hold.sum() < 5:
            continue
        sub = ens if False else None
        mm = M.make("gradient_boosting" if best == "ensemble" else best).fit(X[rest], y[rest])
        rhos[f] = {"rho": C.spearman(y[hold], mm.predict(X[hold])[0]), "n": int(hold.sum())}
    out["A7"] = C.lofo_verdict({k: v["rho"] for k, v in rhos.items()})
    out["A7"]["n_per_family"] = {k: v["n"] for k, v in rhos.items()}
    out["A7"]["model_used"] = "gradient_boosting" if best == "ensemble" else best

    # ---- test: once, for the final model
    mt, st = final.predict(X[te])
    half = C.Z80 * scale * st
    out["test"] = C.evaluate(y[te], mt, mt - half, mt + half, flops[te], SEED_SD)
    out["test"]["baseline_cost_depth_rho"] = C.spearman(y[te], base.predict(X[te][:, cost_cols])[0])
    crit = [out["test"][k]["pass"] for k in ("A1", "A2", "A3", "A4", "A5", "A6")] + [out["A7"]["pass"]]
    out["verdict"] = {"all_pass": bool(all(crit)), "per_criterion": dict(zip(["A1", "A2", "A3", "A4", "A5", "A6", "A7"], crit))}
    out["rows_test"] = [{"arch_id": ids[i], "acc": float(y[i]), "pred": float(mt[k]), "sd": float(st[k])} for k, i in enumerate(np.where(te)[0])]
    dest = a.out or os.path.join(ana, "n5_surrogate_c10.json")
    json.dump(out, open(dest, "w"), indent=1)
    pickle.dump({"model": final, "feature_names": names, "selected": out["selected"]}, open(dest.replace(".json", ".pkl"), "wb"))
    print(json.dumps({k: out[k] for k in ("n", "selected", "verdict")}, indent=1))
    print("validation:", {k: (round(v["rho"], 3), round(v["mae"], 2)) for k, v in out["validation"].items()})
    print("A7:", {k: round(v, 2) for k, v in out["A7"]["per_family"].items()}, "mean", round(out["A7"]["mean"], 2))
    print("test:", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in out["test"][k].items()} for k in ("A1", "A2", "A3", "A4", "A5", "A6")})


if __name__ == "__main__":
    main()
