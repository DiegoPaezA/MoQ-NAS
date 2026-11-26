"""Improvement round of the F2 surrogate (plan v2, round amendment), one run, after the author approves it. Compares the
stage-3 model with the two pre-declared candidates by repeated cross-validation on TRAIN (scored on the random architectures
only), applies the selection rule, refits the winner on train and reports it on validation and leave-one-family-out. No sealed
label is read (the loader stops on any). Refuses to overwrite its output.

    python scripts/factory/nss_n5_surrogate_f2_round.py [--out PATH]
"""
import argparse
import json
import os
import pickle
import sys
import warnings

from _common import paths

from benchmark_factory import ids
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import f2 as F
from benchmark_factory.surrogate import models as M
from benchmark_factory.surrogate import pairwise as R
from benchmark_factory.surrogate.features import feature_names
from nss_n5_surrogate_f2 import load_data

STAGE3 = "n5_surrogate_f2_s3_c10.json"
INCUMBENT = "stack|v1+f1"


def candidates(hgb, gap):
    stack = lambda: F.Stack(hgb)
    return {INCUMBENT: stack, "pairwise|v1+f1": lambda: R.PairwiseNet(gap),
            "blend|v1+f1": lambda: R.Blend(F.Stack(hgb), R.PairwiseNet(gap))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    p = paths(a.base) if a.base else paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    dest = a.out or os.path.join(ana, "n5_surrogate_f2_round_c10.json")
    if os.path.exists(dest):
        sys.exit("output exists, not overwritten: " + dest)
    prior = json.load(open(os.path.join(ana, STAGE3)))
    if prior["selected"]["name"] != INCUMBENT:
        sys.exit("the stage-3 selection is not the declared incumbent")
    d = load_data(p, ana, True)
    ref, y, tr, va, flops, fam = (d[k] for k in ("ref", "y", "tr", "va", "flops", "fam"))
    X = d["X"]["v1+f1"]
    factories = candidates(prior["hgb_params"]["v1+f1"], ref["min_gap"])       # the HGB settings of stage 3, not re-tuned
    limit = C.THRESHOLDS_V2["A6_mae_over_sigma"] * ref["sigma"]
    cv = R.cv_compare(factories, X[tr], y[tr], flops[tr], ref, ~d["is_active"][tr])
    for n, r in cv.items():
        print(f"{n:18} cv dom {r['dominance_error']:.4f} rho {r['rho']:.4f} mae {r['mae']:.3f}", flush=True)
    best = R.choose(cv, INCUMBENT, limit)
    print("selected", best, flush=True)
    model = factories[best]().fit(X[tr], y[tr])
    mu, sd = model.predict(X[va])
    scale = M.calibrate_scale(y[va], mu, sd, C.THRESHOLDS_V2["interval_level"])
    pool = tr | va
    lofo = {}
    for f in sorted(set(fam[pool])):
        hold, rest = pool & (fam == f), pool & (fam != f)
        lofo[str(f)] = C.spearman(y[hold], factories[best]().fit(X[rest], y[rest]).predict(X[hold])[0])
    out = {"plan": "NSS_surrogate_validation_plan_v2.md + S3 addendum + round amendment", "stage3_sha256": ids.file_sha256(os.path.join(ana, STAGE3)),
           "n": d["out"]["n"], "noise_reference": ref, "cv_seed": R.CV_SEED, "cv": cv,
           "selected": {"name": best, "family": best.split("|")[0], "features": "v1+f1", "interval_scale": scale},
           "validation": F.scores(y[va], mu, flops[va], ref), "A7": C.lofo_verdict(lofo)}
    json.dump(out, open(dest, "w"), indent=1)
    pickle.dump({"model": model, "selected": out["selected"], "feature_names": feature_names() + ["f1_prediction"],
                 "f1_model": d["f1_factory"]().fit(d["Xf"], d["yf"])}, open(dest.replace(".json", ".pkl"), "wb"))
    print(json.dumps({k: out[k] for k in ("selected", "validation", "A7")}, indent=1))


if __name__ == "__main__":
    main()
