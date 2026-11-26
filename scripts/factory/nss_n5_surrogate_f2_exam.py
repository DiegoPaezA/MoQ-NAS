"""The ONE reading of the sealed tests (surrogate plan v2 §4-§5, S3 addendum, round amendment): criteria A1'-A6' on the
C004 test and A8 on the 30 calibration architectures with F3, with the model the round selected; A7 comes from the round
output; the front test is reported apart, without pass / fail. A9 is not computed here. Every prediction is made and the
model is checked against its stored validation figures BEFORE a label is opened. The output file is created before the
reading: while it exists, even incomplete, the script refuses to run.

    python scripts/factory/nss_n5_surrogate_f2_exam.py --check     # everything but the labels; writes nothing
    python scripts/factory/nss_n5_surrogate_f2_exam.py             # the single reading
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
from scipy import stats

from benchmark_factory import ids
from benchmark_factory.catalog import store
from benchmark_factory.surrogate import criteria as C
from benchmark_factory.surrogate import f2 as F
from benchmark_factory.surrogate.features import featurize
from nss_n5_f2_noise_analysis import percent
from nss_n5_surrogate_f2 import load_data
import nss_n5_f2_s2_shard as S

ROUND = "n5_surrogate_f2_round_c10"
TESTS = {"test": ("s2", "test", "sealed_n5_f2_test_c004", "C004", 200),
         "front_test": ("s3", "front_test", "sealed_n5_f2_front_test_c005", "C005", 50)}
SEED = 1


def sealed_plan(queue_dir, vast_dir, part, role, directory):
    """({job_id: matrix row}, protocol_id, split_id, {job_id: result file}) of a sealed set; opens no result. Stops unless
    the directory holds exactly one result file for every job of the role and nothing else."""
    matrices = [json.load(open(os.path.join(queue_dir, f"{S.shard_name(k, part)}_matrix.json"))) for k in range(S.SHARDS)]
    meta = {(m["protocol_id"], m["split_id"]) for m in matrices}
    jobs = {r["job_id"]: r for m in matrices for r in m["jobs"] if r["role"] == role}
    files = {}
    for f in glob.glob(os.path.join(vast_dir, directory, "results", "*", "*", "result.json")):
        job = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if job in files:
            raise SystemExit(f"{directory}: two results for {job}")
        files[job] = f
    if len(meta) != 1 or set(files) != set(jobs):
        raise SystemExit(f"{directory}: results and jobs differ ({len(files)} results, {len(jobs)} jobs)")
    return (jobs, *meta.pop(), files)


def read_labels(plan):
    """{arch_id: validation accuracy in percent}; stops on a result that does not match its job, protocol, split or seed."""
    jobs, protocol_id, split_id, files = plan
    out = {}
    for job, f in files.items():
        r = json.load(open(f))
        c = r["contract"]
        want = (jobs[job]["arch_id"], protocol_id, split_id, SEED)
        if r["status"] != "completed" or (c["arch_id"], c["protocol_id"], c["split_id"], c["training_seed"]) != want:
            raise SystemExit(f"result {job} does not match its job")
        out[c["arch_id"]] = percent(r["metrics"]["val_accuracy"])
    if len(out) != len(jobs):
        raise SystemExit("repeated architectures in a sealed set")
    return out


def interval(mu, sd, scale):
    half = C.Z80 * scale * sd
    return mu - half, mu + half


def describe(y, mu, lo, hi, flops, ref):
    """Front test: information only."""
    return {"n": int(len(y)), **F.scores(y, mu, flops, ref), "tau": float(stats.kendalltau(y, mu)[0]),
            "bias_measured_minus_predicted": float(np.mean(y - mu)), "coverage": float(np.mean((y >= lo) & (y <= hi)))}


def grade(test, validity, a7, ref):
    """test / validity: dicts of arrays. All of A1'-A8 are needed to be apt (plan v2 §4)."""
    res = C.evaluate_v2(test["y"], test["mu"], test["lo"], test["hi"], test["flops"], ref)
    res["A7"] = a7
    res["A8"] = C.a8_validity(validity["mu"], validity["f2"], validity["f3"])
    verdict = {k: res[k]["pass"] for k in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")}
    return {"criteria": res, "passed": verdict, "failed": [k for k, v in verdict.items() if not v],
            "apt_to_compare_algorithms": all(verdict.values())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    p = paths(a.base) if a.base else paths()
    root = os.path.dirname(p["queue"])
    ana, cat = os.path.join(root, "analysis"), os.path.join(p["catalog"], "NSS-v1a")
    dest = a.out or os.path.join(ana, "n5_surrogate_f2_exam_c10.json")
    if os.path.exists(dest):
        sys.exit("the exam was already read (output exists): " + dest)
    rnd = json.load(open(os.path.join(ana, ROUND + ".json")))
    model_path = os.path.join(ana, ROUND + ".pkl")
    bundle = pickle.load(open(model_path, "rb"))
    if bundle["selected"] != rnd["selected"] or rnd["selected"]["features"] != "v1+f1":
        sys.exit("the stored model is not the one the round selected")
    d = load_data(p, ana, True)
    ref, scale = d["ref"], rnd["selected"]["interval_scale"]
    if ref != rnd["noise_reference"]:
        sys.exit("the noise reference changed since the round")
    va = d["va"]
    now = F.scores(d["y"][va], bundle["model"].predict(d["X"]["v1+f1"][va])[0], d["flops"][va], ref)
    if any(abs(now[k] - rnd["validation"][k]) > 1e-6 for k in now):
        sys.exit(f"the model does not reproduce its validation figures: {now}")
    recs = {r["arch_id"]: r for b in ("C000", "C001", "C003", "C004", "C005") for r in store.read_batch(os.path.join(cat, f"{b}.jsonl"))}
    f3 = json.load(open(os.path.join(ana, "n5_calibration_f3_c10.json")))["rows"]

    def predicted(names):
        X = np.stack([featurize(recs[i]["spec"], recs[i]["static"]["flops"], recs[i]["static"]["params"]) for i in names])
        q = F.f1_feature(d["Xf"], d["yf"], d["f1_ids"], X, names, d["f1_factory"])      # out of fold inside F1 train, as in fitting
        mu, sd = bundle["model"].predict(np.column_stack([X, q]))
        lo, hi = interval(mu, sd, scale)
        return {"mu": mu, "lo": lo, "hi": hi, "flops": np.array([recs[i]["static"]["flops"] for i in names], float)}

    sets, plans = {}, {}
    for key, (part, role, directory, batch, n) in TESTS.items():
        plans[key] = sealed_plan(p["queue"], os.path.join(root, "vast"), part, role, directory)
        names = sorted(r["arch_id"] for r in plans[key][0].values())
        if len(names) != n or set(names) & set(d["ids"]) or any(recs[i]["catalog_batch"] != batch for i in names):
            sys.exit(f"{key}: expected {n} architectures of {batch}, none used in fitting")
        sets[key] = (names, predicted(names))
    f3_names = [r["arch_id"] for r in f3]
    if len(set(f3_names)) != 30 or set(f3_names) & set(d["ids"]):
        sys.exit("A8 needs 30 architectures with F3, none used in fitting")
    validity = {**predicted(f3_names), "f2": np.array([percent(r["f2"]) for r in f3]), "f3": np.array([percent(r["f3"]) for r in f3])}
    if a.check:
        print("check passed:", {k: len(v[0]) for k, v in sets.items()}, "A8", len(f3_names), "| model", rnd["selected"]["name"], "| no label read")
        return

    with open(dest, "x") as fh:                    # from here on the exam counts as read
        json.dump({"status": "reading"}, fh)
    labelled = {}
    for key, (names, pred) in sets.items():
        y = read_labels(plans[key])
        labelled[key] = {**pred, "y": np.array([y[i] for i in names])}
    t, ft = labelled["test"], labelled["front_test"]
    out = {"status": "read", "plan": rnd["plan"], "model": rnd["selected"], "model_sha256": ids.file_sha256(model_path),
           "noise_reference": ref, **grade(t, validity, rnd["A7"], ref),
           "front_test_information": describe(ft["y"], ft["mu"], ft["lo"], ft["hi"], ft["flops"], ref),
           "rows": {k: [{"arch_id": i, "measured": float(v["y"][j]), "predicted": float(v["mu"][j]), "lo": float(v["lo"][j]),
                         "hi": float(v["hi"][j])} for j, i in enumerate(sets[k][0])] for k, v in labelled.items()}}
    json.dump(out, open(dest, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
