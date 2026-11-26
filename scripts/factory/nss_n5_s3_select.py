"""S3 (surrogate plan v2 + S3 addendum): choose the architectures of the random block (already labeled with F1, not yet with
F2) and of the active block (new batch C005, predicted front region). No accuracy is read; the active block uses the stage-2
model, which was fitted on the training role only.

    python scripts/factory/nss_n5_s3_select.py --check-only      # prints the selection, writes nothing
    python scripts/factory/nss_n5_s3_select.py                   # after the author approves the addendum

Writes data/factory/catalog/NSS-v1a/{s3_selection_v1.json, C005.jsonl, c005_active_v1.json}; an existing file is verified,
never overwritten.
"""
import argparse
import json
import os
import pickle
import warnings
from collections import Counter

import numpy as np
from _common import paths
import _prepare as Q
from nss_c003_build import audit

from benchmark_factory import ids
from benchmark_factory.catalog import f2_selection, s3_selection as S, store
from benchmark_factory.catalog.selection import coverage, dominant_family
from benchmark_factory.io import atomic_write_json
from benchmark_factory.search_space.nss_v1a import NSSv1a
from benchmark_factory.surrogate.features import featurize

PREVIOUS = ("C000", "C001", "C002", "C003", "P012", "C004")
MODEL = "n5_surrogate_f2_c10.pkl"


def random_block(p):
    root = os.path.join(p["catalog"], "NSS-v1a")
    roles = {r["arch_id"]: r["role"] for r in json.load(open(os.path.join(root, "catalog_c10_v1.json")))["cifar10"]}
    roles.update({r["arch_id"]: r["role"] for r in json.load(open(os.path.join(root, "c003_extension_v1.json")))["rows"]})
    recs = Q.records(p, ("C000", "C001", "C003"))
    rows = [{"arch_id": a, "role": roles[a], "flops": recs[a]["static"]["flops"], "family": dominant_family(recs[a]["spec"])}
            for a in sorted(roles)]
    used = {j["arch_id"] for j in json.load(open(os.path.join(p["queue"], "n5_calibration_f2_c10_matrix.json")))["jobs"]}
    used |= {r["arch_id"] for r in json.load(open(os.path.join(root, "s2_selection_v1.json")))["rows"]}
    chosen, info = f2_selection.select_s2(rows, excluded=used, quotas=S.QUOTAS, seed=S.RANDOM_SEED)
    assert not ({r["arch_id"] for r in chosen} & used) and all(r["role"] != "test" for r in chosen)
    return chosen, info


def predict(bundle, records):
    """Predicted F2 accuracy of new architectures with the stage-2 model (none of them has an F1 label)."""
    X = np.stack([featurize(r["spec"], r["static"]["flops"], r["static"]["params"]) for r in records])
    if bundle["f1_model"] is not None:
        X = np.column_stack([X, bundle["f1_model"].predict(X)[0]])
    return bundle["model"].predict(X)[0]


def active_block(p, pool_size=S.POOL_SIZE):
    space = NSSv1a()
    root = os.path.join(p["catalog"], space.version)
    previous = {r["arch_id"] for b in PREVIOUS for r in store.read_batch(os.path.join(root, f"{b}.jsonl"))}
    pool, info = S.build_pool(previous, space, n=pool_size)
    model_path = os.path.join(os.path.dirname(p["queue"]), "analysis", MODEL)
    bundle = pickle.load(open(model_path, "rb"))
    pred = predict(bundle, pool)
    flops = np.array([r["static"]["flops"] for r in pool], float)
    mask = S.front_region(pred, flops)
    new = []
    for i, role, b in S.draw_active(flops, mask):
        new.append(dict(pool[i], surrogate_role=role, flops_bin=b, predicted_f2=round(float(pred[i]), 4)))
    info.update(rule=S.RULE, epsilon=S.EPSILON, draw_seed=S.DRAW_SEED, region=int(mask.sum()), model=bundle["selected"]["name"],
                model_sha256=ids.file_sha256(model_path))
    return space, root, previous, new, info


def keep(path, content, check_only):
    if os.path.exists(path):
        if json.load(open(path)) != json.loads(json.dumps(content)):
            raise SystemExit(f"{path} exists and differs from the rule's output")
        return "verified"
    if check_only:
        return "not written (check-only)"
    atomic_write_json(path, content)
    return "written"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--pool-size", type=int, default=S.POOL_SIZE)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    p = paths(a.base) if a.base else paths()
    chosen, rinfo = random_block(p)
    space, root, previous, new, ainfo = active_block(p, a.pool_size)
    bad = audit(space, new, previous)
    if bad:
        raise SystemExit(f"C005 does not pass the audit: {bad[:5]}")
    sel = {"name": "s3_selection_v1", "status": "label_free", "info": rinfo, "n": len(chosen),
           "rows": [{"arch_id": r["arch_id"], "role": r["role"], "stratum": r["stratum"]} for r in chosen]}
    print(f"random block: {len(chosen)} {dict(Counter(r['role'] for r in chosen))}; pool {rinfo['pool']}; "
          f"{keep(os.path.join(root, 's3_selection_v1.json'), sel, a.check_only)}")
    path = os.path.join(root, f"{S.BATCH}.jsonl")
    if os.path.exists(path):
        if store.read_batch(path) != json.loads(json.dumps(new)):
            raise SystemExit(f"{path} exists and differs from the rule's output: batches are immutable")
        status = "verified"
    elif a.check_only:
        status = "not written (check-only)"
    else:
        store.write_batch(path, new, existing_ids=previous)
        status = "written"
    print(f"active block: {len(new)} {dict(Counter(r['surrogate_role'] for r in new))}; pool {ainfo['pool']}, front region "
          f"{ainfo['region']}; {status}")
    pred = np.array([r["predicted_f2"] for r in new])
    cov = coverage(new)
    print("active predicted F2 quantiles", np.round(np.quantile(pred, [0, .25, .5, .75, 1]), 2).tolist(), "| Mflops", cov["mflops_q"],
          "| families", cov["dominant_family"])
    print("random block Mflops", coverage([Q.records(p, ('C000', 'C001', 'C003'))[r['arch_id']] for r in chosen])["mflops_q"])
    if a.check_only:
        return
    keep(os.path.join(root, "c005_active_v1.json"), {
        "name": "c005_active_v1", "space_version": space.version, "status": "frozen_label_free", "info": ainfo, "n_new": len(new),
        "c005_sha256": ids.file_sha256(path),
        "rows": [{"arch_id": r["arch_id"], "role": r["surrogate_role"], "flops_bin": r["flops_bin"]} for r in new]}, False)


if __name__ == "__main__":
    main()
