"""S2 (surrogate plan v2): gather the results of the shard campaigns (nss_n5_f2_s2_shard.py) from any number of recovered
instance directories and separate them again by role: train + val into one directory, the sealed test into another. It reads
the status and identity of each result, never an accuracy or a loss, and prints only counts. A job counts once: its result of
the highest attempt in the first --results directory that holds it. It refuses an existing destination.

``--part s3`` merges the stage-3 shards: train + val apart from the sealed front test.

    python scripts/factory/nss_n5_f2_s2_merge.py --results data/factory/vast/instance_A data/factory/vast/instance_B ... [--allow-partial]
                                                 [--part s2|s3]
"""
import argparse
import glob
import json
import os
import shutil

from _common import paths
import nss_n5_f2_s2_shard as S

DEST = {"s2": ("train", "val"), "sealed_test": ("test",)}
NAMES = {"s2": "merged_n5_f2_s2", "sealed_test": "sealed_n5_f2_test_c004"}
PARTS = {"s2": (DEST, NAMES),
         "s3": ({"s3": ("train", "val"), "sealed_front_test": ("front_test",)},
                {"s3": "merged_n5_f2_s3", "sealed_front_test": "sealed_n5_f2_front_test_c005"})}


def completed(directory):
    """{job_id: result directory of the highest completed attempt} under <directory>/results."""
    out = {}
    for f in sorted(glob.glob(os.path.join(directory, "results", "*", "*", "result.json")),
                    key=lambda f: int(os.path.basename(os.path.dirname(f)))):
        r = json.load(open(f))
        job = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if r["status"] == "completed" and r["job_id"] == job:
            out[job] = os.path.dirname(f)
    return out


def merge(roles, directories, out_root, allow_partial=False, part="s2"):
    """roles: {job_id: role}. Returns the counts."""
    found, repeated = {}, 0
    for d in directories:
        for job, path in completed(d).items():
            if job not in roles:
                continue
            repeated += job in found
            found.setdefault(job, path)
    missing = sorted(set(roles) - set(found))
    if missing and not allow_partial:
        raise SystemExit(f"{len(missing)} of {len(roles)} jobs have no completed result (first: {missing[:3]})")
    dest, names = PARTS[part]
    targets = {k: os.path.join(out_root, v) for k, v in names.items()}
    if any(os.path.exists(t) for t in targets.values()):
        raise SystemExit("a destination already exists: nothing copied")
    counts = {"missing": len(missing), "repeated": repeated}
    for key, wanted in dest.items():
        jobs = sorted(j for j in found if roles[j] in wanted)
        for job in jobs:
            shutil.copytree(found[job], os.path.join(targets[key], "results", job, os.path.basename(found[job])))
        counts[key] = len(jobs)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--part", choices=sorted(PARTS), default="s2")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    roles = {}
    for k in range(S.SHARDS):
        m = json.load(open(os.path.join(p["queue"], f"{S.shard_name(k, a.part)}_matrix.json")))
        roles.update({r["job_id"]: r["role"] for r in m["jobs"]})
    out_root = os.path.join(os.path.dirname(p["queue"]), "vast")
    print(merge(roles, a.results, out_root, a.allow_partial, a.part))


if __name__ == "__main__":
    main()
