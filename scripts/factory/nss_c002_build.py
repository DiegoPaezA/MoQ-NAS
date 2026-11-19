"""Build and audit catalog C002 (subspaces of NSS-v1a; Gate NSS-0-OR (a)). Label-free, no training.

    python scripts/factory/nss_c002_build.py [--check-only] [--enqueue]

1. hashes C000 / C001 / P012 / catalog_c10_v1.json before and after (they must not change);
2. selects 40 architectures per subspace with rule ``c002_subspace_v1`` (benchmark_factory.catalog.subspace_selection);
3. audits every record: identity, canonical genotype, validity, F0 recomputed and equal to the built network
   (parameters and FLOPs), skip synonyms -> same arch_id, subspace membership, partitions;
4. writes C002.jsonl (new arch_id only; immutable: an existing file is verified, never overwritten) and
   c002_subspaces_v1.json (assignments, overlaps, coverage, exclusions, planned jobs, storage estimate);
5. ``--enqueue`` creates the labeling queue ``c002_c10_f1``; the queue refuses it while the F1 protocol is a draft.
"""
import argparse
import json
import os
import random
from collections import Counter

import numpy as np

from _common import paths

from benchmark_factory import ids
from benchmark_factory.catalog import store
from benchmark_factory.catalog import subspace_selection as C
from benchmark_factory.catalog.selection import coverage, dominant_family, skip_count
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.io import atomic_write_json
from benchmark_factory.search_space import nss_subspaces as SS
from benchmark_factory.search_space.base import count_flops, count_params
from benchmark_factory.search_space.nss_v1a import NSSv1a
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import make_job, protocol_path

CAMPAIGN = "c002_c10_f1"
SPLIT = "5c86936747a10ef7"            # the F1 CIFAR-10 split (10k of the 45k pool / 5k validation), as N3 and N4
PROTOCOL = "nss_f1_cifar10_v1"        # draft until Gate N3: the eval_id below are provisional
FROZEN = ("C000.jsonl", "C001.jsonl", "P012.jsonl", "catalog_c10_v1.json")


def synonyms(space, spec, rng, n=4):
    """Genotypes of the same architecture with the skips at other positions inside each stage."""
    out = []
    for _ in range(n):
        g = []
        for st in spec["stages"]:
            slots = sorted(rng.sample(range(4), len(st)))
            row = [0] * 4
            for pos, op in zip(slots, st):
                row[pos] = space_ops().index(op)
            g.extend(row)
        out.append(g)
    return out


def space_ops():
    from benchmark_factory.search_space.nss_v1a import OPS
    return OPS


def audit(space, recs, assign, holdout, existing):
    bad, rng = [], random.Random(C.SEED)
    for r in recs:
        aid, spec = r["arch_id"], r["spec"]
        if space.decode(r["genotype"]) != spec or space.arch_id(spec) != aid:
            bad.append((aid, "identity"))
        if space.canonical_genotype(spec) != r["genotype"]:
            bad.append((aid, "not canonical genotype"))
        if space.validate(spec, (3, 32, 32)) or not r["valid"]:
            bad.append((aid, "invalid"))
        st = space.static_metrics(spec, (3, 32, 32), 10)
        if (st["params"], st["flops"]) != (r["static"]["params"], r["static"]["flops"]):
            bad.append((aid, "F0 not reproducible"))
        net = space.build(spec, (3, 32, 32), 10, 0)
        if count_params(net) != st["params"] or count_flops(net, (3, 32, 32)) != st["flops"]:
            bad.append((aid, "F0 differs from the built network"))
        for g in synonyms(space, spec, rng):
            if space.arch_id(space.decode(g)) != aid:
                bad.append((aid, "synonym with another arch_id"))
        if aid in holdout or ids.partition_role(aid) != "S" or aid in existing:
            bad.append((aid, "partition"))
    for a in assign:
        spec = (existing[a["arch_id"]][1] if a["arch_id"] in existing
                else next(r for r in recs if r["arch_id"] == a["arch_id"]))["spec"]
        if not SS.contains(a["subspace"], spec):
            bad.append((a["arch_id"], f"not in {a['subspace']}"))
        if sum(len(s) for s in spec["stages"]) == 0:
            bad.append((a["arch_id"], "empty network selected"))
    per = Counter(a["subspace"] for a in assign)
    if dict(per) != {n: C.PER_SUBSPACE for n in SS.C002_SUBSPACES}:
        bad.append(("*", f"quota {dict(per)}"))
    for n in SS.C002_SUBSPACES:
        sel = [a["arch_id"] for a in assign if a["subspace"] == n]
        if len(set(sel)) != len(sel):
            bad.append(("*", f"duplicate inside {n}"))
    return bad


def subspace_coverage(name, recs):
    c = coverage(recs)
    c["band_counts"] = Counter(C.band_of(sum(r["static"]["depths"])) for r in recs)
    c["band_counts"] = {str(k): v for k, v in sorted(c["band_counts"].items())}
    c["width_band"] = dict(sorted(Counter(C.width_band(r["spec"]) for r in recs).items()))
    c["family_profiles"] = dict(sorted(Counter("+".join(sorted(SS.spec_families(r["spec"]))) for r in recs).items()))
    c["stage_depths_mean"] = np.round(np.mean([r["static"]["depths"] for r in recs], axis=0), 2).tolist()
    c["distinct_depth_triples"] = len({tuple(r["static"]["depths"]) for r in recs})
    if name in ("s_conv_res", "s_conv_se"):
        added = {"s_conv_res": "res3", "s_conv_se": "seconv3"}[name]
        c["with_added_family"] = sum(added in SS.spec_families(r["spec"]) for r in recs)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    space = NSSv1a()
    root = os.path.join(p["catalog"], space.version)
    before = {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}
    cat = json.load(open(os.path.join(root, "catalog_c10_v1.json")))
    holdout = ({r["arch_id"] for r in cat["cifar10"] if r["role"] in ("val", "test")}
               | {r["arch_id"] for r in cat["cifar100"] if r["role"] in ("val", "test")})
    role500 = {r["arch_id"]: r["role"] for r in cat["cifar10"]}
    existing = {}
    for b in ("C000", "C001", "P012"):
        for r in store.read_batch(os.path.join(root, f"{b}.jsonl")):
            existing.setdefault(r["arch_id"], (b, r))

    new, assign, info = C.build_c002(existing, holdout, space)
    bad = audit(space, new, assign, holdout, existing)
    print(f"C002: {len(new)} new records, {len(assign)} assignments, {len(bad)} problems {bad[:5]}")
    if bad:
        raise SystemExit("C002 does not pass the audit")

    path = os.path.join(root, "C002.jsonl")
    if os.path.exists(path):
        old = store.read_batch(path)
        if [r["arch_id"] for r in old] != [r["arch_id"] for r in new] or old != json.loads(json.dumps(new)):
            raise SystemExit(f"{path} exists and differs from the rule's output: batches are immutable")
        status = "verified"
    elif a.check_only:
        status = "missing"
    else:
        store.write_batch(path, new, existing_ids=existing)
        status = "written"
    print("C002.jsonl:", status)

    rec_of = {aid: r for aid, (_, r) in existing.items()}
    rec_of.update({r["arch_id"]: r for r in new})
    by_sub = {n: [rec_of[x["arch_id"]] for x in assign if x["subspace"] == n] for n in SS.C002_SUBSPACES}
    sets = {n: {r["arch_id"] for r in v} for n, v in by_sub.items()}
    overlap = {f"{x}&{y}": len(sets[x] & sets[y]) for i, x in enumerate(SS.C002_SUBSPACES)
               for y in SS.C002_SUBSPACES[i + 1:]}
    distinct = set().union(*sets.values())
    prior = [{"arch_id": x["arch_id"], "subspace": x["subspace"], "batch": x["source_batch"],
              "catalog500_role": role500.get(x["arch_id"])} for x in assign if x["source_batch"] != "C002"]
    for x in assign:
        r = rec_of[x["arch_id"]]
        x.update(mflops=r["static"]["flops"] / 1e6, mparams=r["static"]["params"] / 1e6,
                 dominant_family=dominant_family(r["spec"]), skips=skip_count(r["spec"]),
                 width_band=C.width_band(r["spec"]), memberships=SS.memberships(r["spec"]))

    # planned F1 jobs: architectures without an F1 CIFAR-10 job elsewhere (C000/C001 get one in N4)
    m = load_manifest(p["splits"], SPLIT)
    prot = P.load(protocol_path(p["protocols"], PROTOCOL))
    need = [rec_of[aid] for aid in sorted(distinct, key=lambda s: [x["arch_id"] for x in assign].index(s))
            if existing.get(aid, ("C002",))[0] not in ("C000", "C001")]
    jobs = [make_job(r, m, prot, 1, CAMPAIGN, "D", r["static"]["input_resolution"]) for r in need]
    ck = [2 * (2 * 4 * r["static"]["params"]) + 2e5 for r in need]      # last+best, weights+momentum, fp32
    manifest = {
        "name": "c002_subspaces_v1", "space_version": space.version, "status": "frozen_label_free",
        "gate": "NSS-0-OR option (a), approved by the author 2026-11-18", "rule": C.RULE, "seed": C.SEED,
        "subspaces": {n: {"label": SS.LABELS[n], "families": list(SS.families(n)), "ops": list(SS.ops(n)),
                          "global_indices": list(SS.global_indices(n)), "cardinality": SS.cardinality(n)}
                      for n in SS.C002_SUBSPACES},
        "design": {"bands": C.BANDS, "band_quota": C.BAND_QUOTA, "tercile_quota": C.TERCILE_QUOTA,
                   "ref_per_band": C.REF_PER_BAND, "pool_factor": C.POOL_FACTOR, "per_subspace": C.PER_SUBSPACE},
        "selection": info,
        "assignments": assign,
        "counts": {"assignments": len(assign), "distinct_arch_id": len(distinct), "new_arch_id": len(new),
                   "in_C000": sum(existing.get(x, ("",))[0] == "C000" for x in distinct),
                   "in_C001": sum(existing.get(x, ("",))[0] == "C001" for x in distinct),
                   "in_P012": sum(existing.get(x, ("",))[0] == "P012" for x in distinct)},
        "overlap_between_subspaces": overlap,
        "overlap_with_existing": prior,
        "roles": {"C002": "subspace_analysis (complementary); surrogate use only in the training role and only by "
                          "an explicit later decision; never validation or test",
                  "excluded_before_selection": "frozen val/test of catalog_c10_v1 (CIFAR-10 and CIFAR-100), "
                                               "Factory partition role T or V, empty network"},
        "coverage": {n: subspace_coverage(n, v) for n, v in by_sub.items()},
        "planned_jobs": {"campaign": CAMPAIGN, "protocol": PROTOCOL, "protocol_status": prot["status"],
                         "protocol_id": prot["protocol_id"], "split_id": SPLIT, "training_seed": 1,
                         "eval_id_status": "provisional until the F1 protocol is frozen at Gate N3 (a protocol "
                                           "change changes protocol_id and therefore every eval_id)",
                         "n_jobs": len(jobs), "jobs": [{"eval_id": j["job_id"], "arch_id": j["arch_id"]} for j in jobs],
                         "reused_from_N4": sum(existing.get(x, ("",))[0] in ("C000", "C001") for x in distinct),
                         "storage": {"result_json_mb": round(len(jobs) * 0.02, 2),
                                     "peak_checkpoint_mb_per_running_job_max": round(max(ck) / 1e6, 1),
                                     "checkpoints_total_mb_if_all_kept": round(sum(ck) / 1e6, 1),
                                     "note": "checkpoints are deleted after completion; estimate, not measured"}},
        "frozen_files_sha256": before,
    }
    manifest["content_sha256"] = ids.sha256_hex(ids.canonical_json({k: manifest[k] for k in
                                                                     ("assignments", "subspaces", "design", "seed")}))
    after = {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}
    if after != before:
        raise SystemExit("a frozen catalog file changed during the build")
    out = os.path.join(root, "c002_subspaces_v1.json")
    if os.path.exists(out):
        if json.load(open(out))["content_sha256"] != manifest["content_sha256"]:
            raise SystemExit(f"{out} differs from the rule's output")
        print("manifest verified", manifest["content_sha256"][:16])
    elif not a.check_only:
        atomic_write_json(out, manifest)
        print("manifest written", manifest["content_sha256"][:16])
    print(json.dumps(manifest["counts"]), "overlap", overlap)
    for n, c in manifest["coverage"].items():
        print(f"  {n:12} MFLOPs {c['mflops_q'][0]}-{c['mflops_q'][-1]} (med {c['mflops_q'][3]}) "
              f"Mparams {c['mparams_q'][0]}-{c['mparams_q'][-1]} bands {c['band_counts']} depth {c['total_depth_hist']}")
    print("excluded", {n: i["excluded"] for n, i in info.items()})
    print("jobs", len(jobs), "storage", manifest["planned_jobs"]["storage"])
    if a.enqueue:
        from benchmark_factory.scheduler.queue import Queue
        os.makedirs(p["queue"], exist_ok=True)
        q = Queue(os.path.join(p["queue"], f"{CAMPAIGN}.sqlite"))
        q.create_campaign(CAMPAIGN, "D", "labeling")
        n = sum(q.enqueue(j, prot["status"], synthetic=False) for j in jobs)
        print(f"enqueued {n} new of {len(jobs)}")


if __name__ == "__main__":
    main()
