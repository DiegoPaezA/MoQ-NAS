"""Build the label-free NSS-v1a catalog artefacts of the benchmark plan (NSS_catalog_design.md).

    python scripts/factory/nss_catalog_build.py [--check-only]

1. verifies C000 (identity, canonical genotype, F0 recomputed, validity, uniqueness);
2. writes P012.jsonl (the 12 pilot architectures of M1/M2/N3) and C001.jsonl (375 stratified new architectures);
3. writes catalog_c10_v1.json: the 500 arch_id of CIFAR-10 with the 400/50/50 surrogate split, the dominant family
   (leave-one-family-out folds), the CIFAR-100 subset of 300 with its 210/45/45 split, coverage and hashes.
Batches are immutable: an existing file is verified against what the rule produces, never overwritten.
"""
import argparse
import json
import os

from _common import paths

from benchmark_factory import ids
from benchmark_factory.catalog import selection as S
from benchmark_factory.catalog import store
from benchmark_factory.io import atomic_write_json
from benchmark_factory.search_space.nss_v1a import NSSv1a


def verify_c000(space, recs):
    bad = []
    for r in recs:
        spec = space.decode(r["genotype"])
        if spec != r["spec"] or space.arch_id(spec) != r["arch_id"]:
            bad.append((r["arch_id"], "identity"))
        if space.canonical_genotype(spec) != r["genotype"]:
            bad.append((r["arch_id"], "not canonical genotype"))
        st = space.static_metrics(spec, (3, 32, 32), 10)
        if st["params"] != r["static"]["params"] or st["flops"] != r["static"]["flops"]:
            bad.append((r["arch_id"], "F0 drift"))
        if space.validate(spec, (3, 32, 32)) or not r["valid"]:
            bad.append((r["arch_id"], "invalid"))
    if len({r["arch_id"] for r in recs}) != len(recs):
        bad.append(("*", "duplicate arch_id"))
    return bad


def write_or_verify(path, recs, check_only):
    if os.path.exists(path):
        old = store.read_batch(path)
        if [r["arch_id"] for r in old] != [r["arch_id"] for r in recs]:
            raise SystemExit(f"{path} exists and differs from the rule's output: batches are immutable")
        return "verified"
    if check_only:
        return "missing"
    store.write_batch(path, recs)
    return "written"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    p = paths()
    space = NSSv1a()
    root = os.path.join(p["catalog"], space.version)
    c000 = store.read_batch(os.path.join(root, "C000.jsonl"))
    bad = verify_c000(space, c000)
    print(f"C000: {len(c000)} records, {len(bad)} problems {bad[:5]}")
    if bad:
        raise SystemExit("C000 does not pass the identity checks")
    ref = S.reference_sample(space)
    pilot = S.pilot12(space, ref)
    print("P012:", write_or_verify(os.path.join(root, "P012.jsonl"), pilot, a.check_only))
    cat, info = S.catalog500(c000, space, ref=ref)
    c001 = [r for r in cat if r["catalog_batch"] == "C001"]
    print("C001:", write_or_verify(os.path.join(root, "C001.jsonl"), c001, a.check_only))
    roles = S.surrogate_split(cat)
    c100, c100_roles = S.cifar100_subset(cat)
    fam = S.family_folds(cat)
    manifest = {
        "name": "catalog_c10_v1", "space_version": space.version, "status": "frozen_label_free",
        "rule": "benchmark_factory.catalog.selection (C000 + catalog500 seed 2027; surrogate_split; cifar100_subset)",
        "batches": {b: ids.file_sha256(os.path.join(root, f"{b}.jsonl")) for b in ("C000", "C001", "P012")
                    if os.path.exists(os.path.join(root, f"{b}.jsonl"))},
        "cifar10": [{"arch_id": r["arch_id"], "batch": r["catalog_batch"], "role": k, "dominant_family": f,
                     "cell": r["catalog_cell"]} for r, k, f in zip(cat, roles, fam)],
        "cifar100": [{"arch_id": r["arch_id"], "role": k} for r, k in zip(c100, c100_roles)],
        "pilot12": [{"arch_id": r["arch_id"], "role": r["pilot_role"], "seed_repeats": r["pilot_seed_repeats"],
                     "mflops": r["static"]["flops"] / 1e6, "mparams": r["static"]["params"] / 1e6,
                     "depths": r["static"]["depths"], "dominant_family": S.dominant_family(r["spec"]),
                     "spec": r["spec"]} for r in pilot],
        "stratification": info,
        "coverage": {"reference_10k": S.coverage(ref), "catalog500": S.coverage(cat),
                     "train400": S.coverage([r for r, k in zip(cat, roles) if k == "train"]),
                     "val50": S.coverage([r for r, k in zip(cat, roles) if k == "val"]),
                     "test50": S.coverage([r for r, k in zip(cat, roles) if k == "test"]),
                     "cifar100_300": S.coverage(c100)},
        "second_block": "100 active-learning architectures are added to the CIFAR-10 training role only, after the "
                        "first surrogate (NSS_catalog_design.md §4); they are not part of this manifest",
    }
    manifest["content_sha256"] = ids.sha256_hex(ids.canonical_json({k: manifest[k] for k in ("cifar10", "cifar100",
                                                                                                "pilot12")}))
    out = os.path.join(root, "catalog_c10_v1.json")
    if os.path.exists(out):
        old = json.load(open(out))
        if old["content_sha256"] != manifest["content_sha256"]:
            raise SystemExit(f"{out} differs from the rule's output")
        print("manifest verified", manifest["content_sha256"][:16])
    elif not a.check_only:
        atomic_write_json(out, manifest)
        print("manifest written", manifest["content_sha256"][:16])
    for r in manifest["pilot12"]:
        print(f"  {r['role']:>16} {r['arch_id']} {r['mflops']:8.1f} MFLOPs {r['mparams']:5.2f} M depths "
              f"{r['depths']} fam {r['dominant_family']} rep={r['seed_repeats']}")
    from collections import Counter
    print("roles", Counter(roles), "c100", Counter(c100_roles), "c100 from C000", sum(r['catalog_batch'] == 'C000' for r in c100))
    print("coverage 500:", json.dumps(manifest["coverage"]["catalog500"])[:600])


if __name__ == "__main__":
    main()
