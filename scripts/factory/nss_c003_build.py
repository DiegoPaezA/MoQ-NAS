"""Build and audit catalog C003 (1000 additional architectures for the surrogate; label-free, no training).

    python scripts/factory/nss_c003_build.py [--check-only]

1. hashes C000 / C001 / C002 / P012 / catalog_c10_v1.json before and after (they must not change);
2. selects 1000 architectures with benchmark_factory.catalog.c003 (rule fixed in its docstring);
3. audits every record: identity, canonical genotype, validity, F0 recomputed and equal to the built network, skip synonyms,
   disjointness from the previous batches, partition role S;
4. writes C003.jsonl (immutable: an existing file is verified, never overwritten) and c003_extension_v1.json.
"""
import argparse
import json
import os
import random
from collections import Counter

import numpy as np
from _common import paths

from benchmark_factory import ids
from benchmark_factory.catalog import c003 as C
from benchmark_factory.catalog import store
from benchmark_factory.catalog.selection import coverage, dominant_family
from benchmark_factory.io import atomic_write_json
from benchmark_factory.search_space.base import count_flops, count_params
from benchmark_factory.search_space.nss_v1a import NSSv1a

FROZEN = ("C000.jsonl", "C001.jsonl", "C002.jsonl", "P012.jsonl", "catalog_c10_v1.json")


def audit(space, recs, previous):
    bad, rng = [], random.Random(C.SEED)
    from nss_c002_build import synonyms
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
        for g in synonyms(space, spec, rng, n=2):
            if space.arch_id(space.decode(g)) != aid:
                bad.append((aid, "synonym with another arch_id"))
        if aid in previous:
            bad.append((aid, "already in a previous batch"))
        if ids.partition_role(aid) != "S":
            bad.append((aid, "partition role"))
    if len({r["arch_id"] for r in recs}) != len(recs):
        bad.append(("*", "duplicates"))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    space = NSSv1a()
    root = os.path.join(p["catalog"], space.version)
    before = {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}
    previous = {r["arch_id"] for b in ("C000", "C001", "C002", "P012") for r in store.read_batch(os.path.join(root, f"{b}.jsonl"))}
    new, info = C.build_c003(previous, space)
    bad = audit(space, new, previous)
    print(f"C003: {len(new)} new records, {len(bad)} problems {bad[:5]}; draws {info['draws']}, skipped {info['skipped']}")
    if bad:
        raise SystemExit("C003 does not pass the audit")
    path = os.path.join(root, "C003.jsonl")
    if os.path.exists(path):
        if store.read_batch(path) != json.loads(json.dumps(new)):
            raise SystemExit(f"{path} exists and differs from the rule's output: batches are immutable")
        status = "verified"
    elif a.check_only:
        status = "missing"
    else:
        store.write_batch(path, new, existing_ids=previous)
        status = "written"
    print("C003.jsonl:", status)
    if a.check_only:
        return
    after = {f: ids.file_sha256(os.path.join(root, f)) for f in FROZEN}
    if before != after:
        raise SystemExit("a frozen file changed")
    old_rows = json.load(open(os.path.join(root, "catalog_c10_v1.json")))["cifar10"]
    byrole = {k: [r for r in new if r["surrogate_role"] == k] for k in C.ROLE_SIZES}
    man = {"name": "c003_extension_v1", "space_version": space.version, "status": "frozen_label_free", "decision": "author, 2026-11-22",
           "rule": info["rule"], "seed": info["seed"], "n_new": len(new), "roles": {k: len(v) for k, v in byrole.items()},
           "previous_roles_unchanged": dict(Counter(r["role"] for r in old_rows)), "info": info,
           "frozen_sha256": after, "c003_sha256": ids.file_sha256(path),
           "coverage": {"all": coverage(new), **{k: coverage(v) for k, v in byrole.items()}},
           "family_by_role": {k: dict(sorted(Counter(dominant_family(r["spec"]) for r in v).items())) for k, v in byrole.items()},
           "rows": [{"arch_id": r["arch_id"], "role": r["surrogate_role"], "cell": r["catalog_cell"]} for r in new]}
    atomic_write_json(os.path.join(root, "c003_extension_v1.json"), man)
    print("roles", man["roles"], "| flops Mflops quantiles", man["coverage"]["all"]["mflops_q"], "| depth hist", man["coverage"]["all"]["total_depth_hist"])
    print("families", man["coverage"]["all"]["dominant_family"])


if __name__ == "__main__":
    main()
