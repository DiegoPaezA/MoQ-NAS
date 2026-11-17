"""Catalog generators. They depend only on the space and a seed: never on an optimizer, labels or results.

``depth_stratified_v1`` (decision N1-b (a)): canonical NSS-v1a architectures, equal quota per depth stratum
(d1, d2, d3) in {0..4}^3 (125 strata); inside a stratum every stage draws its d_s non-skip operations uniformly
and independently (order matters, repetitions allowed), i.e. uniform over the canonical architectures of that
stratum. F0 is recorded for every record so that cost coverage can be audited and, later, balanced.

``uniform_genotype_v1``: uniform genotypes (the engine's initial prior); kept for comparison only.
"""
import itertools

import numpy as np

from .. import SCHEMA_VERSION, ids
from ..search_space.nss_v1a import NON_SKIP, SLOTS, STAGES

DEPTH_STRATA = tuple(itertools.product(range(SLOTS + 1), repeat=STAGES))
assert len(DEPTH_STRATA) == 125


def make_record(space, genotype, input_shape, num_classes, generator, seed, batch):
    spec = space.decode(genotype)
    aid = space.arch_id(spec)
    return {"arch_id": aid, "space_version": space.version, "schema_version": SCHEMA_VERSION,
            "genotype": [int(x) for x in genotype], "spec": spec,
            "static": space.static_metrics(spec, tuple(input_shape), int(num_classes)),
            "valid": not space.validate(spec, tuple(input_shape)), "generator": generator,
            "generator_seed": int(seed), "catalog_batch": batch,
            "partition_bucket": ids.partition_bucket(aid), "partition_role": ids.partition_role(aid)}


def depth_stratified(space, per_stratum: int, seed: int, input_shape=(3, 32, 32), num_classes=10,
                     batch="C000", strata=DEPTH_STRATA):
    if space.version != "NSS-v1a":
        raise ValueError("depth_stratified_v1 is defined for NSS-v1a")
    rng = np.random.default_rng(int(seed))
    out, seen = [], set()
    for d in strata:
        n_distinct = 1
        for ds in d:
            n_distinct *= len(NON_SKIP) ** ds
        quota = min(per_stratum, n_distinct)
        got, tries = 0, 0
        while got < quota:
            tries += 1
            if tries > 100 * quota + 100:
                raise RuntimeError(f"stratum {d}: could not draw {quota} distinct architectures")
            spec = {"stages": [[NON_SKIP[i] for i in rng.integers(0, len(NON_SKIP), ds)] for ds in d]}
            g = space.canonical_genotype(spec)
            aid = space.arch_id(spec)
            if aid in seen:
                continue
            seen.add(aid)
            r = make_record(space, g, input_shape, num_classes, "depth_stratified_v1", seed, batch)
            r["stratum"] = list(d)
            out.append(r)
            got += 1
    return out


def uniform_genotypes(space, n: int, seed: int, input_shape=(3, 32, 32), num_classes=10, batch="U000"):
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(n):
        g = [int(rng.integers(0, a)) for a in space.alphabet_sizes]
        out.append(make_record(space, g, input_shape, num_classes, "uniform_genotype_v1", seed, batch))
    return out
