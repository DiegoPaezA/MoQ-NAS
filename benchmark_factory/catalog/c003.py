"""Catalog extension C003 (N5, decided by the author 2026-11-22): 1000 additional canonical NSS-v1a architectures to enlarge the
surrogate's labeled set from 500 to 1500. Label-free: nothing here reads an accuracy, a loss or a search trace.

Rule ``stratified_cells_v1`` EXACTLY as C001 (``selection.catalog500``): quotas over the 27 cells (depth band x FLOPs tercile x
skip band) proportional to the reference sample (same ``reference_sample`` and same FLOPs cuts), a candidate pool of
4 x quota per cell, greedy family diversity inside the cell. Differences, all declared:
  - new seed (``SEED``) and batch id C003;
  - architectures already in C000 / C001 / C002 / P012 are excluded (counts reported);
  - only architectures whose factory partition role is S (hash bucket < 70, as C002) are eligible;
  - roles of the new architectures: 800 train / 100 val / 100 test by ``stratified_partition`` (same cells as the C001 split:
    FLOPs decile x dominant family) with its own salt. The roles of the 500 existing architectures do NOT change.
"""
from collections import Counter

import numpy as np

from .. import ids
from ..search_space.nss_v1a import NON_SKIP, NSSv1a
from .sampler import DEPTH_STRATA, make_record
from .selection import REF_PER_STRATUM, _cell, dominant_family, reference_sample, stratified_partition

SEED = 2031
N_NEW = 1000
BATCH = "C003"
RULE = "stratified_cells_v1 (as C001) + exclusion of C000/C001/C002/P012 + partition role S"
ROLE_SALT = "nss-surrogate-split-c003-v1:"
ROLE_SIZES = {"train": 800, "val": 100, "test": 100}


def build_c003(excluded_ids, space=None, seed=SEED, n_new=N_NEW, ref=None, batch=BATCH, rule=RULE, role_sizes=None,
               role_salt=ROLE_SALT):
    """The defaults build C003; later batches (c004.py) change only the seed, size, batch id, role sizes and rule text."""
    space = space or NSSv1a()
    ref = ref if ref is not None else reference_sample(space)
    cuts = np.quantile([r["static"]["flops"] for r in ref], [1 / 3, 2 / 3])
    ref_cells = Counter(_cell(r, cuts) for r in ref)
    total = sum(ref_cells.values())
    raw = {c: n_new * k / total for c, k in ref_cells.items()}
    quota = {c: int(np.floor(v)) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (-(raw[c] - quota[c]), c))[:n_new - sum(quota.values())]:
        quota[c] += 1
    rng = np.random.default_rng(int(seed))
    seen = set(excluded_ids)
    pool, tries, skipped = {}, 0, Counter()
    while any(len(pool.get(c, [])) < 4 * q for c, q in quota.items() if q) and tries < 4_000_000:
        tries += 1
        d = DEPTH_STRATA[int(rng.integers(len(DEPTH_STRATA)))]
        spec = {"stages": [[NON_SKIP[i] for i in rng.integers(0, len(NON_SKIP), ds)] for ds in d]}
        aid = space.arch_id(spec)
        if aid in seen:
            skipped["already_known_or_repeated"] += 1
            continue
        if ids.partition_role(aid) != "S":
            skipped["partition_not_S"] += 1
            continue
        r = make_record(space, space.canonical_genotype(spec), (3, 32, 32), 10, "stratified_cells_v1", seed, batch)
        r["stratum"] = list(d)
        c = _cell(r, cuts)
        if quota.get(c, 0) and len(pool.setdefault(c, [])) < 4 * quota[c]:
            pool[c].append(r)
            seen.add(aid)
    new = []
    for c in sorted(quota):
        q = quota[c]
        if not q:
            continue
        cand, picked, fam = list(pool.get(c, [])), [], Counter()
        if len(cand) < q:
            raise RuntimeError(f"cell {c}: only {len(cand)} candidates for a quota of {q}")
        while len(picked) < q:
            best = min(range(len(cand)), key=lambda k: (fam[dominant_family(cand[k]["spec"])], k))
            r = cand.pop(best)
            fam[dominant_family(r["spec"])] += 1
            r["catalog_cell"] = list(c)
            picked.append(r)
        new.extend(picked)
    assert len({r["arch_id"] for r in new}) == len(new) == n_new
    roles = stratified_partition(new, role_sizes or ROLE_SIZES, salt=role_salt)
    for r, k in zip(new, roles):
        r["surrogate_role"] = k
    return new, {"quota": {str(k): v for k, v in sorted(quota.items())}, "flops_cuts": cuts.tolist(), "draws": tries,
                 "skipped": dict(skipped), "seed": seed, "rule": rule}
