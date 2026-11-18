"""Label-free selection rules of NSS-v1a architectures (docs/benchmark_factory/NSS_catalog_design.md).

Every rule depends only on the space, F0 (parameters, FLOPs, depths), the operations of the canonical spec and a
seed. None reads an accuracy, a loss, a search trace or the name of an optimizer, so the catalog is independent of
the algorithms that will later be compared on it.

- ``reference_sample``: 125 depth strata x 80 draws (``depth_stratified_v1``, seed 2026); strata with fewer than 80
  canonical architectures are taken whole (9717 records). It defines the cost quantiles used below.
- ``pilot12``: 9 FLOPs quantiles of the reference sample, each with a different dominant family while families
  remain, plus 3 structural extremes (all ``mbconv3_w``: activation/memory bound; all ``dwsep3_w``: depthwise;
  all ``conv5_w``: the largest network of the space). ``PILOT_SEED_REPEATS`` names the 7 that get 2 extra seeds.
- ``catalog500``: the 125 records of C000 (one per depth stratum) + 375 drawn by a stratified design over
  (total depth band x FLOPs tercile x skip-count band) with quotas proportional to the reference sample; inside a
  cell the draw maximises operation-family diversity.
- ``surrogate_split``: 400 / 50 / 50 (train / validation / test) by canonical architecture, stratified by FLOPs
  decile and dominant family, fixed by a hash of (salt, arch_id) inside each cell; done before any label exists.
- ``cifar100_subset``: 300 of the 500 by the same stratification (same arch_id), split 210 / 45 / 45 by the same rule.
- ``family_folds``: leave-one-family-out groups (dominant family) for the generalisation test of the surrogate.
"""
import hashlib
from collections import Counter

import numpy as np

from .. import SCHEMA_VERSION, ids
from ..search_space.nss_v1a import FAMILIES, NON_SKIP, SLOTS, STAGES, NSSv1a
from .sampler import DEPTH_STRATA, depth_stratified, make_record

REF_SEED = 2026
REF_PER_STRATUM = 80
PILOT_QUANTILES = (0.02, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.98)
PILOT_EXTREMES = ("mbconv3_w", "dwsep3_w", "conv5_w")
# 7 of the 12 get two extra training seeds in N3 (variance between seeds across the cost range + memory extreme)
PILOT_SEED_REPEATS = ("q0.10", "q0.25", "q0.50", "q0.75", "q0.90", "q0.98", "all_mbconv3_w")
SPLIT_SALT = "nss-surrogate-split-v1:"


def _h(salt, aid):
    return int(hashlib.sha256((salt + aid).encode()).hexdigest()[:15], 16)


def families(spec):
    return [op.rsplit("_", 1)[0] for st in spec["stages"] for op in st]


def dominant_family(spec):
    f = families(spec)
    if not f:
        return "none"
    c = Counter(f)
    top = max(c.values())
    return next(x for x in FAMILIES if c.get(x) == top)        # ties broken by the fixed family order


def skip_count(spec):
    return STAGES * SLOTS - sum(len(s) for s in spec["stages"])


def reference_sample(space=None):
    space = space or NSSv1a()
    return depth_stratified(space, REF_PER_STRATUM, REF_SEED, batch="R10K")


def _uniform_record(space, op, batch):
    spec = {"stages": [[op] * SLOTS for _ in range(STAGES)]}
    r = make_record(space, space.canonical_genotype(spec), (3, 32, 32), 10, f"uniform_family:{op}", 0, batch)
    r["stratum"] = [SLOTS] * STAGES
    return r


def pilot12(space=None, ref=None):
    space = space or NSSv1a()
    ref = ref if ref is not None else reference_sample(space)
    flops = np.array([r["static"]["flops"] for r in ref], dtype=float)
    order = np.argsort(flops, kind="stable")
    out, used_fam, used_id = [], set(), set()
    for q in PILOT_QUANTILES:
        target = q * (len(order) - 1)
        cand = sorted(range(len(order)), key=lambda k: (abs(k - target), k))
        if len(used_fam) >= len(FAMILIES):
            used_fam = set()
        pick = None
        for k in cand[:400]:                                  # nearest in rank, new dominant family if possible
            r = ref[order[k]]
            if r["arch_id"] in used_id:
                continue
            if dominant_family(r["spec"]) not in used_fam:
                pick = r
                break
        if pick is None:
            pick = next(ref[order[k]] for k in cand if ref[order[k]]["arch_id"] not in used_id)
        used_fam.add(dominant_family(pick["spec"]))
        used_id.add(pick["arch_id"])
        rec = dict(pick, catalog_batch="P012", pilot_role=f"q{q:.2f}",
                   flops_rank_quantile=float(np.searchsorted(np.sort(flops), pick["static"]["flops"]) / len(flops)))
        out.append(rec)
    for op in PILOT_EXTREMES:
        rec = _uniform_record(space, op, "P012")
        rec["pilot_role"] = f"all_{op}"
        rec["flops_rank_quantile"] = float(np.searchsorted(np.sort(flops), rec["static"]["flops"]) / len(flops))
        out.append(rec)
    for r in out:
        r["pilot_seed_repeats"] = r["pilot_role"] in PILOT_SEED_REPEATS
    return out


# ------------------------------------------------------------------ catalog of 500

def _cell(r, flops_cuts):
    d = sum(r["static"]["depths"])
    depth_band = 0 if d <= 4 else (1 if d <= 8 else 2)
    f = r["static"]["flops"]
    tercile = int(np.searchsorted(flops_cuts, f, side="right"))
    sk = skip_count(r["spec"])
    skip_band = 0 if sk <= 3 else (1 if sk <= 7 else 2)
    return depth_band, tercile, skip_band


def catalog500(c000, space=None, seed=2027, n_new=375, ref=None):
    """C000 (125) + n_new stratified new canonical architectures, disjoint from C000 by arch_id."""
    space = space or NSSv1a()
    ref = ref if ref is not None else reference_sample(space)
    flops_cuts = np.quantile([r["static"]["flops"] for r in ref], [1 / 3, 2 / 3])
    ref_cells = Counter(_cell(r, flops_cuts) for r in ref)
    total = sum(ref_cells.values())
    # largest-remainder apportionment of n_new over the 27 cells, proportional to the reference sample
    raw = {c: n_new * k / total for c, k in ref_cells.items()}
    quota = {c: int(np.floor(v)) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (-(raw[c] - quota[c]), c))[:n_new - sum(quota.values())]:
        quota[c] += 1
    rng = np.random.default_rng(int(seed))
    seen = {r["arch_id"] for r in c000}
    pool = {}
    tries = 0
    while any(len(pool.get(c, [])) < 4 * q for c, q in quota.items() if q) and tries < 2_000_000:
        tries += 1
        d = DEPTH_STRATA[int(rng.integers(len(DEPTH_STRATA)))]
        spec = {"stages": [[NON_SKIP[i] for i in rng.integers(0, len(NON_SKIP), ds)] for ds in d]}
        aid = space.arch_id(spec)
        if aid in seen:
            continue
        r = make_record(space, space.canonical_genotype(spec), (3, 32, 32), 10, "stratified_cells_v1", seed, "C001")
        r["stratum"] = list(d)
        c = _cell(r, flops_cuts)
        if quota.get(c, 0) and len(pool.setdefault(c, [])) < 4 * quota[c]:
            pool[c].append(r)
            seen.add(aid)
    new = []
    for c in sorted(quota):
        q = quota[c]
        if not q:
            continue
        cand, picked, fam_count = list(pool.get(c, [])), [], Counter()
        if len(cand) < q:
            raise RuntimeError(f"cell {c}: only {len(cand)} candidates for a quota of {q}")
        while len(picked) < q:                             # greedy family diversity, ties by draw order
            best = min(range(len(cand)), key=lambda k: (fam_count[dominant_family(cand[k]["spec"])], k))
            r = cand.pop(best)
            fam_count[dominant_family(r["spec"])] += 1
            r["catalog_cell"] = list(c)
            picked.append(r)
        new.extend(picked)
    out = [dict(r, catalog_cell=list(_cell(r, flops_cuts))) for r in c000] + new
    assert len({r["arch_id"] for r in out}) == len(out) == len(c000) + n_new
    return out, {"quota": {str(k): v for k, v in sorted(quota.items())}, "flops_cuts": flops_cuts.tolist(),
                 "draws": tries}


# ------------------------------------------------------------------ splits of the surrogate

def _split_cells(records):
    f = np.array([r["static"]["flops"] for r in records], dtype=float)
    dec = np.quantile(f, np.linspace(0.1, 0.9, 9))
    return [(int(np.searchsorted(dec, r["static"]["flops"], side="right")), dominant_family(r["spec"]))
            for r in records]


def stratified_partition(records, sizes, salt=SPLIT_SALT):
    """Assign ``sizes`` = {role: n} by canonical architecture: records are ordered inside (FLOPs decile, dominant
    family) cells by hash(salt, arch_id), the cells are interleaved, and roles are dealt by largest remainder so
    every role sees the same mixture of cost and family. Deterministic; no label is read."""
    n = len(records)
    if sum(sizes.values()) != n:
        raise ValueError("sizes must add up to the number of records")
    cells = _split_cells(records)
    by = {}
    for i, c in enumerate(cells):
        by.setdefault(c, []).append(i)
    order = []
    for c in sorted(by):
        order.extend(sorted(by[c], key=lambda i: _h(salt, records[i]["arch_id"])))
    roles = list(sizes)
    acc = {k: 0.0 for k in roles}
    got = {k: 0 for k in roles}
    out = [None] * n
    for i in order:                                     # systematic allocation along the stratified order
        for k in roles:
            acc[k] += sizes[k] / n
        k = max(roles, key=lambda k: (acc[k] - got[k], -roles.index(k)))
        out[i] = k
        got[k] += 1
    assert got == sizes, (got, sizes)
    return out


def surrogate_split(records):
    return stratified_partition(records, {"train": 400, "val": 50, "test": 50})


def cifar100_subset(records, n=300, salt="nss-c100-subset-v1:"):
    """``n`` of the catalog by the same stratification (label-free), then 210 / 45 / 45."""
    roles = stratified_partition(records, {"in": n, "out": len(records) - n}, salt=salt)
    sub = [r for r, k in zip(records, roles) if k == "in"]
    split = stratified_partition(sub, {"train": int(0.7 * n), "val": int(0.15 * n), "test": n - int(0.7 * n) - int(0.15 * n)},
                                 salt=salt + "split:")
    return sub, split


def family_folds(records):
    return [dominant_family(r["spec"]) for r in records]


def coverage(records):
    f = np.array([r["static"]["flops"] for r in records], dtype=float) / 1e6
    p = np.array([r["static"]["params"] for r in records], dtype=float) / 1e6
    d = np.array([sum(r["static"]["depths"]) for r in records])
    fam = Counter(dominant_family(r["spec"]) for r in records)
    ops = Counter(op for r in records for st in r["spec"]["stages"] for op in st)
    return {"n": len(records), "mflops_q": np.round(np.quantile(f, [0, .1, .25, .5, .75, .9, 1]), 1).tolist(),
            "mparams_q": np.round(np.quantile(p, [0, .1, .25, .5, .75, .9, 1]), 2).tolist(),
            "total_depth_hist": np.bincount(d, minlength=13).tolist(), "dominant_family": dict(sorted(fam.items())),
            "op_counts": dict(sorted(ops.items())),
            "skip_hist": np.bincount([skip_count(r["spec"]) for r in records], minlength=13).tolist(),
            "schema_version": SCHEMA_VERSION}
