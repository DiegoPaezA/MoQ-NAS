"""Catalog C002: label-free selection inside four NSS-v1a subspaces (Gate NSS-0-OR (a);
docs/benchmark_factory/NSS_C002_subspace_design.md). Fixed before the catalog was generated.

Rule ``c002_subspace_v1`` (the same for the four subspaces, so the samples are comparable):

1. Population: canonical NSS-v1a architectures whose operations all belong to the subspace (``skip`` allowed, both
   widths of every family). The empty network (depth 0) is excluded: it belongs to every subspace and is already
   in C000, where it serves as the common anchor.
2. Depth bands of the total depth: B1 = 1-4, B2 = 5-8, B3 = 9-12, quotas 13 / 14 / 13 (40 per subspace), so the
   sample is not concentrated in shallow networks.
3. Cost terciles conditional on the band: a reference sample of the subspace (REF_PER_BAND draws per band: depth
   triple uniform among the triples of the band, operations uniform over the subspace) gives the FLOPs terciles of
   each band. Quotas per (band, tercile): 13 -> 4/5/4, 14 -> 5/4/5. Low, medium and high cost are therefore
   represented at every depth, and the cost range follows width and family, not only depth.
4. Candidates are drawn with the same generator (independent stream) until every cell has POOL_FACTOR x quota.
   Excluded before selection (never replaced silently; counts are reported):
   - architectures in a frozen holdout: validation or test role of the CIFAR-10 surrogate split or of the CIFAR-100
     subset of ``catalog_c10_v1.json``;
   - architectures whose Factory partition role (hash bucket, data_partitions.md §2.1) is T or V;
   - the empty network.
5. Inside a cell the pick is greedy: minimum number of already selected architectures (in this subspace) with the
   same depth triple + the same width band (share of ``_w`` operations < 1/3, 1/3-2/3, > 2/3), ties by draw order.
   Family composition is NOT balanced: each subspace keeps the composition its own alphabet produces, the same rule
   for all four (balancing it would change the population that the distributions describe).
6. The four subspaces are sampled independently; an architecture selected for two subspaces (possible for
   conv-only architectures, which belong to three) counts once as an architecture and once per assignment.
7. Architectures already in C000 / C001 / P012 (training role only, by rule 4) are kept as assignments and reuse
   their record and future labels; C002.jsonl contains only the new arch_id.

Nothing here reads an accuracy, a loss or a search trace.
"""
import itertools
from collections import Counter

import numpy as np

from .. import ids
from ..search_space import nss_subspaces as SS
from ..search_space.nss_v1a import SLOTS, STAGES, NSSv1a
from .sampler import make_record

RULE = "c002_subspace_v1"
SEED = 2028
BANDS = ((1, 4), (5, 8), (9, 12))
BAND_QUOTA = (13, 14, 13)
TERCILE_QUOTA = {13: (4, 5, 4), 14: (5, 4, 5)}
REF_PER_BAND = 3000
POOL_FACTOR = 8
PER_SUBSPACE = sum(BAND_QUOTA)
assert PER_SUBSPACE == 40


def band_of(total_depth):
    for k, (lo, hi) in enumerate(BANDS):
        if lo <= total_depth <= hi:
            return k
    return None


def triples(band):
    lo, hi = BANDS[band]
    return [t for t in itertools.product(range(SLOTS + 1), repeat=STAGES) if lo <= sum(t) <= hi]


def width_band(spec):
    ops = [op for st in spec["stages"] for op in st]
    w = sum(op.endswith("_w") for op in ops) / len(ops)
    return 0 if w < 1 / 3 else (1 if w <= 2 / 3 else 2)


def _draw(rng, space, name, band, tri):
    ns = SS.non_skip_ops(name)
    d = tri[int(rng.integers(len(tri)))]
    spec = {"stages": [[ns[i] for i in rng.integers(0, len(ns), ds)] for ds in d]}
    return spec, d


def reference_cuts(space, name, k):
    """FLOPs terciles of each band, from REF_PER_BAND draws of the subspace (stream [SEED, k, 0])."""
    rng = np.random.default_rng([SEED, k, 0])
    cuts = []
    for b in range(len(BANDS)):
        tri = triples(b)
        f = [space.static_metrics(_draw(rng, space, name, b, tri)[0], (3, 32, 32), 10)["flops"]
             for _ in range(REF_PER_BAND)]
        cuts.append(np.quantile(f, [1 / 3, 2 / 3]).tolist())
    return cuts


def select_subspace(name, k, holdout_ids, space=None):
    """40 records of subspace ``name`` (index ``k`` in C002_SUBSPACES) + selection info."""
    space = space or NSSv1a()
    cuts = reference_cuts(space, name, k)
    quota = {}
    for b, nb in enumerate(BAND_QUOTA):
        for t, q in enumerate(TERCILE_QUOTA[nb]):
            quota[(b, t)] = q
    rng = np.random.default_rng([SEED, k, 1])
    tris = [triples(b) for b in range(len(BANDS))]
    pool, seen, excluded, draws = {c: [] for c in quota}, set(), Counter(), 0
    while any(len(pool[c]) < POOL_FACTOR * q for c, q in quota.items()):
        draws += 1
        if draws > 2_000_000:
            raise RuntimeError(f"{name}: could not fill the candidate pools")
        b = draws % len(BANDS)                        # bands visited in turn: every pool fills at the same pace
        spec, d = _draw(rng, space, name, b, tris[b])
        aid = space.arch_id(spec)
        if aid in seen:
            continue
        seen.add(aid)
        if aid in holdout_ids:
            excluded["frozen_holdout"] += 1
            continue
        if ids.partition_role(aid) != "S":
            excluded["partition_role_T_or_V"] += 1
            continue
        f = space.static_metrics(spec, (3, 32, 32), 10)["flops"]
        c = (b, int(np.searchsorted(cuts[b], f, side="right")))
        if len(pool[c]) < POOL_FACTOR * quota[c]:
            pool[c].append((spec, d))
    picked, n_tri, n_wid = [], Counter(), Counter()
    for c in sorted(quota):
        cand = list(pool[c])
        for _ in range(quota[c]):
            j = min(range(len(cand)), key=lambda i: (n_tri[tuple(cand[i][1])] + n_wid[width_band(cand[i][0])], i))
            spec, d = cand.pop(j)
            n_tri[tuple(d)] += 1
            n_wid[width_band(spec)] += 1
            picked.append({"spec": spec, "stratum": list(d), "cell": list(c)})
    assert len(picked) == PER_SUBSPACE and len({space.arch_id(p["spec"]) for p in picked}) == PER_SUBSPACE
    info = {"flops_terciles_by_band": cuts, "quota": {f"{b},{t}": q for (b, t), q in sorted(quota.items())},
            "draws": draws, "distinct_candidates_seen": len(seen), "excluded": dict(excluded),
            "stream": {"reference": [SEED, k, 0], "candidates": [SEED, k, 1]}}
    return picked, info


def build_c002(existing, holdout_ids, space=None):
    """existing: {arch_id: (batch, record)} of C000/C001/P012. Returns (new_records, assignments, info)."""
    space = space or NSSv1a()
    assign, info, new = [], {}, {}
    for k, name in enumerate(SS.C002_SUBSPACES):
        picked, info[name] = select_subspace(name, k, holdout_ids, space)
        for p in picked:
            aid = space.arch_id(p["spec"])
            if aid in existing:
                source = existing[aid][0]
            else:
                source = "C002"
                if aid not in new:
                    r = make_record(space, space.canonical_genotype(p["spec"]), (3, 32, 32), 10, RULE, SEED, "C002")
                    r["stratum"] = p["stratum"]
                    new[aid] = r
            assign.append({"subspace": name, "arch_id": aid, "source_batch": source, "band": p["cell"][0],
                           "flops_tercile": p["cell"][1], "depths": p["stratum"]})
    for r in new.values():
        r["c002_subspaces"] = sorted({a["subspace"] for a in assign if a["arch_id"] == r["arch_id"]},
                                     key=SS.C002_SUBSPACES.index)
        r["c002_memberships"] = SS.memberships(r["spec"])
    return list(new.values()), assign, info
