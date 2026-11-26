"""Selection of the S3 architectures (surrogate plan v2, §2 and the S3 addendum). No accuracy is read here.

- Random block: ``f2_selection.select_s2`` over the F1 labeled architectures still without an F2 label (``QUOTAS``).
- Active block (batch C005): a large pool of NEW canonical architectures of partition role S, drawn uniformly as in the
  catalog (depth stratum, then operations) and independent of any optimizer; the FRONT REGION is the set whose PREDICTED
  accuracy is within ``EPSILON`` points of the best predicted accuracy among the pool architectures with no more FLOPs.
  ``N_ACTIVE`` are drawn from it, the same number in every FLOPs decile of the region; in each decile a quarter is the
  sealed front test and the rest joins the training data."""
from collections import Counter

import numpy as np

from .. import ids
from ..search_space.nss_v1a import NON_SKIP, NSSv1a
from .sampler import DEPTH_STRATA, make_record

RANDOM_SEED = 2044
QUOTAS = {"train": 465, "val": 35}          # 35 = every validation architecture left
POOL_SEED = 2045
DRAW_SEED = 2046
POOL_SIZE = 50_000
EPSILON = 1.0
N_ACTIVE = 200
BINS = 10
FRONT_TEST_PER_BIN = 5
BATCH = "C005"
RULE = "predicted_front_region_v1"


def build_pool(excluded_ids, space=None, n=POOL_SIZE, seed=POOL_SEED):
    """``n`` new canonical architectures of partition role S, none in ``excluded_ids``. Returns (records, info)."""
    space = space or NSSv1a()
    rng = np.random.default_rng(int(seed))
    seen, out, skipped, draws = set(excluded_ids), [], Counter(), 0
    while len(out) < n and draws < 20 * n + 1000:
        draws += 1
        d = DEPTH_STRATA[int(rng.integers(len(DEPTH_STRATA)))]
        spec = {"stages": [[NON_SKIP[i] for i in rng.integers(0, len(NON_SKIP), ds)] for ds in d]}
        aid = space.arch_id(spec)
        if aid in seen:
            skipped["already_known_or_repeated"] += 1
            continue
        if ids.partition_role(aid) != "S":
            skipped["partition_not_S"] += 1
            continue
        r = make_record(space, space.canonical_genotype(spec), (3, 32, 32), 10, RULE, seed, BATCH)
        r["stratum"] = list(d)
        seen.add(aid)
        out.append(r)
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} of {n} candidates")
    return out, {"pool_seed": int(seed), "pool": n, "draws": draws, "skipped": dict(skipped)}


def front_region(acc, flops, epsilon=EPSILON):
    """Boolean mask: acc >= (best acc among the items with FLOPs <= its own) - epsilon. Higher acc and lower FLOPs are better."""
    acc, flops = np.asarray(acc, float), np.asarray(flops, float)
    order = np.lexsort((-acc, flops))
    best = np.maximum.accumulate(acc[order])
    last = np.searchsorted(flops[order], flops[order], side="right") - 1      # items with equal FLOPs count for each other
    mask = np.zeros(len(acc), bool)
    mask[order] = acc[order] >= best[last] - epsilon
    return mask


def draw_active(flops, mask, n=N_ACTIVE, bins=BINS, test_per_bin=FRONT_TEST_PER_BIN, seed=DRAW_SEED):
    """[(index, role, bin)]: ``n // bins`` uniform draws in every FLOPs quantile bin of the region."""
    region = np.flatnonzero(mask)
    per = n // bins
    if per * bins != n or test_per_bin >= per:
        raise ValueError("n must be a multiple of bins and larger than the test share")
    if len(region) < n:
        raise ValueError(f"the front region holds {len(region)} architectures, {n} requested")
    ordered = region[np.argsort(np.asarray(flops)[region], kind="stable")]
    rng = np.random.default_rng(int(seed))
    out = []
    for b, chunk in enumerate(np.array_split(ordered, bins)):
        if len(chunk) < per:
            raise ValueError(f"bin {b} holds {len(chunk)} architectures, {per} requested")
        pick = rng.choice(chunk, size=per, replace=False)                       # already in random order
        out += [(int(i), "front_test" if k < test_per_bin else "train", b) for k, i in enumerate(pick)]
    return out
