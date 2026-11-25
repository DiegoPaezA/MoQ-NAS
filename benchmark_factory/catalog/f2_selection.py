"""Selection of the S2 architectures to be labeled with F2 (surrogate plan v2, §2.1). Label-free: it reads the surrogate
role, the FLOPs and the dominant operation family; never an accuracy.

Pool: architectures of the F1 labeled set with a role named in ``quotas`` (the F1 ``test`` role is therefore never drawn)
and not in ``excluded``. Strata: FLOPs tercile (cuts over ALL rows given) x dominant family; inside each role the quota is
proportional to the stratum size (largest remainder) and the draw inside a stratum is uniform with a fixed seed."""
from collections import Counter

import numpy as np

SEED = 2034
QUOTAS = {"train": 400, "val": 100}


def largest_remainder(sizes, total):
    """{stratum: quota} proportional to ``sizes``, adding up to ``total`` and never above a stratum's size."""
    n = sum(sizes.values())
    if total > n:
        raise ValueError(f"{total} requested, {n} available")
    raw = {c: total * k / n for c, k in sizes.items()}
    quota = {c: int(np.floor(v)) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (-(raw[c] - quota[c]), c))[:total - sum(quota.values())]:
        quota[c] += 1
    return quota


def select_s2(rows, excluded=(), quotas=QUOTAS, seed=SEED):
    """rows: dicts with arch_id, role, flops, family. Returns (chosen rows with their stratum, info)."""
    if len({r["arch_id"] for r in rows}) != len(rows):
        raise ValueError("duplicated arch_id")
    cuts = np.quantile([r["flops"] for r in rows], [1 / 3, 2 / 3])
    cell = lambda r: (int(np.searchsorted(cuts, r["flops"], side="right")), r["family"])
    excluded = set(excluded)
    rng = np.random.default_rng(seed)
    out, info = [], {"seed": seed, "quotas": dict(quotas), "flops_cuts": cuts.tolist(), "pool": {}, "strata": {}}
    for role in sorted(quotas):
        pool = sorted((r for r in rows if r["role"] == role and r["arch_id"] not in excluded), key=lambda r: r["arch_id"])
        by = {}
        for r in pool:
            by.setdefault(cell(r), []).append(r)
        quota = largest_remainder({c: len(v) for c, v in by.items()}, quotas[role])
        for c in sorted(by):
            pick = rng.choice(len(by[c]), size=quota[c], replace=False)
            out += [{**by[c][i], "stratum": list(c)} for i in sorted(pick)]
        info["pool"][role] = len(pool)
        info["strata"][role] = {str(c): [quota[c], len(by[c])] for c in sorted(by)}
    assert Counter(r["role"] for r in out) == Counter(quotas)
    return out, info
