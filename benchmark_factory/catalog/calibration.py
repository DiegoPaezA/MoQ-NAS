"""Selection of the architectures of the F1 -> F2 calibration (NSS_catalog_design.md §6): per surrogate role, evenly spaced
quantiles of the F1 accuracy WITHIN the role. Deterministic (no randomness) and independent of any surrogate; the only rule
that uses F1 labels, and only to cover their range."""


def select_by_role_quantiles(rows, counts):
    """rows: dicts with arch_id, role, acc. counts: {role: k}. Returns the chosen rows, ordered by (role, accuracy)."""
    out = []
    for role, k in counts.items():
        pool = sorted((r for r in rows if r["role"] == role), key=lambda r: (r["acc"], r["arch_id"]))
        if k > len(pool):
            raise ValueError(f"role {role}: {k} requested, {len(pool)} available")
        idx = sorted({min(len(pool) - 1, int((i + 0.5) / k * len(pool))) for i in range(k)})
        if len(idx) != k:                       # only if k is close to len(pool): fill with the nearest unused
            free = [j for j in range(len(pool)) if j not in idx]
            idx = sorted(idx + free[:k - len(idx)])
        out += [pool[j] for j in idx]
    return out
