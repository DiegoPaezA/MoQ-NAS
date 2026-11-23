"""Reproducible features of a canonical NSS-v1a spec (plan §2). Nothing here reads an accuracy."""
import math

import numpy as np

from ..search_space import nss_v1a as N

SPACE = N.NSSv1a()
FAMILIES = N.FAMILIES


def per_stage_cost(spec, input_shape=(3, 32, 32)):
    """F0 flops/params of every stage (blocks + the transition that follows it), from the additive block table.
    The stem and the classifier are added to stage 1 and stage 3 so that the sums equal ``static_metrics``."""
    c_in, R, _ = input_shape
    p_stem, f_stem = N._stem(c_in, R)
    c = N.BASE[0]
    P, F = [0.0] * N.STAGES, [0.0] * N.STAGES
    P[0], F[0] = p_stem, f_stem
    for s, ops in enumerate(spec["stages"]):
        for op in ops:
            dp, df = N._block_cost(R, s, op, c)
            P[s] += dp
            F[s] += df
            c = N.width(op, s)
        if s < N.STAGES - 1:
            dp, df = N._transition_cost(R, s, c)
            P[s] += dp
            F[s] += df
            c = N.BASE[s + 1]
    return P, F


def feature_names():
    names = [f"gene{i}={op}" for i in range(N.STAGES * N.SLOTS) for op in N.OPS]
    names += [f"s{s + 1}.{f}" for s in range(N.STAGES) for f in FAMILIES]
    names += [f"s{s + 1}.{w}" for s in range(N.STAGES) for w in ("narrow", "wide")]
    names += [f"depth.s{s + 1}" for s in range(N.STAGES)] + ["depth.total"]
    names += ["log_flops", "log_params"] + [f"log_flops.s{s + 1}" for s in range(N.STAGES)] + [f"log_params.s{s + 1}" for s in range(N.STAGES)]
    names += [f"width_changes.s{s + 1}" for s in range(N.STAGES)] + ["first_wide_pos", "s3.has_mbconv", "s3.has_se"]
    return names


def featurize(spec, flops=None, params=None, input_shape=(3, 32, 32)):
    """Feature vector (float64) of a canonical spec. ``flops``/``params`` are the exact F0 totals (computed if absent)."""
    stages = spec["stages"]
    geno = SPACE.canonical_genotype(spec)
    x = []
    for g in geno:                                    # one-hot per slot (12 x 13)
        x += [1.0 if g == k else 0.0 for k in range(len(N.OPS))]
    for ops in stages:                                # operation counts per stage and family
        fam = [op.rsplit("_", 1)[0] for op in ops]
        x += [float(fam.count(f)) for f in FAMILIES]
    for ops in stages:                                # per stage and width
        x += [float(sum(op.endswith("_n") for op in ops)), float(sum(op.endswith("_w") for op in ops))]
    depths = [len(o) for o in stages]
    x += [float(d) for d in depths] + [float(sum(depths))]
    P, F = per_stage_cost(spec, input_shape)
    tf = flops if flops is not None else sum(F) + 2 * N.BASE[-1] * 1
    tp = params if params is not None else sum(P)
    x += [math.log(max(tf, 1.0)), math.log(max(tp, 1.0))] + [math.log1p(f / 1e6) for f in F] + [math.log1p(p / 1e6) for p in P]
    for ops in stages:                                # width changes inside a stage
        x += [float(sum(a[-1] != b[-1] for a, b in zip(ops, ops[1:])))]
    flat = [op for ops in stages for op in ops]
    first = next((i for i, op in enumerate(flat) if op.endswith("_w")), None)
    x += [0.0 if first is None else 1.0 / (first + 1)]
    s3 = stages[2]
    x += [float(any(op.startswith("mbconv") for op in s3)), float(any(op.startswith("seconv") for op in s3))]
    return np.asarray(x, dtype=np.float64)
