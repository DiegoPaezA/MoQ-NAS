"""NSS-v1a operator audit (docs/benchmark_factory/NSS_v1a_operator_audit.md): exact static metrics (F0) of every
operator, read from the frozen implementation. Nothing is trained and nothing in the space is changed.

Outputs data/factory/nss_v1a_operator_audit.json with
- ``ops``: the 13 alternatives with the block class, kernel, output width per stage and the leaf modules (from the
  built nn.Module, not from names);
- ``blocks``: params and FLOPs of every operator x stage x input width (c_in = b_s or 2 b_s) at R = 32, i.e. the
  additive F0 table itself;
- ``uniform``: full networks with the same operator in all 12 slots (CIFAR-10 head);
- ``cardinality``, depth distributions under uniform genotypes and uniform canonical architectures.

    python scripts/factory/nss_operator_audit.py
"""
import itertools
import json
import math
import os
from collections import Counter

from _common import ROOT

import torch.nn as nn

from benchmark_factory.search_space import nss_v1a as N

R, NUM_CLASSES = 32, 10


def leaf_modules(m):
    out = []
    for name, x in m.named_modules():
        if not name or list(x.children()):
            continue
        d = {"name": name, "type": type(x).__name__}
        if isinstance(x, nn.Conv2d):
            d.update(kernel=list(x.kernel_size), stride=list(x.stride), groups=x.groups, cin=x.in_channels,
                     cout=x.out_channels, bias=x.bias is not None)
        out.append(d)
    return out


def residual_kind(m):
    if hasattr(m, "use_residual"):
        return "identity" if m.use_residual else "none"
    if hasattr(m, "projection"):
        return "identity" if isinstance(m.projection, nn.Identity) else "projection_1x1_bn"
    return "none"


def main():
    sp = N.NSSv1a()
    ops, blocks, uniform = [], [], []
    for op in N.OPS:
        if op == "skip":
            ops.append({"index": 0, "op": "skip", "class": None, "kernel": None,
                        "width": "no layer; channels unchanged", "modules": []})
            continue
        b0 = N.BASE[0]
        m_n, m_w = N.block(op, b0, N.width(op, 0)), N.block(op, 2 * b0, N.width(op, 0))
        ops.append({"index": N.OPS.index(op), "op": op, "family": op.rsplit("_", 1)[0], "variant": op[-1],
                    "class": type(m_n).__name__,
                    "kernel": next(x.kernel_size[0] for x in m_n.modules() if isinstance(x, nn.Conv2d) and x.kernel_size[0] > 1),
                    "out_width_per_stage": [N.width(op, s) for s in range(N.STAGES)],
                    "modules_cin_b1": leaf_modules(m_n), "modules_cin_2b1": leaf_modules(m_w),
                    "residual_cin_b": residual_kind(m_n), "residual_cin_2b": residual_kind(m_w)})
        for s in range(N.STAGES):
            b = N.BASE[s]
            for cin in (b, 2 * b):
                p, f = N._block_cost(R, s, op, cin)
                blocks.append({"op": op, "stage": s + 1, "H": R // 2 ** s, "cin": cin, "cout": N.width(op, s),
                               "residual": residual_kind(N.block(op, cin, N.width(op, s))), "params": p, "flops": f})
        st = sp.static_metrics({"stages": [[op] * N.SLOTS] * N.STAGES}, (3, R, R), NUM_CLASSES)
        uniform.append({"op": op, "params": st["params"], "flops": st["flops"]})
    empty = sp.static_metrics({"stages": [[], [], []]}, (3, R, R), NUM_CLASSES)
    stem = N._stem(3, R)
    trans = [N._transition_cost(R, s, N.BASE[s]) for s in range(N.STAGES - 1)]
    p = len(N.NON_SKIP) / len(N.OPS)
    stage_depth = [math.comb(N.SLOTS, d) * p ** d * (1 - p) ** (N.SLOTS - d) for d in range(N.SLOTS + 1)]
    L = N.STAGES * N.SLOTS
    total_uniform = [math.comb(L, d) * p ** d * (1 - p) ** (L - d) for d in range(L + 1)]
    cnt = Counter()
    for ds in itertools.product(range(N.SLOTS + 1), repeat=N.STAGES):
        cnt[sum(ds)] += len(N.NON_SKIP) ** sum(ds)
    tot = sum(cnt.values())
    out = {"space": N.VERSION, "resolution": R, "num_classes": NUM_CLASSES, "base_widths": list(N.BASE),
           "ops": ops, "blocks": blocks, "uniform": uniform,
           "empty": {"params": empty["params"], "flops": empty["flops"]},
           "stem": {"params": stem[0], "flops": stem[1]},
           "transitions": [{"params": a, "flops": b} for a, b in trans],
           "cardinality": N.cardinality(),
           "p_nonskip": p, "mean_stage_depth_uniform": N.SLOTS * p,
           "stage_depth_pmf_uniform_genotype": stage_depth,
           "total_depth_pmf_uniform_genotype": total_uniform,
           "total_depth_pmf_uniform_canonical": [cnt[d] / tot for d in range(L + 1)],
           "flops_counter": empty["flops_counter"]}
    path = os.path.join(ROOT, "data", "factory", "nss_v1a_operator_audit.json")
    json.dump(out, open(path, "w"), indent=1)
    for u in uniform:
        print(f"{u['op']:10s} {u['params'] / 1e6:6.2f} M {u['flops'] / 1e6:8.1f} MFLOPs")
    print("wrote", path)


if __name__ == "__main__":
    main()
