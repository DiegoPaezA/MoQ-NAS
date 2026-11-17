"""NSS-v1a (nss_v1_spec.md §3, frozen at Gate N1): 3 stages x 4 slots, common alphabet F = 13.

Blocks are the classes of core/cnn/model.py; nothing in core/ is modified. ``skip`` creates no layer; the canonical
spec drops skips inside each stage and keeps the order of the remaining operations.
"""
import functools

import torch
import torch.nn as nn

from core.cnn import model as B

from .. import ids
from .base import FLOPS_COUNTER, check_genotype, count_flops, count_params

VERSION = "NSS-v1a"
BASE = (32, 64, 128)
SLOTS = 4
STAGES = 3
FAMILIES = ("conv3", "conv5", "dwsep3", "mbconv3", "res3", "seconv3")
OPS = ("skip",) + tuple(f"{f}_{w}" for f in FAMILIES for w in ("n", "w"))
NON_SKIP = OPS[1:]
assert len(OPS) == 13


def width(op: str, stage: int) -> int:
    return BASE[stage] * (2 if op.endswith("_w") else 1)


def block(op: str, cin: int, cout: int) -> nn.Module:
    fam = op.rsplit("_", 1)[0]
    if fam == "conv3":
        return B.ConvBlock(kernel=3, in_channels=cin, filters=cout)
    if fam == "conv5":
        return B.ConvBlock(kernel=5, in_channels=cin, filters=cout)
    if fam == "dwsep3":
        return B.DWConvBlock(kernel=3, in_channels=cin, filters=cout)
    if fam == "mbconv3":
        return B.MBConv(kernel=3, in_channels=cin, filters=cout, expand_ratio=6, reduction_ratio=16)
    if fam == "res3":
        return B.ResidualV1(in_channels=cin, kernel=3, filters=cout)
    if fam == "seconv3":
        return B.SEConvBlock(kernel=3, in_channels=cin, filters=cout, reduction_ratio=16)
    raise ValueError(f"unknown NSS-v1a op {op!r}")


def transition(cin: int, stage: int) -> nn.Module:
    return B.ConvBlock(kernel=3, in_channels=cin, filters=BASE[stage + 1], strides=2)


class NSSNet(nn.Module):
    def __init__(self, spec: dict, num_classes: int, in_channels: int = 3):
        super().__init__()
        layers, c = [B.ConvBlock(kernel=3, in_channels=in_channels, filters=BASE[0])], BASE[0]
        for s, ops in enumerate(spec["stages"]):
            for op in ops:
                w = width(op, s)
                layers.append(block(op, c, w))
                c = w
            if s < STAGES - 1:
                layers.append(transition(c, s))
                c = BASE[s + 1]
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.body(x)), 1))


class NSSv1a:
    version = VERSION
    num_genes = STAGES * SLOTS
    alphabet_sizes = (len(OPS),) * (STAGES * SLOTS)
    ops = OPS

    # -------------------------------------------------------------- identity
    def decode(self, genotype) -> dict:
        g = check_genotype(genotype, self.alphabet_sizes, VERSION)
        return {"stages": [[OPS[x] for x in g[s * SLOTS:(s + 1) * SLOTS] if x != 0] for s in range(STAGES)]}

    def canonical_genotype(self, spec: dict) -> list:
        """The representative genotype of a canonical spec: ops first, skips last in every stage."""
        self._check_spec(spec)
        out = []
        for ops in spec["stages"]:
            out += [OPS.index(op) for op in ops] + [0] * (SLOTS - len(ops))
        return out

    def arch_id(self, spec: dict) -> str:
        self._check_spec(spec)
        return ids.arch_id(VERSION, {"stages": [list(s) for s in spec["stages"]]})

    def depths(self, spec: dict):
        return tuple(len(s) for s in spec["stages"])

    def _check_spec(self, spec):
        st = spec.get("stages") if isinstance(spec, dict) else None
        if not isinstance(st, list) or len(st) != STAGES or any(len(s) > SLOTS for s in st) or \
                any(op not in NON_SKIP for s in st for op in s):
            raise ValueError(f"not a canonical {VERSION} spec: {spec!r}")

    def validate(self, spec: dict, input_shape) -> list:
        try:
            self._check_spec(spec)
        except ValueError as e:
            return [str(e)]
        c, h, w = input_shape
        if c not in (1, 3):
            return [f"input channels must be 1 or 3, got {c}"]
        if min(h, w) < 2 ** (STAGES - 1):
            return [f"input {h}x{w} too small for {STAGES - 1} stride-2 transitions"]
        return []

    # -------------------------------------------------------------- network
    def build(self, spec: dict, input_shape, num_classes: int, seed: int) -> nn.Module:
        errs = self.validate(spec, input_shape)
        if errs:
            raise ValueError("; ".join(errs))
        torch.manual_seed(int(seed))
        return NSSNet(spec, num_classes, in_channels=input_shape[0])

    def static_metrics(self, spec: dict, input_shape, num_classes: int) -> dict:
        """F0 without building the network: additive table of measured blocks (nss_v1_spec.md §3.6)."""
        self._check_spec(spec)
        c_in, R, _ = input_shape
        p, f = _stem(c_in, R)
        c = BASE[0]
        for s, ops in enumerate(spec["stages"]):
            for op in ops:
                dp, df = _block_cost(R, s, op, c)
                p, f, c = p + dp, f + df, width(op, s)
            if s < STAGES - 1:
                dp, df = _transition_cost(R, s, c)
                p, f, c = p + dp, f + df, BASE[s + 1]
        return {"params": int(p + c * num_classes + num_classes), "flops": int(f + 2 * c * num_classes),
                "flops_counter": FLOPS_COUNTER + "+additive_v1", "input_resolution": [int(R), int(input_shape[2])],
                "num_classes": int(num_classes), "depths": list(self.depths(spec))}


@functools.lru_cache(maxsize=None)
def _block_cost(R, s, op, cin):
    H = R // (2 ** s)
    m = block(op, cin, width(op, s))
    return count_params(m), count_flops(m, (cin, H, H))


@functools.lru_cache(maxsize=None)
def _transition_cost(R, s, cin):
    H = R // (2 ** s)
    m = transition(cin, s)
    return count_params(m), count_flops(m, (cin, H, H))


@functools.lru_cache(maxsize=None)
def _stem(c_in, R):
    m = B.ConvBlock(kernel=3, in_channels=c_in, filters=BASE[0])
    return count_params(m), count_flops(m, (c_in, R, R))


def cardinality():
    per_stage = sum(len(NON_SKIP) ** d for d in range(SLOTS + 1))
    return {"genotypes": len(OPS) ** (STAGES * SLOTS), "canonical": per_stage ** STAGES, "per_stage": per_stage}
