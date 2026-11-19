"""Subspaces of NSS-v1a (Gate NSS-0-OR, option (a); docs/benchmark_factory/NSS_C002_subspace_design.md).

A subspace is a subset of the NSS-v1a alphabet that always contains ``skip`` and both width variants of every
family it allows. It is NOT another search space: the skeleton, the block classes, F0, the canonical spec and the
``arch_id`` are those of NSS-v1a, so an architecture of a subspace is an NSS-v1a architecture and its labels are
NSS-v1a labels. This module is the single definition used by the Factory (catalog C002) and by the engine view
(``benchmarks.nss.NSSSpace(subspace=...)``).
"""
from .nss_v1a import FAMILIES, OPS, SLOTS, STAGES

FULL = "full_nss_v1a"
SUBSPACES = {
    "s_conv": ("conv3", "conv5"),
    "s_conv_res": ("conv3", "conv5", "res3"),
    "s_conv_se": ("conv3", "conv5", "seconv3"),
    "s_efficient": ("dwsep3", "mbconv3"),
    FULL: FAMILIES,
}
LABELS = {"s_conv": "S-conv", "s_conv_res": "S-conv+res", "s_conv_se": "S-conv+SE", "s_efficient": "S-eficiente",
          FULL: "NSS-v1a"}
C002_SUBSPACES = ("s_conv", "s_conv_res", "s_conv_se", "s_efficient")


def family_of(op: str) -> str:
    return op.rsplit("_", 1)[0]


def families(name: str) -> tuple:
    if name not in SUBSPACES:
        raise ValueError(f"unknown NSS-v1a subspace {name!r}; known: {sorted(SUBSPACES)}")
    return SUBSPACES[name]


def global_indices(name: str) -> tuple:
    """Indices into ``OPS`` allowed by the subspace, in the original order (``skip`` = 0 first)."""
    fam = set(families(name))
    return tuple(i for i, op in enumerate(OPS) if op == "skip" or family_of(op) in fam)


def ops(name: str) -> tuple:
    return tuple(OPS[i] for i in global_indices(name))


def non_skip_ops(name: str) -> tuple:
    return ops(name)[1:]


def spec_families(spec: dict) -> set:
    return {family_of(op) for st in spec["stages"] for op in st}


def contains(name: str, spec: dict) -> bool:
    """True if every operation of the canonical spec is allowed by the subspace (the empty network belongs to all)."""
    return spec_families(spec) <= set(families(name))


def memberships(spec: dict) -> list:
    return [n for n in C002_SUBSPACES if contains(n, spec)]


def cardinality(name: str) -> dict:
    m = len(non_skip_ops(name))
    per_stage = sum(m ** d for d in range(SLOTS + 1))
    return {"alphabet": m + 1, "genotypes": (m + 1) ** (SLOTS * STAGES), "per_stage": per_stage,
            "canonical": per_stage ** STAGES}
