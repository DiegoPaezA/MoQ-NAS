"""SearchSpace interface (nss_v1_spec.md §5) and shared helpers.

Spaces are plain decoders: genotype -> canonical spec -> arch_id / network / static metrics. Each gene carries its
own alphabet size (``alphabet_sizes``), so spaces with heterogeneous alphabets (NSS-v1b) fit the same contract
without assuming a single ``num_functions``.
"""
from typing import Protocol, Sequence

import torch
import torch.nn as nn

from core.cnn.metrics.base_hardware import ModelMetrics

FLOPS_COUNTER = "core.cnn.metrics.base_hardware.ModelMetrics.measure_flops(batch=1)"


class SearchSpace(Protocol):
    version: str
    num_genes: int
    alphabet_sizes: Sequence[int]

    def decode(self, genotype) -> dict: ...                 # canonical spec, JSON-serialisable
    def arch_id(self, spec) -> str: ...
    def validate(self, spec, input_shape) -> list: ...
    def build(self, spec, input_shape, num_classes, seed) -> nn.Module: ...
    def static_metrics(self, spec, input_shape, num_classes) -> dict: ...


def check_genotype(genotype, alphabet_sizes, version):
    g = [int(x) for x in genotype]
    if len(g) != len(alphabet_sizes):
        raise ValueError(f"{version} genotype: expected {len(alphabet_sizes)} genes, got {len(g)}")
    for i, (x, a) in enumerate(zip(g, alphabet_sizes)):
        if not 0 <= x < a:
            raise ValueError(f"{version} genotype: gene {i} = {x} outside [0, {a})")
    return g


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(model: nn.Module, chw) -> int:
    """The native convention (measure_flops: Conv/Linear, groups-aware, 2 per MAC) at batch 1, without touching
    the caller's RNG stream (measure_flops draws a random dummy input)."""
    with torch.random.fork_rng(devices=[]):
        return int(ModelMetrics(model, device="cpu").measure_flops((1, *chw)))
