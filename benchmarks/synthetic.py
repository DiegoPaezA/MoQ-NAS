"""Synthetic, complete table over a benchmark space (tests and smoke runs only).

Values are a deterministic function of the genotype with a built-in
accuracy/cost conflict plus fixed pseudo-random noise. The table metadata is
marked ``synthetic: true``; it must never be used for results.
"""
import numpy as np

from .table import BenchmarkTable

# Per-operation contributions (accuracy gain, cost) for the TSS alphabet order
# none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3.
_TSS_GAIN = np.array([0.0, 2.0, 4.0, 7.0, 1.0])
_TSS_COST = np.array([0.0, 0.2, 1.0, 3.0, 0.5])


def synthetic_table(space, seed: int = 0, name: str = "synthetic") -> BenchmarkTable:
    genos = np.array(list(space.enumerate_genotypes()), dtype=int)
    rng = np.random.default_rng(seed)
    F = len(space.alphabet)
    gain = _TSS_GAIN if F == 5 else np.linspace(0.0, 7.0, F)
    cost = _TSS_COST if F == 5 else np.linspace(0.0, 3.0, F)
    g = gain[genos]
    acc = 40.0 + 8.0 * np.log1p(g.sum(axis=1)) + rng.normal(0.0, 1.0, len(genos))
    lat = 1.0 + cost[genos].sum(axis=1) + rng.gamma(2.0, 0.15, len(genos))
    params = 0.1 + 0.05 * cost[genos].sum(axis=1)
    test = acc + rng.normal(0.0, 0.5, len(genos))
    arch = [space.genotype_to_arch_str(x) for x in genos]
    cols = {"val_acc": acc, "test_acc": test, "latency_ms": lat, "params": params}
    info = {
        "val_acc": {"split": "validation", "sense": "max", "unit": "%", "kind": "synthetic"},
        "test_acc": {"split": "test", "sense": "max", "unit": "%", "kind": "synthetic"},
        "latency_ms": {"split": "none", "sense": "min", "unit": "ms", "kind": "synthetic"},
        "params": {"split": "none", "sense": "min", "unit": "M", "kind": "synthetic"},
    }
    meta = {"name": name, "space": space.name, "complete": True, "synthetic": True,
            "seed": seed, "columns": info}
    return BenchmarkTable(arch, cols, meta)
