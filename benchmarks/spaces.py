"""Search-space descriptors for tabular benchmarks.

A space is a homogeneous categorical product: ``num_genes`` genes sharing one
``alphabet``. That is exactly the shape of the network chromosome of the
engines (``max_num_nodes`` genes x ``len(fn_list)`` categories), so a
benchmark is searched by passing ``alphabet`` as ``fn_list`` and
``num_genes`` as ``max_num_nodes``; no engine code is involved.

Three notions are kept apart on purpose:

- genotype: the tuple of gene indices sampled by the engine;
- architecture: the string the benchmark uses to name the network;
- evaluation: the row of metrics the table stores for that architecture.

In these spaces genotype <-> architecture is a bijection: every genotype is a
valid architecture and there is no repair, truncation or canonicalisation.
"""
from dataclasses import dataclass
from itertools import product
from typing import Sequence, Tuple


@dataclass(frozen=True)
class BenchmarkSpace:
    """Homogeneous categorical search space of a tabular benchmark."""
    name: str
    alphabet: Tuple[str, ...]
    num_genes: int
    template: str            # str.format template with num_genes fields
    separator_hint: str      # human description of the architecture string

    @property
    def size(self) -> int:
        return len(self.alphabet) ** self.num_genes

    # ---- genotype <-> names <-> architecture string ----

    def decode(self, genotype: Sequence[int]) -> list:
        """Gene indices -> list of category names (what the engines' decode returns)."""
        if len(genotype) != self.num_genes:
            raise ValueError(f"{self.name}: genotype of length {len(genotype)}, expected {self.num_genes}")
        return [self.alphabet[int(g)] for g in genotype]

    def to_arch_str(self, names: Sequence[str]) -> str:
        """List of category names -> benchmark architecture string."""
        if len(names) != self.num_genes:
            raise ValueError(f"{self.name}: {len(names)} genes, expected {self.num_genes}")
        for n in names:
            if n not in self.alphabet:
                raise ValueError(f"{self.name}: unknown category {n!r}")
        return self.template.format(*names)

    def genotype_to_arch_str(self, genotype: Sequence[int]) -> str:
        return self.to_arch_str(self.decode(genotype))

    def from_arch_str(self, arch_str: str) -> tuple:
        """Benchmark architecture string -> genotype (tuple of gene indices)."""
        names = self._split(arch_str)
        if len(names) != self.num_genes:
            raise ValueError(f"{self.name}: cannot parse {arch_str!r}")
        try:
            genotype = tuple(self.alphabet.index(n) for n in names)
        except ValueError:
            raise ValueError(f"{self.name}: unknown category in {arch_str!r}") from None
        if self.to_arch_str(names) != arch_str:
            raise ValueError(f"{self.name}: {arch_str!r} is not in canonical form")
        return genotype

    def _split(self, arch_str: str) -> list:
        raise NotImplementedError

    def enumerate_genotypes(self):
        """All genotypes, in lexicographic order of gene indices."""
        return product(range(len(self.alphabet)), repeat=self.num_genes)


class _TopologySpace(BenchmarkSpace):
    def _split(self, arch_str: str) -> list:
        # '|op~0|+|op~0|op~1|+|op~0|op~1|op~2|'
        names = []
        for node, node_str in enumerate(arch_str.split("+"), start=1):
            edges = [e for e in node_str.split("|") if e]
            if len(edges) != node:
                return []
            for src, edge in enumerate(edges):
                op, _, idx = edge.rpartition("~")
                if idx != str(src):
                    return []
                names.append(op)
        return names


class _SizeSpace(BenchmarkSpace):
    def _split(self, arch_str: str) -> list:
        return arch_str.split(":")


# NATS-Bench topology search space (= NAS-Bench-201 cell): one gene per edge,
# in the order the edges appear in the official architecture string
# (0->1, 0->2, 1->2, 0->3, 1->3, 2->3). Alphabet in the order of the official
# API. 'none' is the benchmark's "no connection" operation; it is NOT the
# NoOp of the native sequential space (it does not shorten a chain, it
# removes an edge of the cell).
NATS_TSS = _TopologySpace(
    name="nats_tss",
    alphabet=("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"),
    num_genes=6,
    template="|{}~0|+|{}~0|{}~1|+|{}~0|{}~1|{}~2|",
    separator_hint="|op~src| per edge, nodes separated by '+'",
)

# NATS-Bench size search space: one gene per layer, number of channels.
NATS_SSS = _SizeSpace(
    name="nats_sss",
    alphabet=("8", "16", "24", "32", "40", "48", "56", "64"),
    num_genes=5,
    template="{}:{}:{}:{}:{}",
    separator_hint="channels of the 5 layers separated by ':'",
)

SPACES = {s.name: s for s in (NATS_TSS, NATS_SSS)}


def get_space(name: str) -> BenchmarkSpace:
    if name == "nss_v1a":
        # Native space (NSS-0): not tabular, genotype -> architecture is many-to-one (skip synonyms); the
        # descriptor and its canonical identity live in benchmarks.nss (imported lazily: it needs torch for F0).
        from benchmarks.nss import NSSSpace
        return NSSSpace()
    try:
        return SPACES[name]
    except KeyError:
        raise ValueError(f"Unknown benchmark space {name!r}; available: {sorted(SPACES)}") from None
