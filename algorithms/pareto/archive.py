"""Options of the external Pareto archive shared by MOQNAS and NSGA-II/III.

Two independent, explicit options control how the archive is fed and how
its members are identified:

``archive_source``
    ``"survivors"`` (original behaviour): the archive is merged with the
    survivors of the environmental selection.
    ``"evaluated"``: the archive is merged with every individual actually
    evaluated since the previous archive update, ``A_g = ND(A_(g-1) U E_g)``.
    No individual is evaluated again for this; the population retained by
    the environmental selection is not affected.

``archive_identity``
    ``"id"`` (original behaviour): members are distinguished by their
    ``generation_index`` ID only.
    ``"genotype"``: members sharing the same complete genotype (network
    chromosome + continuous chromosome, NoOp positions included) collapse
    into the oldest one, which keeps its original ID.

The defaults reproduce the original behaviour exactly.
"""
import numpy as np

ARCHIVE_SOURCES = ("survivors", "evaluated")
ARCHIVE_IDENTITIES = ("id", "genotype")


def validate_archive_options(archive_source: str, archive_identity: str) -> None:
    """Raise ValueError on an unknown archive option."""
    if archive_source not in ARCHIVE_SOURCES:
        raise ValueError(
            f"archive_source={archive_source!r}; expected one of {ARCHIVE_SOURCES}")
    if archive_identity not in ARCHIVE_IDENTITIES:
        raise ValueError(
            f"archive_identity={archive_identity!r}; expected one of {ARCHIVE_IDENTITIES}")


def id_age_key(individual_id: str):
    """Sort key of a ``generation_index`` ID: older first."""
    gen, idx = str(individual_id).split("_")
    return int(gen), int(idx)


def genotype_key(net_row, params_row=None) -> tuple:
    """Complete genotype of an individual as a hashable key.

    The network chromosome is used as stored (NoOp positions are part of the
    genotype). The continuous chromosome, when present and non-empty, is
    part of the genotype too.
    """
    key = tuple(int(g) for g in np.asarray(net_row).ravel())
    if params_row is not None:
        p = np.asarray(params_row, dtype=float).ravel()
        if p.size:
            key = key + tuple(float(v) for v in p)
    return key


def oldest_per_genotype(ids, nets, params=None) -> np.ndarray:
    """Indices that keep, for every genotype, the member with the oldest ID.

    The relative order of the kept rows is preserved, so when no genotype is
    repeated the result is ``arange(len(ids))`` and nothing changes.
    """
    best = {}
    for i, ind_id in enumerate(ids):
        key = genotype_key(nets[i], None if params is None else params[i])
        j = best.get(key)
        if j is None or id_age_key(ind_id) < id_age_key(ids[j]):
            best[key] = i
    return np.array(sorted(best.values()), dtype=int)


def stack_evaluated(buffer):
    """Concatenate the batches recorded since the last archive update.

    ``buffer`` is a list of ``(nets, fits, params_or_None, ids)`` tuples.
    """
    nets = np.vstack([b[0] for b in buffer])
    fits = np.vstack([b[1] for b in buffer])
    params = None if buffer[0][2] is None else np.vstack([b[2] for b in buffer])
    ids = [i for b in buffer for i in b[3]]
    return nets, fits, params, ids
