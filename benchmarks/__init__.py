"""Tabular NAS benchmarks as a drop-in evaluator for the search engines.

- ``spaces``: search-space descriptors (genotype <-> architecture string).
- ``table``: compact exported table (``.npz`` + ``.json`` metadata).
- ``evaluator``: ``eval_func``-compatible evaluator that only reads the table.
- ``variants``: explicit variant/protocol configuration and engine construction.
- ``diagnostics``: PMF, archive and front diagnostics computed from run artefacts.

Nothing in this package builds or trains a network.
"""
