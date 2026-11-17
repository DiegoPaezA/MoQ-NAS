"""Budget currencies for the offline analysis of evaluation traces (stage X1).

- ``B_sol``: the first ``R`` evaluation requests of a trace, repeats included.
- ``B_dist``: the requests issued until the ``U``-th distinct architecture was
  evaluated; repeats are free (served by a cache), so the evaluated set is
  exactly the first ``U`` distinct architectures.

Every engine decides its next batch only from what it has already evaluated,
so the prefix of a trace up to the ``U``-th distinct architecture is what a
run stopped at ``U`` would have produced, provided that the engine's horizon
(``budget`` of the protocol) is the same: MOQNAS schedules depend on the
horizon, NSGA-II/III and random search do not.
"""
import numpy as np


def requests_to_reach(rows, n_distinct: int):
    """Number of requests needed to evaluate ``n_distinct`` distinct rows, or None."""
    seen = set()
    for i, r in enumerate(np.asarray(rows).tolist()):
        seen.add(r)
        if len(seen) >= n_distinct:
            return i + 1
    return None


def distinct_curve(rows):
    """Number of distinct rows after each request (array of len(rows))."""
    seen, out = set(), np.empty(len(rows), dtype=int)
    for i, r in enumerate(np.asarray(rows).tolist()):
        seen.add(r)
        out[i] = len(seen)
    return out


def first_distinct(rows, objectives, n_distinct=None, n_requests=None):
    """Distinct rows (first occurrence order) and their objectives within a budget.

    Exactly one of ``n_distinct`` (B_dist) or ``n_requests`` (B_sol) is given.
    Returns ``(rows, objectives, reached)``; ``reached`` is False when the trace
    is too short for the budget (the whole trace is then returned).
    """
    if (n_distinct is None) == (n_requests is None):
        raise ValueError("give exactly one of n_distinct or n_requests")
    rows = np.asarray(rows)
    objectives = np.asarray(objectives, dtype=float)
    if n_requests is not None:
        reached = len(rows) >= int(n_requests)
        cut = min(len(rows), int(n_requests))
    else:
        need = requests_to_reach(rows, int(n_distinct))
        reached = need is not None
        cut = need if reached else len(rows)
    _, first = np.unique(rows[:cut], return_index=True)
    first = np.sort(first)
    return rows[first], objectives[first], reached
