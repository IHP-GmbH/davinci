# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""All-pairs (pairwise) parameter selection for the unit suite.

WHY NOT THE FULL CROSS PRODUCT. A test over container x dtype x device
x contiguity x thread-count is 2x2x2x2x3 = 48 cases, and the suite has
several of those. Run in full they dominate the wall clock and each
new axis doubles it, so the axis stops being added -- which is the
real cost.

WHY PAIRS ARE THE RIGHT UNIT. Nearly every defect these axes catch is
a single value (int64 overflows) or ONE INTERACTION between two of
them (a column in device memory needs a host copy; a non-contiguous int32
column needs a copy the int64 path does not). A set covering every
PAIR of values catches both classes. The 48 above becomes 12, and
adding a fifth axis costs nothing rather than doubling.

WHAT IT DOES NOT CATCH: a defect that needs three specific values at
once. That is the trade, and it is a deliberate one -- when a
three-way interaction is suspected, write it as its own explicit case
rather than raising the strength here.

    cases = pairs({"dtype": ["i4", "i8"], "device": ["cpu", "cuda"],
                   "order": ["c", "f"]})
    @pytest.mark.parametrize("case", cases, ids=ids(cases))
    def test_x(case): ...

Greedy set-cover over the full product. The product is enumerated, so
keep it to a few thousand -- which every axis set here is. A greedy
cover is not minimal, but it is deterministic, short, and its output
does not reorder when an unrelated axis is added.
"""

from itertools import combinations, product

import pytest

__all__ = ["gpu_when", "pairs", "ids"]


def gpu_when(cases, **axis_value):
    """Mark the cases naming the gpu, so a cpu run does not collect them.

    Parameters
    ----------
    cases : list of dict
        From :func:`pairs`.
    **axis_value
        Axis name to the value that means "this case is the gpu one",
        e.g. ``device="cuda"`` or ``source="device_column"``.

    Returns
    -------
    list
        The same cases, with the matching ones wrapped in a
        ``pytest.param`` carrying the ``gpu`` marker.

    Notes
    -----
    THE CASES ARE UNCHANGED, so ``ids(cases)`` still keys off the plain
    dictionaries and the ids do not move. Only the marker is added.

    A pairwise axis that names a device produces cases that cannot run
    without one. They used to skip in the body -- and a skip is
    indistinguishable from a pass in a summary line, which is the whole
    reason this exists. Deselected, they are simply not part of a cpu
    run.
    """
    def hit(case):
        return any(case.get(k) == v for k, v in axis_value.items())

    return [pytest.param(c, marks=pytest.mark.gpu) if hit(c) else c
            for c in cases]


def _all_pairs(names, values):
    """Every (axis, value) x (axis, value) combination to be covered.

    Parameters
    ----------
    names : list of str
        Axis names, in a fixed order.
    values : list of list
        Candidate values per axis, positionally matched to ``names``.

    Returns
    -------
    set
        ``((i, vi), (j, vj))`` for every axis pair ``i < j`` and every
        value combination across them.
    """
    want = set()
    for i, j in combinations(range(len(names)), 2):
        for vi, vj in product(values[i], values[j]):
            want.add(((i, vi), (j, vj)))
    return want


def _covers(row, want):
    """The pairs in ``want`` that a candidate row would newly cover.

    Parameters
    ----------
    row : tuple
        One value per axis.
    want : set
        Pairs still uncovered.

    Returns
    -------
    set
        The subset of ``want`` this row covers.
    """
    got = set()
    for i, j in combinations(range(len(row)), 2):
        key = ((i, row[i]), (j, row[j]))
        if key in want:
            got.add(key)
    return got


def pairs(axes):
    """A case list covering every pair of parameter values.

    Parameters
    ----------
    axes : dict
        Axis name to its list of values. Insertion order is preserved,
        and decides the order of keys in each returned case.

    Returns
    -------
    list of dict
        Each dict has one value per axis. Every two-axis value
        combination appears in at least one of them.

    Notes
    -----
    A single axis has no pairs to cover, so it degrades to one case
    per value -- which is what you want rather than an empty list.
    """
    names = list(axes)
    values = [list(axes[n]) for n in names]
    if len(names) < 2:
        return [dict(zip(names, (v,))) for v in (values[0] if values else [])]
    want = _all_pairs(names, values)
    chosen = []
    # loop-ok: fixpoint -- each pass covers at least one pair or stops
    while want:
        best, best_got = None, set()
        for row in product(*values):     # loop-ok: args
            got = _covers(row, want)
            if len(got) > len(best_got):
                best, best_got = row, got
        if best is None:                 # nothing left any row can cover
            break
        chosen.append(dict(zip(names, best)))
        want -= best_got
    return chosen


def ids(cases):
    """Readable pytest ids for a case list.

    Parameters
    ----------
    cases : list of dict
        As returned by :func:`pairs`.

    Returns
    -------
    list of str
        ``"dtype=i4-device=cpu"`` and so on, so a failure names the
        combination rather than an index.
    """
    return ["-".join(f"{k}={v}" for k, v in c.items()) for c in cases]
