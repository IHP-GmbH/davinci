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
"""The flat weighting of a hierarchy, as columns.

SPLIT OUT OF ``layer.py`` on 2026-09-04, when the seven-branch merge
took that file past the style gate's 3500-line cap, and ``layer``
re-exports these, so every existing ``from davinci.layer import
flat_multiplicity`` keeps working.

WHY THESE. They are the one group that answers a question about the
WHOLE hierarchy rather than about a layer: how many times each stored
polygon is placed, what each placement's area weight is under an
anisotropic magnification, and the totals that follow. They take a plan
and columns and return columns; they touch no ``Layer``. Every walk is
the core's: the multiplicity is the placement tree's
(``PlacementTree.multiplicity``, carried on the plan), the area weight
and the weighted total are compiled reductions.
"""


def flat_multiplicity(plan):
    """How many times each cell appears in the flat projection.

    Parameters
    ----------
    plan : dict
        Cell plan.

    Returns
    -------
    numpy.ndarray
        int64 count per cell; the top cell is one.

    Raises
    ------
    NotImplementedError
        For a plan that does not carry the placement tree's multiplicity
        (``_flat_multiplicity``): every plan the engine builds carries it.

    Notes
    -----
    THE PLACEMENT TREE'S COUNT, kept on the plan when it is built
    (``layer.flatten_plan``, :func:`davinci.placement.host_plan`): a
    single level-ordered pass over the placement edges, an AREF
    contributing its whole lattice, columns times rows.
    """
    import numpy as np

    got = plan.get("_flat_multiplicity")
    if got is None:
        raise NotImplementedError(
            "flat_multiplicity: a plan that does not carry the placement "
            "tree's multiplicity has no answer in this engine")
    return np.asarray(got)


def flat_area_weight(plan):
    """What each cell's OWN area is multiplied by in the flat projection.

    Parameters
    ----------
    plan : dict
        Cell plan.

    Returns
    -------
    numpy.ndarray
        float64 weight per cell; the top cell is one.

    Notes
    -----
    THE AREA TWIN OF `flat_multiplicity`, and it exists because the two
    are not the same number. A copy is a copy however it is placed, so
    the COUNT is a pure sum of paths -- but a cell placed at
    magnification k covers k SQUARED the area, and multiplying a stored
    area by a count silently assumes every path has magnification 1.
    On the `hier` fixture that assumption lost 17.6%: one mag-2 copy
    contributes four times what a count allots it.

    Same walk, same level ordering, one factor added, in C++
    (``_kernel.facade_area_weights``). Magnification is multiplicative
    along a path and area weighting is its square, so ``mag**2`` folds in
    exactly where the count adds 1. An AREF's sites share one transform,
    so the lattice term keeps its ``cols * rows`` and gains the same
    factor.

    FLOAT64, AND THE FLOAT STOPS HERE. This is the only part of the
    total that magnification touches; the ring areas stay integer and
    the product is rounded back to an integer by the caller. When every
    magnification is 1 -- every real layout surveyed so far -- the
    weights are exact small integers in float64 and the answer is
    bit-identical to the pure count.
    """
    from davinci import _kernel

    return _kernel.facade_area_weights(plan)


def weighted_flat_totals(plan, cell, a2):
    """Count and doubled area, each under its own weighting.

    Parameters
    ----------
    plan : dict
        The flatten plan.
    cell : numpy.ndarray
        int64 cell per row.
    a2 : numpy.ndarray
        Doubled area per row, already positive.

    Returns
    -------
    int, int
        Flat polygon count and flat doubled area.

    Notes
    -----
    TWO DIFFERENT WEIGHTINGS, because the two answers are different
    kinds of quantity. The count weights each stored ring by how OFTEN
    its cell appears; the area weights it by how often AND by the square
    of the magnification, since a copy placed at magnification k covers
    k**2 the area. Using the count for both was 17.6% low on any
    magnified placement.

    WHERE THE FLOAT IS AND WHERE IT STOPS. Magnification is an
    authorised float (R5) and the weight is the only part of this it
    touches. Whole weights -- every layout placing at an integer
    magnification -- are applied as integers, so the doubled area is
    summed exactly rather than through a 53-bit mantissa a large corpus
    would overflow. Only a fractional magnification takes the float
    route, and then it rounds ONCE (``_core.native_weighted_total``).
    """
    from davinci import _core, _kernel

    count = _kernel.p7_row_count(flat_multiplicity(plan), cell)
    area = _core.native_weighted_total(a2, cell, flat_area_weight(plan))
    return int(count), int(area)
