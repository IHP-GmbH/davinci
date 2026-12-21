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
"""Boxes and ring streams for the hierarchical driver (``davinci._cpphier``).

Native kernels over int64 columns, with no state and no layer: the boxes
that cover a merged ring stream's area (:func:`_cover_boxes`), boxes as a
ring stream and back (:func:`_box_rings`, :func:`_ring_boxes`), and the
boxes within a halo of each tile of a grid (:func:`_boxes_by_tile`).
"""
from __future__ import annotations

from davinci import _kernel


def _cover_boxes(x, y, sizes, *, _native=False):
    """Boxes that together cover a merged ring stream's area, thin where it is.

    Parameters
    ----------
    x, y, sizes : numpy.ndarray
        A merged region's rings (holes keyholed), int64.

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` int64 boxes x0, y0, x1, y1 whose union holds every point
        of the region.

    Notes
    -----
    WHY NOT THE POLYGON'S BOX: a seal ring is one polygon with a hole, its
    box the whole chip. Here the area is cut into horizontal slabs at every
    vertex y; within a slab the edges crossing it, ordered by their middle,
    bound the area pairwise (even-odd, which a merged region's rings obey),
    and each pair gives the box from the smaller x either edge reaches in the
    slab to the larger. A frame becomes its bars. O(v^2) for v vertices.
    """
    return _kernel.p7_ring_boxes(x, y, sizes, cover=True, _native=_native)


def _box_rings(boxes, *, _native=False):
    """Boxes as a clockwise ring stream.

    Parameters
    ----------
    boxes : numpy.ndarray
        ``(n, 4)`` int64.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64, four vertices a box.
    """
    return _kernel.p7_box_rings(boxes, _native=_native)


def _ring_boxes(x, y, sizes, *, _native=False):
    """Each ring's box.

    Parameters
    ----------
    x, y, sizes : numpy.ndarray
        A ring stream, int64.

    Returns
    -------
    numpy.ndarray
        ``(rings, 4)`` int64 boxes x0, y0, x1, y1 (16 B a ring, 32 B kept).
    """
    return _kernel.p7_ring_boxes(x, y, sizes, _native=_native)


def _boxes_by_tile(boxes, xs, ys, halo, *, _native=False):
    """The boxes within a halo of each tile of a grid, as a compressed table.

    Parameters
    ----------
    boxes : numpy.ndarray
        ``(n, 4)`` int64 closed boxes x0, y0, x1, y1.
    xs, ys : sequence of int
        The grid's column and row borders (``nx + 1`` and ``ny + 1``): tile
        ``(i, j)`` is ``xs[i]..xs[i + 1]`` by ``ys[j]..ys[j + 1]``.
    halo : int
        dbu.

    Returns
    -------
    tuple of numpy.ndarray
        ``(offsets, ids)``: tile ``t = i * ny + j`` holds
        ``ids[offsets[t]:offsets[t + 1]]``, the boxes touching it (closed)
        grown by ``halo``, ascending.

    Notes
    -----
    One pass over the boxes, vectorised: each enters the tiles its grown
    reach spans (8 B an entry, about one per box when tiles are much larger
    than the boxes), so a tile then reads only its own entries instead of
    scanning every box.
    """
    return _kernel.p7_boxes_by_tile(boxes, xs, ys, halo, _native=_native)
