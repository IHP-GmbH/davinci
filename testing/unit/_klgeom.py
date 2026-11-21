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
"""Measuring a result's rows with KLayout 0.30.9's own geometry objects.

WHY A SHARED MEASURER. A test that checks a command by the area, the
perimeter or the extent of the rows it produced needs those numbers from
somewhere other than the engine under test. ``klayout.db`` is the
reference the whole suite is held to, so the rows are handed to its
``SimplePolygon`` / ``Polygon`` / ``Region`` objects and measured there.

RAW ROWS, NOT MERGED. A row is measured as it was stored: one ring per
row, its vertices in stored order, built raw so KLayout neither reorders
nor compresses them. Only the perimeter and the hole count merge, and
then each row ALONE: a stored hole is a keyhole cut, and KLayout's merge
of that one row is what turns the cut into a hole.

EXACT INTEGERS, AS NUMPY COLUMNS. ``area2`` is the doubled shoelace in
dbu^2; a row's area is its floored half, the convention the engine's
row filters use, so a triangle with an odd doubled area loses its half
unit here exactly as it does there. Every per-row answer is an int64
(or bool) numpy column in row order, so ``.sum()``, ``.tolist()`` and
indexing read as they did on the engine's own columns.
"""

import klayout.db as kdb
import numpy as np


def row_rings(layer):
    """A layer's rows as point lists, one ring per row, in stored order.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    list of list of tuple
        ``[(x, y), ...]`` per row, integer dbu.
    """
    x, y, sizes, _offsets = layer.row_vertices()
    xs, ys, out, at = np.asarray(x).tolist(), np.asarray(y).tolist(), [], 0
    for n in np.asarray(sizes).tolist():                # loop-ok: rows
        out.append(list(zip(xs[at:at + n], ys[at:at + n])))
        at += n
    return out


def simple_polygon(points):
    """One stored ring as a raw KLayout ``SimplePolygon``.

    Parameters
    ----------
    points : list of tuple
        ``[(x, y), ...]`` in dbu.

    Returns
    -------
    klayout.db.SimplePolygon
        Vertices as given: not reordered, not compressed.
    """
    return kdb.SimplePolygon([kdb.Point(int(px), int(py)) for px, py in points], True)


def _column(values, dtype=np.int64):
    """A per-row list as a numpy column.

    Parameters
    ----------
    values : list
        One value per row.
    dtype : numpy dtype, optional
        int64 unless given.

    Returns
    -------
    numpy.ndarray
        One-dimensional, ``len(values)`` long.
    """
    return np.asarray(values, dtype=dtype).reshape(-1)


def row_area2(layer):
    """Every row's doubled area, measured by KLayout.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        int64 ``|area2|`` per row, dbu^2, in row order.
    """
    return _column([abs(simple_polygon(r).area2()) for r in row_rings(layer)])


def row_areas(layer):
    """Every row's area in dbu^2: the floored half of its doubled area.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        int64, one area per row, in row order.
    """
    return row_area2(layer) >> 1


def rows_area(layer):
    """The rows' own area sum in dbu^2, every row counted alone.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    int
        The sum of :func:`row_areas`; overlaps are counted twice.
    """
    return int(row_areas(layer).sum())


def _merged_row(points):
    """One stored ring merged on its own, as KLayout polygons with holes.

    Parameters
    ----------
    points : list of tuple
        ``[(x, y), ...]`` in dbu.

    Returns
    -------
    list of klayout.db.Polygon
        Empty for a ring that encloses nothing.
    """
    reg = kdb.Region()
    reg.insert(kdb.Polygon(simple_polygon(points)))
    return list(reg.merged().each())


def row_perimeters(layer):
    """Every row's perimeter in dbu, measured by KLayout.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        int64, one perimeter per row, in row order.

    Notes
    -----
    EACH ROW MERGED ALONE, so a keyhole's cut is not counted -- the
    reference's answer for a merged polygon. Rows stay independent: two
    rows sharing a segment each count it.
    """
    return _column([sum(p.perimeter() for p in _merged_row(r)) for r in row_rings(layer)])


def row_hole_counts(layer):
    """How many holes each row encloses once its keyhole cuts are merged.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        int64, one count per row, in row order.
    """
    return _column([sum(p.holes() for p in _merged_row(r)) for r in row_rings(layer)])


def row_boxes(layer):
    """Every row's bounding box as ``(left, bottom, right, top)`` in dbu.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        int64, shape ``(rows, 4)``.
    """
    out = []
    for r in row_rings(layer):                          # loop-ok: rows
        b = simple_polygon(r).bbox()
        out.append((b.left, b.bottom, b.right, b.top))
    return np.asarray(out, dtype=np.int64).reshape(-1, 4)


def row_extents(layer, which):
    """One bbox length per row: ``width``, ``height``, ``max`` or ``min``.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.
    which : str
        The side the row filter names.

    Returns
    -------
    numpy.ndarray
        int64 dbu, one per row, in row order.

    Raises
    ------
    TypeError
        For any other side, as the engine's filters refuse it.
    """
    boxes = row_boxes(layer)
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    sides = {"width": w, "height": h, "max": np.maximum(w, h), "min": np.minimum(w, h)}
    if which not in sides:
        raise TypeError(f"a bbox side is 'max', 'min', 'width' or 'height' -- got {which!r}")
    return sides[which]


def row_is_box(layer):
    """Whether each stored row is a four-point axis-parallel rectangle.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    numpy.ndarray
        bool, one per row: KLayout's ``is_box`` of the raw ring, so a
        rectangle written with a fifth collinear vertex is not a box.
    """
    return _column([simple_polygon(r).is_box() for r in row_rings(layer)], bool)


def region(layer):
    """A layer's rows as one KLayout ``Region``, raw (not merged).

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    klayout.db.Region
        One polygon per row; ``merged_semantics`` off so nothing is
        merged behind the caller's back.
    """
    reg = kdb.Region()
    reg.merged_semantics = False
    for r in row_rings(layer):                          # loop-ok: rows
        reg.insert(kdb.Polygon(simple_polygon(r)))
    return reg
