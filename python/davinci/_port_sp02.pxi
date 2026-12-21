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
"""Lazy per-polygon facts of a polygon array."""


def _polygon_bind(_StorageTable table, cell_trans_id, vertex_count, ortho, ring):
    """Admit the four columns in argument order, then arm no deferral."""
    table.cell_trans_id = _array_public_column(cell_trans_id)
    table.vertex_count = _array_public_column(vertex_count)
    table._ortho = _array_public_column(ortho)
    table._ring = _array_public_column(ring)
    table._facts = None


def _polygon_defer(_StorageTable table, compute):
    """Arm the deferral; the foreign producer runs on the first read."""
    table._facts = compute


def _polygon_consume(table):
    """Take the armed producer and mark it consumed, in one step.

    Nothing runs between the read and the clear, so each armed producer is
    handed to exactly one reader: the first that finds it, as in the base.
    The caller runs it and installs its result with `_polygon_install`.
    """
    compute = table._facts
    if compute is not None:
        table._facts = None
    return compute


def _polygon_install(table, ortho, ring):
    """Fill only the columns still absent; a column set by hand stays as set."""
    if table._buffer_ortho is None:
        table._ortho = _array_public_column(ortho)
    if table._buffer_ring is None:
        table._ring = _array_public_column(ring)


def _polygon_fact(table, bint ring):
    """One derived column, settling the deferral first."""
    table._settle()
    return table._ring if ring else table._ortho


def _polygon_set(_StorageTable table, bint ring, value):
    """Replace one derived column without forcing the deferral."""
    if ring:
        table._ring = _array_public_column(value)
    else:
        table._ortho = _array_public_column(value)


def _polygon_repr(table):
    """The one-line summary; a pending deferral is reported, never run."""
    derived = ("pending" if table._facts is not None
               else "yes" if table._buffer_ortho is not None else "no")
    rings = "-" if table._buffer_ring is None else _array_reduce(table, "_ring")
    return f"<PolygonArray polygons={table.size} derived={derived} with_holes={rings}>"
