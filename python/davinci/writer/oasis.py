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
"""The OASIS writer's python face; the writer itself is C++.

Implementation: src/core/io/oasis_writer.cpp -- a generic OASIS (SEMI P39)
polygon writer: one top cell, any number of polygon layers, rings of any
vertex count (no 8,190-point GDS cap -- the reason the flat dump is
OASIS), uncompressed, every record self-contained (layer/datatype on
each). MULTI-THREADED with BULK WRITES: OpenMP encodes fixed-size polygon
chunks concurrently and an ordered section streams them to disk in order,
megabytes per call. Coordinates pass through at the run width -- int32 or
int64, no widening copy.

This module only normalizes the inputs (numpy arrays) into the
contiguous columns the C++ writer takes.
"""
from __future__ import annotations


__all__ = ["write_oasis"]


def write_oasis(path, cell_name, unit, layers, threads=0):
    """Write polygon layers to ``path`` as an OASIS file.

    Parameters
    ----------
    path : str
        Destination file.
    cell_name : str
        Name of the single cell the polygons are written into.
    unit : int
        Grid steps per micron -- the layout's dbu scale.
    layers : iterable
        ``(layer, datatype, x, y, sizes)`` per layer: integer vertex
        numpy columns at the run width, plus
        per-polygon vertex counts. Polygon i owns ``sizes[i]``
        consecutive vertices, in ring order.
    threads : int, optional
        With 0, request the OpenMP runtime's current maximum. Each
        chunk can be encoded by one worker. A small layer may have one chunk.

    Returns
    -------
    int
        Polygons written.

    Notes
    -----
    ``layers`` is consumed as a GENERATOR, so a caller can hand over
    one layer at a time and let each be released after it is written
    rather than holding the whole set resident.
    """
    from davinci._core import write_oasis_native

    def as_np(a, dtype=None):
        """A contiguous numpy view of a column.

        Parameters
        ----------
        a : numpy.ndarray
            The column.
        dtype : numpy.dtype, optional
            Cast applied to the column.

        Returns
        -------
        numpy.ndarray
            Contiguous.
        """
        from davinci._kernel import facade_column

        return facade_column(a, dtype)

    def feed():
        """Yield one converted layer at a time to the native writer.

        Yields
        ------
        tuple
            ``(layer, datatype, x, y, sizes)`` as host numpy arrays.

        Notes
        -----
        A GENERATOR, so each layer is converted and handed over one at
        a time rather than all of them being materialized first.
        """
        for layer, datatype, x, y, sizes in layers:   # loop-ok: layers
            yield (int(layer), int(datatype), as_np(x), as_np(y),
                   as_np(sizes, "int64"))

    return write_oasis_native(path, cell_name, int(unit), feed(),
                              threads=int(threads))
