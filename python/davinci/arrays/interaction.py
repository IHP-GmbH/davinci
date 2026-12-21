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
"""Which polygons interact -- pairs of STORED polygon indices.

WHAT A ROW MEANS. ``pid_1`` and ``pid_2`` index the layer's own
PolygonArray, and the pair says the two rings touch or overlap
SOMEWHERE in the flat projection -- in the same cell, or across any
number of levels of hierarchy. Nothing here says where: a stored
polygon appears once however many times its cell is placed, so a
placement is not what a row is about.

That is the whole point. A merge wants to know which stored rings have
to be resolved together; it does not want them flattened first to find
out. This table answers that in stored-index space, so the answer is
the size of the DESIGN rather than the size of its flat projection.

NORMALISED AND DISTINCT. Every row has ``pid_1 < pid_2`` and no row
repeats. Both matter, because the walk that fills this finds the same
pair once per path that proves it: a top-level polygon reaching into
four hundred placements of one cell proves the same pair four hundred
times, and four hundred rows would be four hundred readings of one
fact.

NO POLYGON PAIRS WITH ITSELF. ``pid_1 == pid_2`` cannot occur: the walk
pushes a polygon strictly DOWN, into the placements below its cell, so
it could meet itself only in a cell that is its own descendant -- a
cycle the reader refuses. (A ring abutting its own image in the next
element of an array is a row of the lattice table, not of this one.)
"""

from __future__ import annotations

from davinci._kernel import _StorageTable, _bind_array, _storage_columns, _storage_length


_COLUMNS = ("pid_1", "pid_2")


@_storage_columns(None, *_COLUMNS)
class InteractionArray(_StorageTable):
    """Interacting polygon pairs, as columns. One row per pair.

        ia = layer.polygon_interactions_array
        ia.size                 -> pairs
        ia.pid_1[k], ia.pid_2[k] -> the two polygons of pair k

    Holds no geometry and computes nothing. Both columns index the
    layer's PolygonArray, so a pair is read by looking its two rows up
    there -- there is no third column saying which cell, because a
    stored polygon already carries its own.
    """

    __slots__ = _COLUMNS

    def __init__(self, pid_1, pid_2):
        """Bind the pair columns.

        Parameters
        ----------
        pid_1, pid_2 : numpy.ndarray
            int64 polygon indices, ``pid_1 < pid_2`` row by row. Index
            the layer's PolygonArray, NOT any flattened projection of
            it.
        """
        _bind_array(self, InteractionArray, (pid_1, pid_2), (1, 1))

    @property
    def size(self) -> int:
        """Pair count.

        Returns
        -------
        int
            Rows in the array.
        """
        return _storage_length(self, "pid_1")

    def __len__(self) -> int:
        """Row count.

        Returns
        -------
        int
            The same number :attr:`size` gives.
        """
        return self.size

    def __repr__(self) -> str:
        """One line: how many pairs.

        Returns
        -------
        str
            The line.
        """
        return f"<InteractionArray pairs={self.size}>"
