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
"""Which polygons interact ACROSS an array, and at what index offset.

THE SECOND INTERACTION TABLE, and it exists because the first one
cannot say this. ``InteractionArray`` names two STORED rings; that is
the whole of what an ordinary placement needs, because the path from a
cell to its parent is a single transform and the pair is a fact about
the two rings. An ARRAY breaks that: one record describes a lattice of
placements, and a ring in element ``(c, r)`` meeting a ring in element
``(c + dcol, r + drow)`` is a statement about the OFFSET, true at every
position the lattice has room for.

    ia.pid_1[k], ia.pid_2[k]   the two stored rings
    ia.aref[k]                 which array record they meet across
    ia.dcol[k], ia.drow[k]     the index offset from the first to the
                               second

ONE ROW COVERS THE WHOLE ARRAY. A 200x200 lattice of abutting cells
produces a handful of rows here -- one per offset at which the cells
touch -- and not forty thousand. Expanding the lattice to say the same
thing once per element is what this table exists to avoid: measured, it
cost 220 s on ``basilisk`` against a 24 s walk and killed two caravels
at 18 GB.

THE PAIR IS ALSO IN THE STORED TABLE, deliberately. Two rings that meet
across a lattice still have to end up in one merge group, and the group
is built over stored indices -- so the plain pair is what makes the
grouping right, and this table is what makes the PLACEMENT right. They
answer different halves and neither replaces the other.

``pid_1 == pid_2`` IS LEGAL HERE, and it is the case the stored table
had to drop. A ring whose own image in the next element abuts it is a
real interaction with nothing to say in a table of two stored indices;
here it is a row with equal columns and a non-zero offset, which is
exactly what it is.
"""

from __future__ import annotations

from davinci._kernel import (_StorageTable, _array_reduce, _bind_array, _storage_columns,
                             _storage_length)


_COLUMNS = ("pid_1", "pid_2", "aref", "dcol", "drow", "cell")


@_storage_columns(None, *_COLUMNS)
class LatticeInteractionArray(_StorageTable):
    """Interactions across an array's own lattice. One row per offset.

    Holds no geometry and computes nothing. ``pid_1`` and ``pid_2``
    index the layer's PolygonArray; ``aref`` indexes the layout's array
    instance records.
    """

    __slots__ = _COLUMNS

    def __init__(self, pid_1, pid_2, aref, dcol, drow, cell):
        """Bind the columns.

        Parameters
        ----------
        pid_1, pid_2 : numpy.ndarray
            int64 stored polygon indices. Unlike the ordinary pair
            table these are NOT ordered and MAY be equal -- an offset
            makes a ring's relation to its own image meaningful.
        aref : numpy.ndarray
            int64 array instance record.
        dcol, drow : numpy.ndarray
            int64 index offset from ``pid_1``'s element to ``pid_2``'s;
            zero when the row is an ordinary self-touch rather than a
            lattice one.
        cell : numpy.ndarray
            int64 cell the two placements share -- the shallowest frame
            both images exist in, and where a merge has to resolve the
            group.
        """
        _bind_array(self, LatticeInteractionArray, (pid_1, pid_2, aref, dcol, drow, cell),
                    (1, 1, 1, 1, 1, 1))

    @property
    def size(self) -> int:
        """Row count.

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
        """One line: how many rows, across how many arrays.

        Returns
        -------
        str
            The line.
        """
        arrays = self._array_count() if self.size else 0
        return (f"<LatticeInteractionArray rows={self.size} "
                f"arrays={arrays}>")

    def _array_count(self):
        """Count distinct array records in native code.

        Returns
        -------
        int
            Distinct array records.
        """
        return _array_reduce(self, "aref", unique=True)
