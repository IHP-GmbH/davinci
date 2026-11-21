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
"""The columns of an EDGE-PAIR layer.

Produced by two-edge checks -- a width or a space violation is a PAIR of
edges, not a polygon and not a single edge. No layer read produces one;
a reader makes rings.

NO CELL COLUMN. An edge finds its cell through its polygon, but a
pair's two edges may come from different polygons and the pair can
outlive both, so there is nothing to look through. The command surface
is FLAT, so every pair a check produces sits in the top cell's frame and
the report attributes it there.

A SYMMETRIC FLAG, per pair. The reference marks the output of a
single-layer check -- width, space, notch, isolated -- as symmetric: the
two edges are commutable, and the pair is written and compared in a
canonical order. A two-layer check's pair is not: which edge is first
says which layer it came from. The flag is a column because the
reference carries it per pair, and it is optional because a hand-built
pair is asymmetric unless it says otherwise.
"""

from __future__ import annotations

from davinci.arrays.edge import native_column


class EdgePairArray:
    """Edge pairs, as columns. One row per pair.

    Produced by two-edge checks -- a width or space violation is a pair of
    edges, not a polygon and not a single edge. No layer READ produces one;
    a reader makes rings.

    Order within a pair is meaningful for a directional check: an "a" that
    became a "b" would flip which side of a rule the violation was reported
    against.
    """

    __slots__ = ("a_x1", "a_y1", "a_x2", "a_y2",
                 "b_x1", "b_y1", "b_x2", "b_y2", "symmetric")

    def __init__(self, a_x1, a_y1, a_x2, a_y2, b_x1, b_y1, b_x2, b_y2,
                 symmetric=None):
        """Bind the edge-pair columns.

        Parameters
        ----------
        a_x1, a_y1, a_x2, a_y2 : array
            The "a" edge.
        b_x1, b_y1, b_x2, b_y2 : array
            The "b" edge. Order within a pair is MEANINGFUL for a
            directional check.
        symmetric : array or None, optional
            One bool per pair: the two edges are commutable. None means
            no pair is.
        """
        (self.a_x1, self.a_y1, self.a_x2, self.a_y2) = native_column(a_x1), native_column(a_y1), native_column(a_x2), native_column(a_y2)
        (self.b_x1, self.b_y1, self.b_x2, self.b_y2) = native_column(b_x1), native_column(b_y1), native_column(b_x2), native_column(b_y2)
        self.symmetric = native_column(symmetric)

    @property
    def size(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the array.
        """
        return int(self.a_x1.shape[0])

    @property
    def dtype(self):
        """The run's coordinate width, as a numpy dtype.

        Returns
        -------
        numpy.dtype
            int32 or int64 -- one width for the whole run.
        """
        return self.a_x1.dtype

    def __len__(self) -> int:
        """Row count.

        Returns
        -------
        int
            The same number :attr:`size` gives.
        """
        return self.size

    def __repr__(self) -> str:
        """Row count, and the coordinate width.

        Returns
        -------
        str
            One line.
        """
        return f"<EdgePairArray pairs={self.size} coord={self.dtype}>"
