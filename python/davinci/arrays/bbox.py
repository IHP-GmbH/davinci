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
"""Bounding boxes, one row per cell-transform variant.

Two of these hang off a polygon layer and they answer different
questions:

    local   what this variant's OWN geometry spans, in its own frame
    deep    what it spans once everything placed beneath it is included

Row index IS the cell_trans_id, so the two are directly comparable and
either can be indexed by a polygon's own ``cell_trans_id`` without a
lookup.

EMPTY IS A STATE, NOT A ZERO. A variant with nothing in it keeps
``has`` False and its four coordinates are not meaningful -- a zeroed
box would read as a real box at the origin, which is the shape of
answer that gets believed.
"""

from __future__ import annotations

from davinci.arrays.edge import native_column


class BBoxArray:
    """Per-variant bounding boxes, as columns.

        box = layer.deep_bbox_array
        box.size                -> rows, one per cell_trans_id
        box.x_ll[v]             -> that variant's lower-left x
        box.has[v]              -> whether the box means anything

    Holds no geometry and computes nothing; the layer fills it once
    after the read.
    """

    __slots__ = ("x_ll", "y_ll", "x_ur", "y_ur", "has")

    def __init__(self, x_ll, y_ll, x_ur, y_ur, has):
        """Bind the box columns.

        Parameters
        ----------
        x_ll, y_ll, x_ur, y_ur : numpy.ndarray
            Corners at the run's coordinate width. Row index is the
            cell_trans_id; there is no id column, because the row IS
            the id and storing it again invites the two to disagree.
        has : numpy.ndarray
            Per variant: is there anything in this box. False leaves
            the four coordinates undefined rather than zero.
        """
        (self.x_ll, self.y_ll) = native_column(x_ll), native_column(y_ll)
        (self.x_ur, self.y_ur) = native_column(x_ur), native_column(y_ur)
        self.has = native_column(has)

    @property
    def size(self) -> int:
        """Row count -- the layout's cell-transform variant count.

        Returns
        -------
        int
            Rows.
        """
        return int(self.has.shape[0])

    def __len__(self) -> int:
        """Row count.

        Returns
        -------
        int
            The same number :attr:`size` gives.
        """
        return self.size

    def of(self, cell_trans_id: int):
        """One variant's box, or None when it holds nothing.

        Parameters
        ----------
        cell_trans_id : int
            Which variant.

        Returns
        -------
        tuple or None
            ``(x_ll, y_ll, x_ur, y_ur)``, or None for an empty variant.

        Notes
        -----
        None rather than a zero box, for the same reason ``has``
        exists: a caller that forgot to check would otherwise get four
        numbers that look like an answer.
        """
        if not bool(self.has[cell_trans_id]):
            return None
        return (int(self.x_ll[cell_trans_id]), int(self.y_ll[cell_trans_id]),
                int(self.x_ur[cell_trans_id]), int(self.y_ur[cell_trans_id]))

    def __repr__(self) -> str:
        """Row count and how many rows hold anything.

        Returns
        -------
        str
            One line.
        """
        return (f"<BBoxArray variants={self.size} "
                f"occupied={self._occupied()}>")

    def _occupied(self):
        """Count occupied variants in native code.

        Returns
        -------
        int
            Occupied variants.
        """
        from davinci._kernel import facade_reduce

        return facade_reduce(self.has)
