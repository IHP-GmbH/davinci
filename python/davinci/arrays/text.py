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
"""The columns of a TEXT layer.

The one array whose payload is not numbers. Coordinates are zero-copy
views like every other column, but the strings live in a C++ container
and cannot be viewed at all -- so they are built on first access and
cached. Read only the positions and nothing is copied.
"""

from __future__ import annotations

from davinci.arrays.edge import native_column


class TextArray:
    """Labels, as columns. One row per label.

    THE ONE ARRAY WHOSE PAYLOAD IS NOT NUMBERS. x/y are zero-copy views like
    every other coordinate column, but the strings live in a C++
    std::vector<std::string> and cannot be viewed at all -- so `text` builds a
    Python list on FIRST ACCESS and caches it. Read only the coordinates and
    nothing is copied; ask for the strings and you pay once, deliberately.

    There is no transform column. There was, and every row of it was identity,
    because the label decoder does not read STRANS/MAG/ANGLE off a TEXT
    record -- a column that is always the same value is a claim, not data. It
    returns when the decoder fills it.
    """

    __slots__ = ("cell_trans_id", "x", "y",
                 "_strings", "_text_cache")

    def __init__(self, cell_trans_id, x, y, strings):
        """Bind the label columns.

        Parameters
        ----------
        cell_trans_id : array
            uint32 owning variant per label.
        x, y : array
            Label positions, zero-copy views like every coordinate
            column.
        strings : callable
            Builds the python string list on demand. NOT a view: the
            strings live in a C++ container and cannot be viewed at
            all, so they are built once and cached.
        """
        self.cell_trans_id = native_column(cell_trans_id)
        (self.x, self.y) = native_column(x), native_column(y)
        self._strings = strings              # callable: builds the list
        self._text_cache = None

    @property
    def text(self) -> list[str]:
        """The label strings.

        Returns
        -------
        list of str
            One per label.

        Notes
        -----
        Built on FIRST ACCESS and cached. Read only the coordinates and
        nothing is copied; ask for the strings and you pay once,
        deliberately.
        """
        if self._text_cache is None:
            self._text_cache = self._strings()
        return self._text_cache

    @property
    def size(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the array.
        """
        return int(self.cell_trans_id.shape[0])

    @property
    def dtype(self):
        """The run's coordinate width, as a numpy dtype.

        Returns
        -------
        numpy.dtype
            int32 or int64 -- one width for the whole run.
        """
        return self.x.dtype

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
        return f"<TextArray texts={self.size} coord={self.dtype}>"
