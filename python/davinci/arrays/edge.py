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
"""The columns of an EDGE layer.

An edge layer is a different thing from a polygon layer's outlines: it
is produced by an operation, and a check written against edges must not
silently run on the boundary of polygons. That distinction is why
``Layer.edge_array`` refuses a polygon layer rather than handing over
the edges it could build.
"""

from __future__ import annotations


class EdgeArray:
    """Edges, as columns. One row per edge.

    A ring of N vertices is exactly N edges, including the closing edge back
    to the first vertex, so there is no repeated first point to strip.

    x1/y1/x2/y2 are int32 or int64 -- ONE width for the whole run, chosen at
    load. They are never float: a coordinate that reached a float would put a
    float upstream of every predicate built on it.
    """

    __slots__ = ("poly_id", "x1", "y1", "x2", "y2")

    def __init__(self, poly_id, x1, y1, x2, y2):
        """Bind the edge columns.

        Parameters
        ----------
        poly_id : array
            int64 ultimate owning polygon row per edge.
        x1, y1, x2, y2 : array
            Edge endpoints at the run's coordinate width.

        Raises
        ------
        TypeError
            If ids are not int64 or coordinates are not one shared int32
            or int64 width.
        ValueError
            If a column is not one-dimensional or lengths differ.
        """
        facts = (_column_facts("poly_id", poly_id),
                 _column_facts("x1", x1), _column_facts("y1", y1),
                 _column_facts("x2", x2), _column_facts("y2", y2))
        lengths, dtypes = zip(*facts)
        if len(set(lengths)) != 1:
            raise ValueError("EdgeArray columns must have equal lengths")
        if dtypes[0] != "int64":
            raise TypeError("EdgeArray poly_id must be int64")
        if len(set(dtypes[1:])) != 1 or dtypes[1] not in ("int32", "int64"):
            raise TypeError("EdgeArray coordinates must share int32 or int64")
        self.poly_id = native_column(poly_id)
        self.x1, self.y1 = native_column(x1), native_column(y1)
        self.x2, self.y2 = native_column(x2), native_column(y2)

    @property
    def size(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the array.
        """
        return int(self.poly_id.shape[0])

    @property
    def dtype(self):
        """The run's coordinate width, as a numpy dtype.

        Returns
        -------
        numpy.dtype
            int32 or int64 -- one width for the whole run.
        """
        return self.x1.dtype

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
        return f"<EdgeArray edges={self.size} coord={self.dtype}>"


def _column_facts(name, column):
    """Shape and dtype facts for one carrier column.

    Parameters
    ----------
    name : str
        Column name, used in refusals.
    column : array
        NumPy array.

    Returns
    -------
    tuple
        ``(length, dtype name)``.

    Raises
    ------
    TypeError
        If the object does not expose array shape and dtype.
    ValueError
        If it is not one-dimensional.
    """
    shape = getattr(column, "shape", None)
    dtype = getattr(column, "dtype", None)
    if shape is None or dtype is None:
        raise TypeError(f"EdgeArray {name} must be an array column")
    if len(shape) != 1:
        raise ValueError(
            f"EdgeArray {name} must be one-dimensional, got {tuple(shape)}")
    return int(shape[0]), str(dtype)


def is_engine_owned(value):
    """Whether a column's memory belongs to the engine (a view over ``_core`` / ``_kernel`` storage).

    Parameters
    ----------
    value : object
        An array, a memoryview or anything else.

    Returns
    -------
    bool
        True when following the array bases ends at an engine object; nothing is copied to ask.
    """
    owner = value
    while True:
        if isinstance(owner, memoryview):
            owner = owner.obj
        elif type(owner).__module__ == "numpy" and getattr(owner, "base", None) is not None:
            owner = owner.base
        else:
            break
    return type(owner).__module__ in ("davinci._core", "davinci._kernel")


def native_column(value):
    """Expose native storage for an externally supplied numeric column.

    Parameters
    ----------
    value : array or None
        An input column, or an absent optional column.

    Returns
    -------
    numpy.ndarray or None
        Existing engine views stay views; other storage moves to C++.
    """
    if value is None:
        return None
    if is_engine_owned(value):
        return value
    from davinci._kernel import facade_column

    return facade_column(value)
