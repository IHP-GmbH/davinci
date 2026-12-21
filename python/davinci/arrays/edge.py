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

from davinci._kernel import (
    _StorageTable, _array_dtype, _array_engine_owned,
    _array_public_column, _bind_edges, _storage_columns, _storage_length,
)


class _NativeEdgeArray(_StorageTable):
    """Publish a native command result as mutable array columns on first access."""

    # Each facade exposes this slot under its producer-specific owner name.
    __slots__ = ("_packed",)

    @classmethod
    def _from_native(cls, owner):
        """Hold a packed command result until a caller requests its mutable columns.

        Parameters
        ----------
        owner : native handle
            The native distance command's owned result.
        """
        # The native base's own __new__ (object.__new__ refuses an extension
        # type); the linter cannot see that base, so it misreads the call.
        out = cls.__new__(cls)  # pylint: disable=no-value-for-parameter
        object.__setattr__(out, cls._owner_slot, owner)
        return out

    def _export(self):
        """Populate the public slots with writable views that pin the native allocation.

        Returns
        -------
        None
            Each later read returns the same column object.
        """
        owner = getattr(self, self._owner_slot)
        if owner is None:
            return
        columns = self._column_views(owner)
        if getattr(self, self._owner_slot) is not owner:
            return
        for name, column in zip(self._column_names, columns):  # loop-ok: fixed public columns
            object.__setattr__(self, name, column)
        object.__setattr__(self, self._owner_slot, None)

    def __getattr__(self, name):
        """Expose the columns on their first explicit read.

        Parameters
        ----------
        name : str
            Requested attribute.
        """
        if name == self._owner_slot:
            return None
        if name in self._column_names and getattr(self, self._owner_slot) is not None:
            self._export()
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        """Make a replacement column visible to every subsequent command.

        Parameters
        ----------
        name, value
            The slot and its new value.
        """
        if name in self._column_names and getattr(self, self._owner_slot) is not None:
            self._export()
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        """Remove an exported or pending column from the public array.

        Parameters
        ----------
        name : str
            Slot to delete.
        """
        if name in self._column_names and getattr(self, self._owner_slot) is not None:
            self._export()
        object.__delattr__(self, name)


_COLUMNS = ("poly_id", "x1", "y1", "x2", "y2")


@_storage_columns("edge", *_COLUMNS)
class EdgeArray(_NativeEdgeArray):
    """Edges, as columns. One row per edge.

    A ring of N vertices is exactly N edges, including the closing edge back
    to the first vertex, so there is no repeated first point to strip.

    x1/y1/x2/y2 are int32 or int64 -- ONE width for the whole run, chosen at
    load. They are never float: a coordinate that reached a float would put a
    float upstream of every predicate built on it.
    """

    _column_names = _COLUMNS
    _native_edges = _NativeEdgeArray._packed
    _owner_slot = "_native_edges"
    __slots__ = _COLUMNS

    @staticmethod
    def _column_views(owner):
        """Expose the native endpoint and provenance buffers.

        Parameters
        ----------
        owner : native handle
            The five columns of the expression result.
        """
        return owner.columns()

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
        _bind_edges(self, EdgeArray, (poly_id, x1, y1, x2, y2), _column_facts)

    @property
    def size(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the array.
        """
        if self._native_edges is not None:
            return self._native_edges.size
        return _storage_length(self, "poly_id")

    @property
    def dtype(self):
        """The run's coordinate width, as a numpy dtype.

        Returns
        -------
        numpy.dtype
            int32 or int64 -- one width for the whole run.
        """
        return self._native_edges.dtype if self._native_edges is not None else _array_dtype(self, "x1")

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
    return _array_engine_owned(value)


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
    return _array_public_column(value)
