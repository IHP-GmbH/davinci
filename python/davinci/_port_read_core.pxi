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
"""Layout-owned inputs for the native read command."""

cdef extern from "hierarchy/layout_read_selection.hpp" namespace "davinci::hierarchy":
    cpp_bool read_design_flat(const LayoutDatabase&)
    enum class TopStatus:
        Chosen
        Missing
        Ambiguous
    cppclass ReadTop:
        TypedSpan ids
        TopStatus status
        string shown
    ReadTop choose_read_top(const LayoutDatabase&, const TypedSpan&, const string*) except +
    void install_read_tops(LayoutDatabase&, const TypedSpan&) except +

    cppclass ReadMatrixColumns:
        TypedSpan fields[4]
        int64_t cells

    ReadMatrixColumns read_variant_snapshot(const LayoutDatabase&) except +
    ReadMatrixColumns read_linear_entries(const LayoutDatabase&, const TypedSpan&) except +


def _read_design_flat(Layout core not None):
    return bool(read_design_flat(core._db[0]))


def _read_root_hint(Layout core not None):
    cdef const vector[CellId]* roots = &core._db.top_cells()
    return <int64_t>roots.at(0) if roots.size() == 1 else -1


def _decide_read_top(path, Layout core not None, _PinnedColumn candidates not None, top_cell):
    core._validate_read_names()
    cdef string encoded
    cdef const string* request = NULL
    if top_cell is not None:
        wanted = str(top_cell)
        encoded = wanted.encode("utf-8")
        request = &encoded
    cdef ReadTop result = choose_read_top(core._db[0], candidates.span, request)
    if result.status == TopStatus.Missing:
        raise ValueError(f"{path}: top_cell {wanted!r} is not a cell of this layout")
    if result.status == TopStatus.Ambiguous:
        shown = result.shown.decode("utf-8")
        raise RuntimeError(
            f"{path}: {result.ids.length()} top cells ({shown}) -- a "
            "multi-top layout needs an explicit choice, because the "
            "top decides every downstream answer. Reopen with "
            'Layout(path, top_cell="NAME").')
    if request == NULL:
        wanted = result.shown.decode("utf-8") if result.ids.length() else None
    return pinned_column_v1(None, result.ids), wanted


def _install_read_tops(Layout core not None, _PinnedColumn ids not None):
    install_read_tops(core._db[0], ids.span)
    core._tree_cache = None
    core._exported_top_cells = None


def _read_variant_inputs(Layout core not None):
    cdef ReadMatrixColumns snapshot = read_variant_snapshot(core._db[0])
    return tuple(pinned_column_v1(None, snapshot.fields[k]) for k in range(4)), snapshot.cells


def _read_matrix_entries(Layout core not None, _PinnedColumn rows not None):
    cdef ReadMatrixColumns entries = read_linear_entries(core._db[0], rows.span)
    return tuple(pinned_column_v1(None, entries.fields[k]) for k in range(4))


cdef object _deferred_cell_column = object()
_deferred_cells = _deferred_cell_column


cdef class _ReadCells:
    """Pin the layout and retain only the Python objects exported from this view."""
    cdef public object _layout, _names, _local_polygons, _local_vertices
    cdef public dict _indexed

    def _bind_cells(self, layout, names, polygons, vertices):
        self._layout = layout
        self._names, self._local_polygons, self._local_vertices = names, polygons, vertices
        self._indexed = None

    def _cell_count(self):
        return self._layout.cell_count if self._names is _deferred_cell_column else len(self._names)

    def _export_name(self, index):
        # Normalize ordinary integer keys without exporting the whole list.
        if self._names is _deferred_cell_column and type(index) is int:
            n = self._layout.cell_count
            if -n <= index < n:
                key = index if index >= 0 else n + index
                if self._indexed is None:
                    self._indexed = {}
                if key in self._indexed:
                    return self._indexed[key]
                value = self._layout._cell_name(key)
                if self._names is _deferred_cell_column:
                    return self._indexed.setdefault(key, value)
        return self._export_names()[index]

    def _export_names(self):
        if self._names is _deferred_cell_column:
            names = self._layout._cell_names(self._indexed)
            if self._names is _deferred_cell_column:
                self._names = names
                self._indexed = None
        return self._names

    def _export_counts(self, bint vertices):
        if vertices:
            if self._local_vertices is _deferred_cell_column:
                values = self._layout._local_cell_counts(True)
                if self._local_vertices is _deferred_cell_column:
                    self._local_vertices = values
            return self._local_vertices
        if self._local_polygons is _deferred_cell_column:
            values = self._layout._local_cell_counts(False)
            if self._local_polygons is _deferred_cell_column:
                self._local_polygons = values
        return self._local_polygons
