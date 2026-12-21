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
"""Pinned report input and writer dispatch."""

cdef extern from "io/report_dispatch.hpp" namespace "davinci::io::report_input":
    CellId first_top(const LayoutDatabase&) except +
    ProjectedColumns report_project "davinci::io::report_input::project"(
        const PlacementTreeC&, const vector[TypedSpan]&, int, const ProjectionOptions&) except +
    cppclass ReportBatch "davinci::io::report_input::Batch":
        ReportBatch(OutputKind, const vector[TypedSpan]&) except +
        size_t size() noexcept
        cppbool lengths_valid() noexcept
        cppbool flags_valid() noexcept
        cppbool coordinate_type_valid() noexcept
        size_t write(LyrdbReport&, const LayoutDatabase&, const string&, const string&, const ItemNotes&) except +
    enum class ReportRoute "davinci::io::report_input::Route":
        Stored
        Polygons
        Edges
        Pairs
    ReportRoute report_route "davinci::io::report_input::route"(OutputKind, cppbool) noexcept
    cppclass ReportWriter "davinci::io::report_input::Report"(LyrdbReport):
        ReportWriter(string, string, int) except +
        int requested
        cppbool needs_width(size_t) noexcept
        void apply_width(int) except +


def _report_projection(PlacementTree tree not None, tuple pins, bint edges, bint sources, int threads, budget):
    held = tree._held()
    cdef ProjectionOptions options
    options.edges, options.source = edges, sources
    if budget is not None:
        budget = int(budget)
        if 0 <= budget < (1 << 127):
            options.budget.high = budget >> 64
            options.budget.low = budget & ((1 << 64) - 1)
    cdef ProjectedColumns result = report_project(tree._tree[0], _placement_fields(pins),
                                                  _thread_count(threads), options)
    if result.past_extent:
        # Nothing was written: the projection would wrap the pins' width.
        raise OverflowError(f"project: the flat projection may reach |coordinate| "
                            f"{result.extent:.6g}, past the run width's {result.limit:.6g}")
    if result.past_budget:
        needed = (int(result.needed.high) << 64) + result.needed.low
        raise MemoryError(f"flatten: the flat projection takes {needed} bytes, over the budget of {budget}")
    fields = (numpy_column_v1(None, result.sizes), numpy_column_v1(None, result.x),
              numpy_column_v1(None, result.y))
    return (*fields, numpy_column_v1(None, result.source)) if sources else fields


cdef CheckedView _report_view(_PinnedColumn pin, ColumnKind kind, size_t width) except *:
    return pin.span.view(kind, width, 0, pin.span.length())


cdef class _ReportNotes:
    cdef ItemNotes data
    cdef CheckedView text, notes, items, kinds

    def __cinit__(self, packed):
        if packed is None:
            return
        self.text = _report_view(packed[1], ColumnKind.UInt8, 1)
        self.notes = _report_view(packed[2], ColumnKind.UInt64, 8)
        self.items = _report_view(packed[3], ColumnKind.UInt64, 8)
        self.data.text = <const char*>self.text.data
        self.data.note_off = <const uint64_t*>self.notes.data
        self.data.item_off = <const uint64_t*>self.items.data
        if packed[4] is not None:
            self.kinds = _report_view(packed[4], ColumnKind.UInt8, 1)
            self.data.kind = <const uint8_t*>self.kinds.data


cdef object _report_top(layout):
    cdef Layout core
    cdef shared_ptr[const vector[CellId]] chosen
    if type(layout) is Layout:
        core = layout
        if core._exported_top_cells is None:
            chosen = core._db.chosen_tops()
            if chosen.get() != NULL and not chosen.get().empty():
                return chosen.get().front()
        elif core._exported_top_cells:
            return int(core._exported_top_cells[0])
        core._validate_read_names()
        return first_top(core._db[0])
    # A foreign layout supplies its own name table and lookup protocol.
    ids = getattr(layout, "chosen_top_cells", None)
    if ids:
        return int(ids[0])
    names = layout.cells.names
    top = layout.top_cell
    if top is None or top not in names:
        raise RuntimeError("generated edge pairs need a settled top cell to be attributed to")
    return names.index(top)


cdef int _refuse_batch(ReportBatch* batch, OutputKind kind) except -1:
    if kind != OutputKind_Polygon and not batch.lengths_valid():
        if kind == OutputKind_Edge:
            raise ValueError("edge report columns must be equal one-dimensional arrays")
        raise ValueError("edge-pair report columns must be equal one-dimensional arrays")
    if not batch.coordinate_type_valid():
        if kind == OutputKind_Polygon:
            raise TypeError("xs/ys must both be int32 or both int64")
        if kind == OutputKind_Edge:
            raise TypeError("edge coordinates must share int32 or int64 width")
        raise TypeError("edge-pair coordinates must share int32 or int64 width")
    if kind == OutputKind_Polygon and not batch.lengths_valid():
        raise ValueError("ring_off must have n_poly + 1 entries")
    if not batch.flags_valid():
        raise ValueError("edge-pair symmetric flags must be one per pair")
    return 0


cdef object _write_generated(Report report, OutputKind kind, layer, rows, category, description, notes):
    from davinci._kernel import _report_edges, _report_notes, _report_pairs, _report_polygon_input

    if type(report) is not Report:
        if kind == OutputKind_Polygon:
            method, arrays = report.add_output_arrays, _generated_polygon_report_arrays(layer, rows)
        elif kind == OutputKind_Edge:
            method, arrays = report.add_output_edge_arrays, _generated_edge_report_arrays(layer, rows)
        else:
            method, arrays = report.add_output_edge_pair_arrays, _generated_edge_pair_report_arrays(layer, rows)
        name = category or f"layer_{layer.layer}_{layer.datatype}"
        packed = _output_notes(layer, rows, notes, report._layout, arrays if kind == OutputKind_Polygon else None)
        return method(name, description, *arrays, notes=packed)
    if kind == OutputKind_Polygon:
        fields, name, packed = _report_polygon_input(layer, rows, category, notes, report._layout)
    else:
        fields = _report_edges(layer, rows) if kind == OutputKind_Edge else _report_pairs(layer, rows)
        name = category or f"layer_{layer.layer}_{layer.datatype}"
        packed = _report_notes(layer, rows, notes, int(report._layout.dbu))

    cdef unique_ptr[ReportBatch] batch
    batch.reset(new ReportBatch(kind, _placement_fields(fields)))
    _refuse_batch(batch.get(), kind)
    cdef string cat = str(name).encode("utf-8")
    cdef string desc = str(description or "").encode("utf-8")
    cdef size_t count = batch.get().size()
    if packed is not None and packed[0] != count:
        raise ValueError(f"notes describe {packed[0]} items, but {count} are written")
    cdef _ReportNotes admitted = _ReportNotes(packed)
    report._width_for(count)
    return batch.get().write(report._report[0], report._layout._db[0], cat, desc, admitted.data)


cdef object _write_arrays(Report report, OutputKind kind, tuple columns, category, description, notes, flags=None):
    from davinci._kernel import _report_array_columns, _report_note_columns

    cdef str shape = "polygon" if kind == OutputKind_Polygon else "edge" if kind == OutputKind_Edge else "pair"
    cdef unique_ptr[ReportBatch] batch
    batch.reset(new ReportBatch(kind, _placement_fields(_report_array_columns(shape, columns, flags))))
    _refuse_batch(batch.get(), kind)
    cdef string cat = str(category).encode("utf-8")
    cdef string desc = str(description or "").encode("utf-8")
    cdef size_t count = batch.get().size()
    cdef _ReportNotes admitted = _ReportNotes(_report_note_columns(_packed_notes(notes, count)))
    report._width_for(count)
    return batch.get().write(report._report[0], report._layout._db[0], cat, desc, admitted.data)
