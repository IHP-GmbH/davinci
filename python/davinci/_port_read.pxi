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
"""The native hierarchy and the handles for its public exports."""


cdef object _gather_read_field(object value, _PinnedColumn rows):
    if value is None:
        return None
    if isinstance(value, _RecordColumn):
        value = (<_RecordColumn>value).export()
    return facade_column(_slot_argument(value), rows=rows, _native=True)


cdef class _LayoutRead:
    def __cinit__(self, _PinnedColumn child not None, _PinnedColumn parent not None, int64_t cells, int64_t file_root):
        with nogil:
            self.state.reset(new LayoutRead(child.span, parent.span, cells, file_root))

    cdef object candidates(self, path, core):
        cdef LayoutRead* state = self.state.get()
        if state.cycle_count:
            raise RuntimeError(
                f"{path}: cyclic cell hierarchy -- cell "
                f"{core.cells.name(state.first_stuck)!r} is placed inside its own "
                f"subtree ({state.cycle_count} cell(s) on or below a cycle); a "
                "cyclic layout has no flattening and is refused")
        return pinned_column_v1(None, state.candidates())

    cdef tuple choose(self, _PinnedColumn ids):
        with nogil:
            self.state.get().choose(ids.span)
        self.selected = ids.span
        return (_p8_view(self.state.get().depth, True),
                _p8_view(self.state.get().reach, True) if self.state.get().reach.get() != NULL else None)

    @property
    def flat(self):
        return bool(self.state.get().flat)

    def top_ids(self):
        cdef CheckedView pin = self.selected.view(ColumnKind.UInt32, sizeof(uint32_t), 0, self.selected.length())
        if pin.length == 0:
            return []
        return memoryview(<const uint32_t[:pin.length]>pin.data).tolist()

    def cell_graph(self):
        if self.graph is not None:
            return self.graph
        with nogil:
            self.state.get().prepare_cell_graph()
        cdef PortP5CellGraph graph = PortP5CellGraph.__new__(PortP5CellGraph)
        if self.graph is None:
            graph._nodes = self.state.get().cell_count
            graph._graph = hold_graph(self.state.get().take_cell_graph())
            self.graph = graph
        return self.graph

    def scoped_layer(self, core, layer, number, datatype):
        from davinci.arrays import PolygonArray
        from davinci.layer import Layer

        if self.state.get().reach.get() == NULL or layer.size == 0:
            return layer
        cdef list held = []
        cdef P8Column cells = _p8_column(core._variant_cells(_native=True), held)
        cdef P8Column variants = _p8_column(layer.polygon_array._buffer_cell_trans_id, held)
        cdef P8Column x = _p8_column(layer._buffer_x, held), y = _p8_column(layer._buffer_y, held)
        cdef P8Column sizes = _p8_column(layer._buffer_sizes, held)
        cdef vector[shared_ptr[P8Buffer]] packed
        with nogil:
            packed = self.state.get().scoped_polygons(cells, variants, x, y, sizes)
        if packed.empty():
            return layer
        xx, yy, counts, offsets, keep = _p8_views(packed, True)
        number, datatype = int(number), int(datatype)
        columns = layer.polygon_array
        polygons = PolygonArray(_gather_read_field(columns._buffer_cell_trans_id, keep),
                                _gather_read_field(columns._buffer_vertex_count, keep),
                                _gather_read_field(columns._buffer_ortho, keep),
                                _gather_read_field(columns._buffer_ring, keep))
        scoped = Layer("polygon", number, datatype, polygon_array=polygons, layout=core)
        scoped._x, scoped._y, scoped._sizes = xx, yy, counts
        scoped._build_polygon_facts(offsets)
        scoped._deep_rows = True
        scoped._register(core.store, is_original=False)
        return scoped


def _open_layout_read(core, path, top_cell, _PinnedColumn child not None, _PinnedColumn parent not None):
    from davinci._core import _decide_read_top, _install_read_tops, _read_root_hint

    cdef _LayoutRead read = _LayoutRead(child, parent, core.cell_count, _read_root_hint(core))
    ids, name = _decide_read_top(path, core, read.candidates(path, core), top_cell)
    depth, reach = read.choose(ids)
    if reach is not None:
        core.set_read_scope(reach)
    _install_read_tops(core, ids)
    return read, name, depth, reach

def _polygon_read_result(layer, spec):
    # A bare read never inspects the adopted object's size.
    cdef int64_t rows = layer.size if spec is not None else 0
    if read_action(spec is not None, False, rows) == ReadAction.TransformPolygons:
        from davinci._port_p8_cmds import transform_read
        return transform_read(layer, spec)
    return layer


def _read_label_layer(core, number, texttype, spec):
    if read_action(spec is not None, True, 0) == ReadAction.RefuseLabels:
        raise NotImplementedError(
            "read_labels under a global_transform is not "
            "implemented: transformed has no text receiver yet, "
            "and labels that ignored the transform beside polygons "
            "that honoured it would misregister every text")
    return core.read_labels(int(number), int(texttype))

def _cell_export_state(cells):
    # The stored slot names also admit eager Cells snapshots from older releases.
    maker, args, (namespace, slots) = _slot_reduction(cells)
    slots.update(_layout=cells._layout, _names=cells.names, _local_polygons=cells.local_polygons,
                 _local_vertices=cells.local_vertices)
    return maker, args, (namespace, slots)
