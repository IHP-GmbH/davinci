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


cdef class _CompactMatrix:
    pass


cdef class PlacementMatrixSlot:
    """Hold the open-time snapshot and publish its mutable dictionary on first access."""
    def __get__(self, instance, owner):
        if instance is None:
            return self
        values = vars(instance)
        if "variant_matrix" not in values:
            raise AttributeError("variant_matrix")
        matrix = values["variant_matrix"]
        if isinstance(matrix, _CompactMatrix):
            matrix = values["variant_matrix"] = _matrix_export((<_CompactMatrix>matrix).values)
        return matrix

    def __set__(self, instance, value):
        vars(instance)["variant_matrix"] = value

    def __delete__(self, instance):
        if "variant_matrix" not in vars(instance):
            raise AttributeError("variant_matrix")
        del vars(instance)["variant_matrix"]

def _open_placement_matrix(core):
    """Take one registry snapshot before subsequent reads can extend it."""
    from davinci._core import _read_variant_inputs

    fields, count = _read_variant_inputs(core)
    return placement_variant_matrix(dict(zip(("cell", "angle", "mag", "mirror"), fields)), count, defer_export=True)


def placement_variant_matrix(columns, count=None, bint defer_export=False):
    """Compute compact entries at snapshot time and export them on demand."""
    cdef list keep = []
    cdef P8Column cell = _p8_column(columns["cell"], keep)
    cdef int64_t largest
    if count is None:
        with nogil:
            largest = p8_max(cell)
        count = int(largest) + 1
    angle, mag, mirror = columns["angle"], columns["mag"], columns["mirror"]
    cdef P8Column aa = _p8_column(angle, keep), gg = _p8_column(mag, keep)
    cdef P8Column mm = _p8_column(mirror, keep)
    cdef int64_t cells = count
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = placement_matrix(aa, gg, mm, cell, cells)
    cdef _CompactMatrix result
    if defer_export:
        result = _CompactMatrix.__new__(_CompactMatrix)
        out[4].reset()
        result.values = move(out)
        return result
    return _matrix_export(out)

cdef tuple _matrix_indices = (("a", 5), ("b", 6), ("c", 7), ("d", 8), ("nvid", 3),
                              ("ortho", 0), ("q", 1), ("m", 2))

cdef dict _matrix_export(const vector[shared_ptr[P8Buffer]]& values):
    return {key: _p8_view(values[i]) for key, i in _matrix_indices}

def placement_identity(layer, variants):
    """Check all indices, then compare their variants with their cells' identities."""
    from davinci._core import _placement_source, _placement_variants
    core = layer.layout
    source = _placement_source(core)
    columns = _placement_variants(source) if source is not None else core.cell_trans_columns()
    angle, mag, mirror, cell = columns["angle"], columns["mag"], columns["mirror"], columns["cell"]
    cdef int64_t count = core.cell_count
    cdef list keep = []
    cdef P8Column aa = _p8_column(angle, keep), gg = _p8_column(mag, keep)
    cdef P8Column mm = _p8_column(mirror, keep), cc = _p8_column(cell, keep)
    cdef vector[shared_ptr[P8Buffer]] info = p8_matrix(aa, gg, mm, cc, count)
    return bool(placement_identical(cc, info[4].get()[0], _p8_column(variants, keep)))

cdef tuple _placement_names(bint lattice):
    if lattice:
        return (("ref_cell_trans_id", "parent_cell_trans_id", "x", "y", "columns", "rows",
                 "col_step_x", "col_step_y", "row_step_x", "row_step_y"),
                ("a_ref_ct", "a_parent_ct", "a_ref_cell", "a_parent", "a_x", "a_y", "a_cols",
                 "a_rows", "a_csx", "a_csy", "a_rsx", "a_rsy"))
    return (("ref_cell_trans_id", "parent_cell_trans_id", "x", "y"),
            ("s_ref_ct", "s_parent_ct", "s_ref_cell", "s_parent", "s_dx", "s_dy"))

cdef shared_ptr[P8Buffer] _take_field(value, rows, int target, bint host):
    cdef list keep = []
    cdef P8Column source, selection
    if host and not isinstance(value, _PinnedColumn):
        value = _p7_i64(value)
    source = _p8_column(value, keep)
    if rows is not None:
        selection = _p8_column(_p7_i64(rows) if host else rows, keep)
    try:
        return p8_convert(source, source.type if target < 0 else target, selection, rows is not None)
    except IndexError:
        if host:
            raise IndexError("row outside column")
        raise

cdef shared_ptr[P8Buffer] _take_cells(cell, shared_ptr[P8Buffer] ids, bint host):
    cdef list keep = []
    cdef P8Column source = _p8_column(_p7_i64(cell) if host else cell, keep)
    cdef P8Column rows = buffer_column(ids.get()[0])
    try:
        return p8_convert(source, source.type, rows, True)
    except IndexError:
        if host:
            raise IndexError("row outside column")
        raise

def placement_columns(table, cell_of, live, bint lattice=False):
    """Accept foreign table fields in the public schema's diagnostic order."""
    if isinstance(live, slice):
        live = None
    names, keys = _placement_names(lattice)
    cdef shared_ptr[P8Buffer] ref = _take_field(table[names[0]], live, 4, False)
    cdef shared_ptr[P8Buffer] parent = _take_field(table[names[1]], live, 4, False)
    out = {keys[0]: _p8_view(ref), keys[1]: _p8_view(parent),
           keys[2]: _p8_view(_take_cells(cell_of, ref, False)), keys[3]: _p8_view(_take_cells(cell_of, parent, False))}
    for name, key in zip(names[2:], keys[4:]):
        out[key] = _p8_view(_take_field(table[name], live, 4 if name in ("columns", "rows") else -1, False))
    return out

def placement_host_tables(core, cell, rows):
    """Admit both placement tables' endpoints before mapping any endpoint to its cell."""
    single, lattice = (None, None) if rows is None else rows
    from davinci._core import _placement_source
    source = _placement_source(core)
    if source is not None:
        ins, arr = source._design_column_tokens("instances"), source._design_column_tokens("arrays")
    else:
        ins, arr = core.instance_columns(), core.array_instance_columns()
    cdef shared_ptr[P8Buffer] ref = _take_field(ins["ref_cell_trans_id"], single, 4, True)
    cdef shared_ptr[P8Buffer] parent = _take_field(ins["parent_cell_trans_id"], single, 4, True)
    cdef shared_ptr[P8Buffer] aref = _take_field(arr["ref_cell_trans_id"], lattice, 4, True)
    cdef shared_ptr[P8Buffer] aparent = _take_field(arr["parent_cell_trans_id"], lattice, 4, True)
    out = {"s_ref_ct": _p8_view(ref), "s_ref_cell": _p8_view(_take_cells(cell, ref, True)),
           "s_parent": _p8_view(_take_cells(cell, parent, True)), "s_parent_ct": _p8_view(parent),
           "a_ref_ct": _p8_view(aref), "a_ref_cell": _p8_view(_take_cells(cell, aref, True)),
           "a_parent": _p8_view(_take_cells(cell, aparent, True)), "a_parent_ct": _p8_view(aparent)}
    for table, live, array in ((ins, single, False), (arr, lattice, True)):
        names, keys = _placement_names(array)
        for name, key in zip(names[2:], keys[4:]):
            value = table[name]
            word = _p8_view(_take_field(value, live, 4, True))
            out[key] = word if name in ("columns", "rows") else word.astype(_placement_dtype(value), copy=False)
    return out

cdef class _PlacementPlan:
    """Native plan for one tree and registry snapshot, with a mutable legacy export."""

    def export(self):
        if self.published is None:
            self.published = _export_placement_plan(self.view.get(), self.tree, self.host)
            # Each public column now retains its allocation independently.
            self.view.reset()
        return self.published

cdef object placement_view_v1(PlacementSnapshot& snapshot, object tree, bint host):
    cdef _PlacementPlan handle = _PlacementPlan.__new__(_PlacementPlan)
    handle.view.reset(new PlacementView(move(snapshot), host))
    handle.tree, handle.host = tree, host
    return handle

cdef dict _export_placement_plan(PlacementView* view, tree, bint host):
    cdef PlacementSnapshot* source = &view.source
    cell, angle, mag, mirror = (pinned_column_v1(None, source.variants[i]).export() for i in range(4))
    levels, mult, parent, child = (
        (numpy_column_v1(None, source.hierarchy[i]) if host else pinned_column_v1(None, source.hierarchy[i])).export()
        for i in range(4))
    matrix = {key: pinned_column_v1(None, view.matrix[i]).export() for key, i in _matrix_indices}
    ident = pinned_column_v1(None, view.matrix[4]).export()
    ins = {key: _p8_view(view.single[i]) for i, key in enumerate(_placement_names(False)[1])}
    arr = {key: _p8_view(view.lattice[i]) for i, key in enumerate(_placement_names(True)[1])}
    if host:
        plan = {"cell_of": cell, "matrix": matrix, "n_cells": source.cells, "ident": ident,
                "level": levels, "top": source.top, "ct_angle": angle, "ct_mag": mag, "ct_mirror": mirror,
                "e_parent": parent, "e_child": child, "n_ct": cell.size}
        for prefix, fields in (("s_", ins), ("a_", arr)):
            for suffix in ("ref_ct", "ref_cell", "parent", "parent_ct"):
                key = prefix + suffix
                plan[key] = fields.pop(key)
        plan.update(ins)
        plan.update(arr)
        plan["_flat_multiplicity"], plan["_tree"] = mult, tree
        return plan
    return {"cell_of": cell, "matrix": matrix, "n_cells": source.cells, "ident": ident,
            "level": levels, "top": source.top, "e_parent": parent, "e_child": child,
            "n_ct": cell.size, "_tree": tree, "_flat_multiplicity": mult, "ct_angle": angle,
            "ct_mag": mag, "ct_mirror": mirror, **ins, **arr}

def placement_weighted_totals(plan, cell, a2):
    """Count first, then pass the native per-cell weights to the core's exact reduction."""
    from davinci.flatweight import flat_multiplicity
    from davinci._core import native_weighted_total
    count = p7_row_count(flat_multiplicity(plan), cell)
    cdef vector[P8Column] cols
    cdef list keep = []
    for name in ("level", "ct_mag", "s_parent", "s_ref_cell", "s_ref_ct",
                 "a_parent", "a_ref_cell", "a_ref_ct", "a_cols", "a_rows"):
        cols.push_back(_p8_column(plan[name], keep))
    cdef int64_t n = plan["n_cells"], top = plan["top"]
    cdef shared_ptr[P8Buffer] weights
    with nogil:
        weights = p8_area_weights(cols, n, top)
    # Admit the measure before the owner, including its rank diagnostic.
    cdef const int64_t[::1] measures
    if isinstance(a2, _PinnedColumn):
        a2 = _ring_pin(a2, np.int64)
    elif isinstance(cell, _PinnedColumn):
        measures = np.ascontiguousarray(a2, dtype=np.int64)
        a2 = measures
    if isinstance(cell, _PinnedColumn):
        cell = _ring_pin(cell, np.uint32)
    return count, native_weighted_total(a2, cell, _p8_view(weights, True))


def read_coordinates_current(layer):
    """Check an unexported read's width without creating public coordinate views."""
    cdef _PinnedColumn x, y
    try:
        a, b = object.__getattribute__(layer, "_buffer_x"), object.__getattribute__(layer, "_buffer_y")
    except AttributeError:
        return False
    if not isinstance(a, _PinnedColumn) or not isinstance(b, _PinnedColumn):
        return False
    x, y = a, b
    if x._exported is not None or y._exported is not None:
        return False
    return ((x.span.kind() != ColumnKind.Int32 and y.span.kind() != ColumnKind.Int32)
            or getattr(layer._layout, "coord_width", None) != "int64")

cdef object _placement_slot(instance, name, bint public=False):
    """Read the native slot unless a public override or a deferred builder owns it."""
    descriptor = getattr(type(instance), name, None)
    cdef _PinnedColumn pin
    cdef ReadColumnSlot slot
    cdef _RecordColumn record
    cdef P8Column col
    if public or not isinstance(descriptor, ReadColumnSlot):
        return getattr(instance, name)
    slot = descriptor
    try:
        value = slot.raw(instance)
    except AttributeError:
        return getattr(instance, name)
    if isinstance(value, _CoordinateOverride):
        return getattr(instance, name)
    if isinstance(value, _PinnedColumn):
        pin = value
        if slot.follow_width and pin._refresh is not None and instance.is_original:
            pin = pin._refresh(pin)
            if pin is not value:
                slot.replace(instance, pin)
        header = pin._exported
        if header is None or (header.shape == (pin.span.length(),)
                and header.dtype == _stream_dtypes[<int>pin.span.kind()]
                and header.flags.c_contiguous and header.flags.aligned
                and (not header.size or header.ctypes.data == <size_t>pin._export_view.data)):
            return pin
        return header
    if isinstance(value, _RecordColumn):
        record = value
        header = record.header()
        if header is not None:
            return header
        col = stored_view(record.col[0])
        if col.type >= 0 and col.stride == record.col.width and <size_t>col.data % record.col.width == 0:
            return _formatted_column(None, foreign_span(col, store_exporter_pin(record), record.col.writable),
                                     record.col.format)
    return _store_export(value)

cdef object _placement_dtype(value):
    if isinstance(value, _PinnedColumn):
        return np.dtype(_column_format(value))
    return np.asarray(value).dtype

cdef bint _foreign_dimensions(tuple inputs):
    return (any(not isinstance(v, _PinnedColumn) and np.ndim(v) > 1 for v in inputs)
            or _placement_dtype(inputs[0]) not in (np.int32, np.int64))

cdef void _refuse_schema(tree, tuple raw, what, windows) except *:
    from davinci._core import _placement_refuse_schema
    x, y, first, sizes, owner = (_store_export(v) for v in raw)
    x = np.ascontiguousarray(x)
    args = (x, np.ascontiguousarray(y, dtype=x.dtype), np.ascontiguousarray(first, dtype=np.int64),
            np.ascontiguousarray(sizes, dtype=np.int64), np.ascontiguousarray(owner, dtype=np.uint32))
    rank = next((v.ndim for v in args if v.ndim != 1), 1)
    _placement_refuse_schema(tree, what, tuple(len(v) for v in args), str(x.dtype), rank, windows)

cdef _PinnedColumn _ring_pin(value, dtype=None, bint trim=False, _PinnedColumn rows=None):
    cdef _PinnedColumn pin
    cdef P8Column col
    cdef list keep = []
    cdef int target
    cdef bytes fmt
    cdef const TypedSpan* selected = NULL
    if rows is not None:
        selected = &rows.span
    if isinstance(value, _PinnedColumn):
        pin = value
        col = admitted_column(placement_admit(pin.span))
        target = col.type if dtype is None else _P8_TYPES[np.dtype(dtype).name]
        if col.type == target and not trim and rows is None and col.stride == pin.span.width():
            return pin
        if col.type != target and not np.can_cast(_stream_dtypes[<int>pin.span.kind()], dtype):
            return _ring_pin(pin.export(), dtype, trim, rows)
        fmt = _column_format(pin)
    else:
        array = np.asarray(value)
        if trim:
            array = array[:-1]
            trim = False
        if dtype is not None and (array.dtype.name not in _P8_TYPES or not np.can_cast(array.dtype, dtype)):
            array = array.astype(dtype, copy=False)
        array = np.require(np.atleast_1d(array), requirements=["C", "A"])
        col = _p8_column(array, keep)
        target = col.type if dtype is None else _P8_TYPES[np.dtype(dtype).name]
        fmt = array.dtype.char.encode("ascii")
        pin = _formatted_column(None, foreign_span(col, store_exporter_pin(keep[-1]), array.flags.writeable), fmt)
        if col.type == target and rows is None:
            return pin
    if col.type != target:
        fmt = np.dtype(dtype).char.encode("ascii")
    if rows is not None:
        fmt = _gather_dtype(np.dtype(fmt)).char.encode("ascii")
    return _formatted_column(None, ring_column(pin.span, target, selected, trim), fmt)

cdef tuple _projection_pins(x, y, first, sizes, owner):
    """Admit coordinates at x's width, with the baseline order of ring-length diagnostics."""
    dtype = _placement_dtype(x)
    return (_ring_pin(x), _ring_pin(y, dtype), _ring_pin(first, np.int64),
            _ring_pin(sizes, np.int64), _ring_pin(owner, np.uint32))

cdef object _ring_sizes(value):
    if isinstance(value, _PinnedColumn) or (np.ndim(value) == 1 and np.asarray(value).dtype in (np.uint32, np.int32, np.uint8)):
        return _ring_pin(value, np.int64)
    return np.asarray(value).astype(np.int64, copy=False)

cdef object _ring_starts(value):
    if isinstance(value, _PinnedColumn):
        return _ring_pin(value, None, True)
    return np.asarray(value)[:-1]

cdef object _reference_column(value, picked, bint as_size):
    dtype = _placement_dtype(value)
    if (isinstance(picked, _PinnedColumn) and (isinstance(value, _PinnedColumn) or np.ndim(value) == 1)
            and dtype.isnative and dtype.kind in "biu" and dtype != np.uint64):
        return _ring_pin(value, np.int64 if as_size else None, False, picked)
    gathered = port_p3_gather(_store_export(value), picked)
    return gathered.astype(np.int64, copy=False) if as_size else gathered

cdef tuple _stored_inputs(layer, bint references, bint public=False):
    base = layer._refbase() if references else None
    if base is None:
        if references:
            x, y = _placement_slot(layer, "_x", public), _placement_slot(layer, "_y", public)
            first = _ring_starts(_placement_slot(layer, "_offsets", public))
            sizes = _ring_sizes(_placement_slot(layer, "_sizes", public))
            owner = _placement_slot(layer._polygon_array, "cell_trans_id", public)
        else:
            sizes = _ring_sizes(_placement_slot(layer, "_sizes"))
            first = _ring_starts(_placement_slot(layer, "_offsets"))
            owner = _placement_slot(layer._polygon_array, "cell_trans_id")
            x, y = _placement_slot(layer, "_x"), _placement_slot(layer, "_y")
    else:
        from davinci.layer import Layer
        rows = layer._reference_index() if isinstance(layer, Layer) else layer._index_ref
        picked = _p2_reference_rows(rows)
        if not isinstance(picked, _PinnedColumn) and picked.ndim <= 1:
            picked = _ring_pin(picked)
        first = _reference_column(_placement_slot(base, "offsets"), picked, True)
        sizes = _reference_column(_placement_slot(base, "sizes"), picked, True)
        x, y = _placement_slot(base, "x", public), _placement_slot(base, "y", public)
        owner = _reference_column(_placement_slot(base.polygon_array, "cell_trans_id"), picked, False)
    return x, y, first, sizes, owner

def placement_stored_rings(layer):
    """Export the stored addresses and row columns for a compatibility reader."""
    return tuple(np.asarray(_store_export(v)) for v in _stored_inputs(layer, True, True))

cdef _PinnedColumn _placement_cell_map(core):
    from davinci._core import _placement_cells, _placement_source
    source = _placement_source(core)
    if source is not None:
        return _placement_cells(source)
    return _ring_pin(_p7_i64(core.cell_trans_columns()["cell"]))

def placement_resolve(tree, core, columns, gap, limit):
    """Pass only native pins between the tree's frame selector and the batched merge."""
    from davinci._core import _placement_chosen_frames
    cdef _PinnedColumn mask = _placement_chosen_frames(tree, columns)
    cdef _PinnedColumn mapping = _placement_cell_map(core)
    cdef vector[TypedSpan] fields
    cdef _PinnedColumn pin
    for pin in columns:
        fields.push_back(pin.span)
    cdef vector[TypedSpan] merged = resolved_frames(fields, mask.span, mapping.span, gap, limit)
    if merged.empty():
        return columns
    return tuple(pinned_column_v1(None, merged[i]) for i in range(merged.size()))

def placement_resolved_export(tree, layer, x, y, first, sizes, owner, gap, limit):
    raw = (x, y, first, sizes, owner)
    if (_foreign_dimensions(raw) or _placement_dtype(y) != _placement_dtype(x)
            or _placement_dtype(owner) != np.uint32):
        # Foreign columns pass two different admissions: the tree coerces y and
        # uint32 owners; the merge checks the original widths and signed ids.
        from davinci._core import _placement_chosen_frames
        if _foreign_dimensions(raw):
            _refuse_schema(tree, raw, "own_frame_cells", None)
        normalized = _projection_pins(x, y, first, sizes, owner)
        mask = _placement_chosen_frames(tree, normalized)
        mapping = _placement_cell_map(layer._layout)
        original = _P7FrameInput(x, y, first, sizes, owner)
        return _foreign_frame_merge(original, mask, mapping, gap, limit, raw)
    columns = _projection_pins(x, y, first, sizes, owner)
    answer = placement_resolve(tree, layer._layout, columns, gap, limit)
    if answer is columns:
        return raw + (None,)
    return tuple(pin.export() for pin in answer)

cdef object _foreign_frame_merge(_P7FrameInput original, _PinnedColumn mask, _PinnedColumn cells,
                                 int64_t gap, int64_t limit, tuple raw):
    cdef CheckedView cc = placement_admit(mask.span), vv = placement_admit(cells.span)
    cdef P7FrameResult out = p7_c_resolve_frames(original.view, <const uint8_t*>cc.data, cc.length,
                                                   <const int64_t*>vv.data, vv.length, gap, limit)
    if not out.changed:
        return raw + (None,)
    return _p7_frame_result(out, original.view.wide, True)

def placement_project(layer, tree, bint route, with_source, own_frame, windows, bint native=False):
    from davinci._core import _placement_projection
    from davinci._runcontext import resolve_threads
    from davinci.placement import _BAND_GAP, _BAND_LIMIT, _memory_box_bytes
    inputs = _stored_inputs(layer, route)
    if own_frame:
        x, y, first, sizes, owner = inputs
        if _placement_dtype(first) != np.int64:
            first = np.asarray(_store_export(first), dtype=np.int64)
        if _placement_dtype(owner) != np.uint32:
            owner = np.asarray(_store_export(owner), dtype=np.uint32)
        inputs = x, y, first, sizes, owner
        del x, y, first, sizes, owner
    else:
        threads, budget = resolve_threads(), _memory_box_bytes()
    if _foreign_dimensions(inputs):
        if own_frame:
            _refuse_schema(tree, inputs, "own_frame_cells", None)
        _refuse_schema(tree, inputs, "project" if route else "expand", windows)
    columns = _projection_pins(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4])
    if own_frame and _placement_dtype(inputs[1]) != _placement_dtype(inputs[0]):
        from davinci._core import _placement_chosen_frames
        _placement_chosen_frames(tree, columns)
        raise ValueError("frame coordinate dimensions or widths differ")
    del inputs
    if own_frame:
        columns = placement_resolve(tree, layer._layout, columns, _BAND_GAP, _BAND_LIMIT)
        threads, budget = resolve_threads(), _memory_box_bytes()
    return _placement_projection(tree, columns, route, with_source, threads, windows, budget, native)
