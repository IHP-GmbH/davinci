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
"""Bindings for hierarchical merge and resolution commands."""


cdef tuple _frame_count_names = ("cells", "items", "passed", "formed", "lifted", "pairs_tested",
                                 "contacts", "shape_pairs", "roots", "candidates", "edge_pairs", "edge_visits")


cdef class _FrameResolver:
    def __cinit__(self):
        self.counts = {"cluster_pass": 0, "stats": {}}

    cdef tuple bent_result(self, CRingStream& out, vector[int64_t]& cells,
                           CBentMergeStats& stats, object source):
        # The GIL serializes publication with readers of the public counters.
        cdef FrameResolver previous = self.state
        self.state.record(stats)
        self.counts["cluster_pass"] += self.state.count(0) - previous.count(0)
        for i, name in enumerate(_frame_count_names):  # loop-ok: fixed statistics fields
            delta = self.state.count(i + 1) - previous.count(i + 1)
            self.counts["stats"][name] = self.counts["stats"].get(name, 0) + delta
        width = frame_width(source) if isinstance(source, _PinnedColumn) else source.dtype
        sizes, owners = _p5_take(out.sizes, True), _p5_take(cells, True)
        if width == np.int64:
            fmt = width.char.encode("ascii")
            return ((_formatted_column(None, take_result(out.x), fmt), _formatted_column(None, take_result(out.y), fmt),
                     sizes), owners)
        if width not in (np.int32, np.int64):
            return ((_p7_view(out.x).astype(width), _p7_view(out.y).astype(width), sizes), owners)
        return ((_p7_coordinates(out.x, False, True), _p7_coordinates(out.y, False, True), sizes), owners)


def frame_identity_cells(variants, plan):
    """Gather the owning cells only for rows stored in their identity frame."""
    cdef list keep = []
    cdef _HierColumn ids = _p7_admit(variants, _h_int64)
    cdef P8Column rows
    rows.type = I64
    rows.data, rows.size, rows.stride = ids.native.words(), ids.count, sizeof(int64_t)
    cdef P8Column cells = _p8_column(plan["cell_of"], keep)
    cdef shared_ptr[P8Buffer] out
    with nogil:
        out = p8_convert(cells, I64, rows, True)
    cdef P8Column identities = _p8_column(plan["ident"], keep)
    cdef cppbool identity
    with nogil:
        identity = FrameResolver.identity_cells(ids.native.words(), out.get()[0], identities)
    return _p8_view(out, True) if identity else None


cdef object _frame_arg(value):
    if isinstance(value, _ArrayBufferColumn) and (<_ArrayBufferColumn>value).header() is None:
        return _p8_view((<_ArrayBufferColumn>value).buffer, True)
    if isinstance(value, _RecordColumn):
        return (<_RecordColumn>value).export()
    cdef _PinnedColumn pin
    if isinstance(value, _PinnedColumn):
        pin = value
        header = pin._exported
        if header is not None and (header.shape != (pin.span.length(),)
                or header.dtype != _stream_dtypes[<int>pin.span.kind()]
                or header.strides[0] != pin._export_view.stride * <ptrdiff_t>pin.span.width()
                or header.flags.writeable != pin._export_view.writable):
            return _p2_current_column(pin)
    return value


def frame_width(value):
    """Return the coordinate dtype of a pinned or external column."""
    if isinstance(value, _PinnedColumn):
        return np.dtype(_column_format(value))
    return np.asarray(value).dtype


cdef object _frame_slot(instance, name):
    # Follow store promotion and caller overrides through the same public slot.
    descriptor = getattr(type(instance), name, None)
    cdef ReadColumnSlot slot
    cdef _PinnedColumn pin
    if not isinstance(descriptor, ReadColumnSlot):
        return getattr(instance, name)
    slot = descriptor
    try:
        value = slot.raw(instance)
    except AttributeError:
        return getattr(instance, name)
    if isinstance(value, _CoordinateOverride):
        return getattr(instance, name)
    if slot.follow_width and isinstance(value, _PinnedColumn):
        pin = value
        if pin._refresh is not None and instance.is_original:
            current = pin._refresh(pin)
            if current is not pin:
                slot.replace(instance, current)
                value = current
    return _frame_arg(value)


def frame_vertices(layer):
    """Admit stored row slots, honoring external row accessors and selections."""
    from davinci.layer import Layer

    if getattr(type(layer), "_host_row_vertices", None) is not Layer._host_row_vertices:
        return layer._host_row_vertices()
    layer._require_kind("polygon")
    base = layer._refbase()
    if base is not None:
        return facade_gather_rings(_frame_slot(base, "x"), _frame_slot(base, "y"), _frame_slot(base, "sizes"),
                                   _frame_slot(layer, "_index_ref"), _native=True)
    x, y = _frame_slot(layer, "_x"), _frame_slot(layer, "_y")
    sizes = facade_column(_frame_slot(layer, "_sizes"), "int64", _native=True)
    return x, y, sizes, _frame_slot(layer, "_offsets")


def frame_variants(layer):
    """Bind polygon attribution before reading its vertex stream."""
    from davinci.layer import Layer
    from davinci import flatness

    if not isinstance(layer, Layer) or layer._lay_type not in ("polygon", "polygon_ref"):
        return flatness.host_variant_per_row(layer)
    base = layer._refbase()
    array = layer._polygon_array if base is None else base.polygon_array
    if array is None:
        return None
    column = _frame_variant_slot(array)
    if column is None:
        return None
    rows = _frame_slot(layer, "_index_ref")
    return column if rows is None else p7_take(column, rows, _native=True)


cdef object _frame_variant_slot(array):
    from davinci.arrays.polygon import PolygonArray
    if type(array) is PolygonArray:
        return _frame_arg(array._buffer_cell_trans_id)
    return array.cell_trans_id


def frame_driver_rows(layer, codes, top):
    """Bind row coordinates after the identity and cell gathers succeed."""
    from davinci.layer import Layer
    from davinci import _cpphier_tables
    from davinci._cppcmds import CppCommandsMixin

    if not isinstance(layer, Layer):
        return _cpphier_tables.driver_rows(layer, "deep", codes, top)
    sizes_slot = type(layer).sizes
    ordinary = sizes_slot is Layer.sizes or (sizes_slot is CppCommandsMixin.sizes and not layer._cpp_hollow())
    if not ordinary or layer.is_ref or type(layer).x is not Layer.x or type(layer).y is not Layer.y:
        return _cpphier_tables.driver_rows(layer, "deep", codes, top)
    layer._require_kind("polygon")
    layer._refbase()
    sizes = frame_index_word(_frame_slot(layer, "_sizes"))
    variants = _frame_variant_slot(layer.polygon_array)
    flags = p7_take(codes[3], variants, _native=True)
    if not p7_all_equal(flags, 1):
        return None
    cells = p7_take(codes[0], variants, _native=True)
    return {"x": _frame_slot(layer, "_x"), "y": _frame_slot(layer, "_y"),
            "sizes": sizes, "cell": cells}


cdef P7Variants _frame_info(core) except *:
    from davinci._core import Layout as CoreLayout, _read_variant_inputs

    if type(core) is CoreLayout:
        fields, _ = _read_variant_inputs(core)
        columns = dict(zip(("cell", "angle", "mag", "mirror"), fields))
    else:
        columns = core.cell_trans_columns()
    cdef int64_t nc = int(core.cell_count)
    cdef _HierColumn c = _p7_admit(columns["cell"], _h_int64)
    cdef _HierColumn a = _hier_vector(columns["angle"], _h_real)
    cdef _HierColumn m = _hier_vector(columns["mag"], _h_real)
    cdef _HierColumn b = _p7_admit(columns["mirror"], _h_byte)
    if not (c.count == a.count == m.count == b.count) or nc < 0:
        raise ValueError("variant column counts differ")
    with nogil:
        return p7_c_variants(c.native.words(), <const double*>a.native.data, <const double*>m.native.data,
                             <const uint8_t*>b.native.data, c.count, nc)


def frame_codes(core):
    """Pin the cell, orientation, orthogonality and identity columns for the index."""
    cdef P7Variants out = _frame_info(core)
    return (_p7_view(out.cell, True), _p7_view(out.code, True),
            _p7_mask(out.ortho, True), _p7_mask(out.identity, True))


def frame_turns(core, bint owned):
    """Admit only exact unit quarter turns and export their original bytes."""
    cdef P7Variants out = _frame_info(core)
    if not FrameResolver.all_exact(out.exact):
        return None
    return _p7_result(take_result(out.quarter), owned), _p7_result(take_result(out.mirror), owned)


def frame_median_area(layer):
    """Use the stored starts, excluding the CSR sentinel, in the lower median."""
    x, y, sizes, offsets = frame_vertices(layer)
    first = frame_starts(offsets)
    cdef _HierColumn a = _p7_admit(x, _h_int64)
    cdef _HierColumn b = _p7_admit(y, _h_int64)
    cdef _HierColumn starts = _p7_admit(first, _h_int64)
    cdef _HierColumn counts = _p7_admit(sizes, _h_int64)
    if a.count != b.count or starts.count != counts.count:
        raise ValueError("ring column counts differ")
    cdef int64_t area
    with nogil:
        area = p7_c_median(a.native.words(), b.native.words(), a.count, starts.native.words(),
                           counts.native.words(), counts.count)
    return area


def frame_lift_sides(op, mine, theirs, plan, minimum):
    """Preserve count admission before either median and the ordered tie breaks."""
    mult = plan["_flat_multiplicity"]
    cdef int64_t left = p7_row_count(mult, mine[1]["cell"])
    cdef int64_t right = p7_row_count(mult, theirs[1]["cell"])
    if type(minimum) is int and -(1 << 63) <= minimum < (1 << 63):
        if not FrameResolver.enough_copies(left, right, minimum):
            return None
    elif int(left) + int(right) < minimum:
        return None
    if op == "and" and FrameResolver.other_first(frame_median_area(mine[0]), frame_median_area(theirs[0]),
                                                 left, right):
        return theirs[1], mine[1]
    return mine[1], theirs[1]


def frame_cell_metadata(ident, cell, sizes):
    """Gather identity variants and convert both polygon metadata fields to uint32."""
    cdef _HierColumn ids, rows
    ids, rows = _p7_inputs(ident, cell, _h_int64)
    cdef vector[uint32_t] out
    with nogil:
        out = FrameResolver.cell_variants(ids.native.words(), ids.count, rows.native.words(), rows.count)
    cdef _HierColumn counts
    cdef vector[uint32_t] lengths
    if isinstance(sizes, _PinnedColumn):
        counts = _p7_admit(sizes, _h_int64)
        with nogil:
            lengths = FrameResolver.unsigned_counts(counts.native.words(), counts.count)
        vertices = pinned_column_v1(None, take_result(lengths))
    else:
        vertices = sizes.astype(np.uint32)
    return pinned_column_v1(None, take_result(out)), vertices


def frame_starts(offsets):
    """Omit the terminal CSR offset while retaining the native owner and stride."""
    cdef _PinnedColumn pin
    if isinstance(offsets, _PinnedColumn):
        pin = offsets
        return pinned_column_v1(pin._owner, pin.span.prefix(pin.span.length() - (pin.span.length() != 0)))
    return offsets[:-1]


def frame_columns(layer):
    """Bind the five input fields in frame-column admission order."""
    from davinci import flatness

    x, y, sizes, offsets = frame_vertices(layer)
    variants = frame_variants(layer)
    if variants is None:
        variants = flatness._variant_per_row(layer)
    return x, y, frame_starts(offsets), sizes, np.asarray(None) if variants is None else variants


def frame_resolve_rows(layer, plan, pairs, threads, bint owned):
    """Submit one row resolve and apply its coordinate-width contract at publication."""
    first, second, lattice = pairs
    x, y, sizes, offsets = frame_vertices(layer)
    variant = _frame_variant_slot(layer.polygon_array)
    if not isinstance(variant, _PinnedColumn):
        variant = np.asarray(variant, dtype=np.int64)
    starts = frame_starts(offsets)
    rows = {"x": x, "y": y, "sizes": sizes, "starts": starts,
            "cell": p7_take(plan["cell_of"], variant, _native=True)}
    cdef int team = 0 if threads is None else int(threads)
    width = frame_width(x)
    if owned and width.itemsize not in (0, 4, 8):
        raise ValueError("resolve_rows: owned_width must be 0, 4 or 8")
    try:
        if owned or width in (np.int32, np.int64):
            fmt = width.char.encode("ascii") if width in (np.int32, np.int64) else None
            return _resolve_command(plan, rows, first, second, lattice, team, width.itemsize, not owned, fmt)
        ox, oy, sizes, frame, pid = _resolve_command(plan, rows, first, second, lattice, team, 0)
    except RuntimeError:
        return None
    # A foreign row provider can supply a coordinate dtype outside the layout widths.
    if len(ox):
        bounds = np.iinfo(width)
        if not p7_coordinates_fit(ox, oy, int(bounds.min), int(bounds.max)):
            return None
    return ox.astype(width), oy.astype(width), sizes, frame, pid


cdef dict _frame_retained_plan(dict answer, CRegularSelection& selection):
    # Retain the edge and orientation columns alongside the selected placements.
    answer["e_parent"], answer["e_child"] = _p2_pin64(selection.parent), _p2_pin64(selection.child)
    answer["vq"] = pinned_column_v1(None, take_result(selection.quarter))
    # These public fields have independent writable storage.
    cdef vector[uint8_t] mirrors = selection.mirrors
    answer["vm"] = pinned_column_v1(None, take_result(mirrors))
    answer["ct_mirror"] = _p7_mask(selection.mirrors, True)
    answer["ct_angle"] = pinned_column_v1(None, take_result(selection.angles))
    answer["ct_mag"] = pinned_column_v1(None, take_result(selection.magnifications))
    answer["_regular"] = bool(selection.regular)
    return answer


cdef class _FrameIndexColumns:
    # Publish the mutable dictionary on demand. Once exposed its contents
    # also govern later index construction, including replaced fields.

    def fields(self, bint owned):
        if self.published is not None:
            return self.published
        result = {"cell_count": self.cells}
        for i, name in enumerate(_frame_index_names):  # loop-ok: fixed hierarchy fields
            col = _formatted_column(None, self.pins[i], self.formats[i])
            result[name] = col if owned else col.export()
        if not owned:
            self.published = result
            self.pins.clear()
        return result


cdef tuple _frame_index_names = ("tops",) + _hier_fields
# The index's word fields went through ascontiguousarray(column, dtype=int64).
cdef bytes _frame_longlong = np.ascontiguousarray(np.empty(0, dtype="q"), dtype=np.int64).dtype.char.encode("ascii")


def frame_index_handle(dict fields):
    """Retain admitted hierarchy columns in the layout's shared index cache."""
    cdef _FrameIndexColumns handle = _FrameIndexColumns.__new__(_FrameIndexColumns)
    handle.cells = fields["cell_count"]
    handle.formats = tuple(_column_format(fields[key]) for key in _frame_index_names)
    for key in _frame_index_names:  # loop-ok: fixed hierarchy fields
        handle.pins.push_back((<_PinnedColumn?>fields[key]).span)
    return handle


def frame_index_word(source):
    """Admit an int64 placement field, borrowing an already contiguous pin."""
    cdef _PinnedColumn pin
    cdef CheckedView read
    cdef bytes fmt = _numpy_formats[<int>ColumnKind.Int64]
    if isinstance(source, _PinnedColumn):
        pin = source
        read = pin.span.view(pin.span.kind(), pin.span.width(), 0, pin.span.length())
        if read.kind == ColumnKind.Int64:
            if _column_format(pin) == b"q":
                fmt = _frame_longlong
            if read.length < 2 or read.stride == 1:
                return pin if _column_format(pin) == fmt else _formatted_column(pin._owner, pin.span, fmt)
    elif type(source) is np.ndarray and source.dtype.isnative and source.dtype.char == "q":
        fmt = _frame_longlong
    pin = p7_take(source, _native=True)
    return _formatted_column(None, pin.span, fmt)


def frame_top(hier):
    """Return the single indexed top, or the no-index sentinel."""
    if hier is None or len(hier["tops"]) != 1:
        return None
    tops = hier["tops"]
    if not isinstance(tops, _PinnedColumn):
        return int(tops[0])
    cdef _HierColumn col = _p7_admit(tops, _h_int64)
    return col.native.words()[0]
