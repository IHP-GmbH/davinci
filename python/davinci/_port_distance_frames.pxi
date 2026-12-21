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
"""Native frame sizing, retained placement plans and distance markers."""


cdef object _frame_dtype(value):
    if isinstance(value, _PinnedColumn):
        return np.dtype(_column_format(value))
    return value.dtype


cdef object _frame_result(const TypedSpan& span, bint native):
    # Native callers can also pass this handle to older buffer consumers.
    if native:
        return _p3_handle(span, numpy_dtype=True)
    return numpy_column_v1(None, span).export()


cdef object _frame_coordinate_width(object source, object dtype):
    cdef const int64_t[::1] values
    cdef const int64_t* data = NULL
    cdef int32_t[::1] target
    cdef int32_t* dest = NULL
    cdef size_t count, length
    cdef _PinnedColumn pin
    cdef CheckedView checked
    cdef vector[int32_t] narrow
    if isinstance(source, _PinnedColumn):
        pin = source
        if _frame_dtype(source) == dtype:
            checked = pin.span.view(pin.span.kind(), pin.span.width(), 0, pin.span.length())
            return source
        if dtype == np.int32:
            checked = pin.span.view(ColumnKind.Int64, 8, 0, pin.span.length())
            if checked.length > 1 and checked.stride != 1:
                raise ValueError("ndarray is not C-contiguous")
            with nogil:
                narrow.resize(checked.length)
                frame_copy_width(<const int64_t*>checked.data, checked.length,
                                 narrow.data(), narrow.size())
            return _frame_result(take_result(narrow), True)
        source = pin.export()
    if source.dtype == dtype:
        return source
    values = source
    out = np.empty(len(source), dtype=dtype)
    target = out
    count, length = values.shape[0], target.shape[0]
    if count:
        data = &values[0]
    if length:
        dest = &target[0]
    with nogil:
        frame_copy_width(data, count, dest, length)
    return out


cdef object _frame_coordinate(vector[int64_t]& words, dtype, bint native):
    cdef cppbool fits = False
    cdef TypedSpan span
    if dtype == np.int64:
        return _frame_result(take_result(words), native)
    if dtype != np.int32:
        # The public exporter supplies the typed-buffer error for other dtypes.
        return _frame_coordinate_width(_p7_view(words), dtype)
    with nogil:
        span = narrow_coordinates(words, fits)
    if not fits:
        raise OverflowError("frame sizing: coordinate exceeds run width")
    return _frame_result(span, native)


def frame_run_width(stream, dtype, *, bint _from_region=False):
    """Restore the run width at a native sizing handoff.

    Parameters
    ----------
    stream : tuple
        Int64 x/y and sizes returned by the flat kernel.
    dtype : numpy.dtype
        Original int32 or int64 coordinate width.

    Returns
    -------
    tuple
        Checked coordinates at the run width and unchanged sizes.
    """
    cdef CRingStream rings
    if _from_region:
        if type(stream) is Region:
            rings_from_polygon_set((<Region>stream)._impl.get()[0], rings)
            width = np.dtype(dtype)
            return (_frame_coordinate(rings.x, width, True), _frame_coordinate(rings.y, width, True),
                    _frame_result(take_result(rings.sizes), True))
        stream = stream.rings()
    return (_frame_coordinate_width(stream[0], dtype),
            _frame_coordinate_width(stream[1], dtype), stream[2])


def sized_frame_patch(uint32_t layer_key, x, y, sizes, int64_t dx, int64_t dy,
                      int mode, uint32_t top_variant, *, bint _native=False):
    """Size a locally projected patch with the existing flat kernel.

    Parameters
    ----------
    layer_key, x, y, sizes, dx, dy, mode
        Region.from_rings / Region.sized arguments, at the source width.
    top_variant : int
        Identity variant of the top, for every generated output ring.

    Returns
    -------
    tuple
        (x, y, sizes) and uint32 attribution. Geometry work is C++;
        conversion to the original coordinate width happens only here.
    """
    cdef Region region = Region.from_rings(layer_key, x, y, sizes)
    cdef CPolygonSet* polygons = region._impl.get()
    cdef CRingStream rings
    cdef vector[uint32_t] owners
    cdef int refusal
    with nogil:
        refusal = frame_size_patch(polygons[0], dx, dy, mode, top_variant, rings, owners)
    if refusal:
        raise NotImplementedError(f"local frame sizing: flat kernel refusal {refusal}")
    width = _frame_dtype(x)
    return ((_frame_coordinate(rings.x, width, _native), _frame_coordinate(rings.y, width, _native),
             _frame_result(take_result(rings.sizes), _native)), _frame_result(take_result(owners), _native))


cdef CResolvePlan64 _frame_plan(dict plan, list keep, int64_t* dummy) except *:
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, dummy)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, dummy)
    p.e_child = _i64_ptr(plan["e_child"], keep, dummy)
    p.n_edges = len(plan["e_parent"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, dummy)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, dummy)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, dummy)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, dummy)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, dummy)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, dummy)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, dummy)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, dummy)
    p.a_x = _i64_ptr(plan["a_x"], keep, dummy)
    p.a_y = _i64_ptr(plan["a_y"], keep, dummy)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, dummy)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, dummy)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, dummy)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, dummy)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, dummy)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, dummy)
    return p


cdef const double* _frame_real_data(_HierColumn column) except? NULL:
    # Taking the first element of an empty typed view raises at dispatch.
    if not column.rows:
        raise IndexError("Out of bounds on buffer access (axis 0)")
    return <const double*>column.native.data


def regular_frame_operand(dict plan, x, y, starts, sizes, owner, int64_t halo, *, bint _native=False):
    """Resolve the safe sizing remainder after pruning empty bent branches.

    Parameters
    ----------
    plan : dict
        Host placement plan; engine columns only cross this interface.
    x, y, starts, sizes, owner
        Contiguous source-row columns, with variant attribution.
    halo : int
        Sizing interaction halo in database units.

    Returns
    -------
    tuple
        Native resolved x, y, sizes and frames, at the original width.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p = _frame_plan(plan, keep, &d64)
    cdef CResolveRows64 rows
    rows.n = len(sizes)
    rows.x = _i64_ptr(x, keep, &d64)
    rows.y = _i64_ptr(y, keep, &d64)
    rows.starts = _i64_ptr(starts, keep, &d64)
    rows.sizes = _i64_ptr(sizes, keep, &d64)
    cdef const int64_t* owners = _i64_ptr(owner, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef _HierColumn angles = _hier_vector(plan["ct_angle"], _h_real)
    cdef _HierColumn magnifications = _hier_vector(plan["ct_mag"], _h_real)
    cdef CResolveAnswer64 out
    cdef int64_t variants = angles.rows
    cdef uint64_t vertices = len(x)
    if len(y) != vertices or len(owner) != rows.n or len(starts) != rows.n:
        raise ValueError("regular sizing: unequal column lengths")
    if len(plan["cell_of"]) != variants or magnifications.rows != variants or len(plan["ct_mirror"]) != variants:
        raise ValueError("regular sizing: unequal variant column lengths")
    cdef const double* ap = _frame_real_data(angles)
    cdef const double* mp = _frame_real_data(magnifications)
    with nogil:
        c_regular_frames(p, rows, vertices, owners, cells, variants,
                          ap, mp, mirrors, halo, 1, out)
    width = _frame_dtype(x)
    return (_frame_coordinate(out.x, width, _native), _frame_coordinate(out.y, width, _native),
            _frame_result(take_result(out.sizes), _native), _frame_result(take_result(out.frame), _native))


def retained_plan(dict plan, first, second=None, *, bint _native=False):
    """Pruned plan columns and regularity, decided in C++ before indexing.

    Parameters
    ----------
    plan : dict
        Checked host placement columns.
    first, second : array
        Variant attribution of the two operands; second may be absent.

    Returns
    -------
    dict
        Host plan with only retained placements and a regularity scalar.
    """
    cdef CRegularSelection selected
    _retained_selection(plan, first, second, &selected)
    answer = dict(plan)
    for key in ("s_parent", "s_ref_cell", "s_ref_ct", "s_parent_ct", "s_dx", "s_dy"):
        answer[key] = _retained_column(plan[key], selected.singles, _native)
    for key in ("a_parent", "a_ref_cell", "a_ref_ct", "a_parent_ct", "a_x", "a_y",
                "a_cols", "a_rows", "a_csx", "a_csy", "a_rsx", "a_rsy"):
        answer[key] = _retained_column(plan[key], selected.arrays, _native)
    if _native:
        return _frame_retained_plan(answer, selected)
    answer["e_parent"], answer["e_child"] = _p2_pin64(selected.parent).export(), _p2_pin64(selected.child).export()
    answer["vq"] = _p7_result(take_result(selected.quarter), False)
    # vm and ct_mirror are independently writable public columns.
    answer["vm"] = _copy8(selected.mirrors)
    answer["ct_angle"] = _p7_result(take_result(selected.angles), False)
    answer["ct_mag"] = _p7_result(take_result(selected.magnifications), False)
    answer["ct_mirror"] = _p7_mask(selected.mirrors)
    answer["_regular"] = bool(selected.regular)
    return answer


def retained_plan_regular(dict plan, first, second=None):
    """``retained_plan(plan, first, second)["_regular"]``: the same checks, no retained columns gathered.

    Returns
    -------
    bool
        Whether the placements the operands reach are regular.
    """
    cdef CRegularSelection selected
    _retained_selection(plan, first, second, &selected)
    return bool(selected.regular)


cdef int _retained_selection(dict plan, first, second, CRegularSelection* selected) except -1:
    """Check a plan and the operands' variant attribution, then select the retained placements."""
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p = _frame_plan(plan, keep, &d64)
    cdef int64_t na = len(first), nb = 0 if second is None else len(second)
    cdef const int64_t* a = _i64_ptr(first, keep, &d64)
    cdef const int64_t* b = <const int64_t*>&d64 if second is None else _i64_ptr(second, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef _HierColumn angles = _hier_vector(plan["ct_angle"], _h_real)
    cdef _HierColumn mags = _hier_vector(plan["ct_mag"], _h_real)
    cdef int64_t variants = len(plan["cell_of"])
    if angles.rows != variants or mags.rows != variants or len(plan["ct_mirror"]) != variants:
        raise ValueError("retained plan: unequal variant column lengths")
    cdef const double* ap = _frame_real_data(angles)
    cdef const double* mp = _frame_real_data(mags)
    with nogil:
        selected[0] = c_retained_regular(p, a, na, b, nb, cells, variants,
                                         ap, mp, mirrors)
    return 0


cdef object _copy8(const vector[uint8_t]& values):
    out = np.empty(values.size(), np.uint8)
    cdef uint8_t[::1] target = out
    if values.size():
        with nogil:
            frame_export_field(values, &target[0])
    return out


cdef CFrameCheckRows _frame_check_rows(object columns, list keep, int64_t* dummy) except *:
    x, y, starts, sizes, owners = columns
    cdef const int64_t* px = _i64_ptr(x, keep, dummy)
    cdef const int64_t* py = _i64_ptr(y, keep, dummy)
    cdef const int64_t* pst = _i64_ptr(starts, keep, dummy)
    cdef const int64_t* psz = _i64_ptr(sizes, keep, dummy)
    cdef const int64_t* po = _i64_ptr(owners, keep, dummy)
    cdef int64_t rows = len(sizes), vertices = len(x)
    if len(y) != vertices or len(starts) != rows or len(owners) != rows:
        raise ValueError("regular check: unequal column lengths")
    return frame_row_view(px, py, pst, psz, po, rows, vertices)


cdef object _frame_pairs_result(vector[int64_t]& words, dtype, bint symmetric, bint native):
    cdef bint wide = dtype == np.int64
    export_dtype = None
    if not wide and dtype != np.int32:
        # Validate the foreign dtype with the public buffer before narrowing.
        export_dtype = _frame_coordinate_width(np.empty(0, np.int64), dtype).dtype
        wide = export_dtype == np.int64
        native = False
    cdef CP4PairColumns result
    cdef vector[uint8_t] flags
    with nogil:
        frame_pair_columns(words, wide, result)
        if native:
            flags.assign(words.size() // 8, <uint8_t>symmetric)
    if native:
        return _p4_adopt_pairs(result, flags, wide)
    matrix = _owned_columns(result.release(), result.rows(), wide)
    return matrix if export_dtype is None else matrix.view(export_dtype)


def regular_distance(dict plan, first, second, options, uint32_t key, int64_t halo, *, bint _native=False):
    """Measure regular rows per resolving frame with the C++ flat kernel.

    Parameters
    ----------
    plan, first, second, options, key, halo
        Pruned host plan, source columns, parsed options, key and safe reach.

    Returns
    -------
    numpy.ndarray
        Eight marker columns, expanded without an image table and deduped.
    """
    from davinci.placement import _memory_box_bytes

    cdef uint64_t budget = _memory_box_bytes()
    incoming = 32 * len(first[0]) + 64 * len(first[3])
    if second is not None:
        incoming += 32 * len(second[0]) + 64 * len(second[3])
    if incoming > budget:
        raise MemoryError("regular check: source columns exceed projection budget")
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p = _frame_plan(plan, keep, &d64)
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    cdef CFrameCheckRows a = _frame_check_rows(first, keep, &d64)
    cdef CFrameCheckRows b
    if second is not None:
        b = _frame_check_rows(second, keep, &d64)
    elif type(first) not in (tuple, list) or any(
            not isinstance(c, _PinnedColumn) and (type(c) is not np.ndarray or not c.flags.writeable) for c in first):
        # Slicing a foreign argument can itself raise before option parsing.
        empty = tuple(() if isinstance(c, _PinnedColumn) else c[:0] for c in first)
        b = _frame_check_rows(empty, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef _HierColumn angles = _hier_vector(plan["ct_angle"], _h_real)
    cdef _HierColumn mags = _hier_vector(plan["ct_mag"], _h_real)
    cdef int64_t variants = len(plan["cell_of"])
    cdef CCheckOptions opts
    opts.subject_faces = <CFacingSide><int>_FACING[options.subject_faces]
    opts.partner_faces = <CFacingSide><int>_FACING[options.partner_faces]
    opts.pool = _POOLS[options.pool]
    opts.rule_dbu = options.d
    opts.one_dbu = 1.0
    opts.different_polygons = options.different_polygons
    opts.metric = <CMetric><int>_METRICS[options.metric]
    opts.angle_limit_deg = options.angle
    opts.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[options.zero_distance]
    opts.min_proj_dbu, opts.max_proj_dbu = options.min_projection, options.max_projection
    opts.with_shielding, opts.whole_edges = options.shielded, options.whole_edges
    opts.return_source_ids, opts.different_properties = False, False
    opts.net_match = <CNetMatch><int>_NET_MATCH["any"]
    opts.threads, opts.debug = 1, False
    cdef bint symmetric = options.symmetric
    cdef vector[int64_t] got
    cdef const double* ap = _frame_real_data(angles)
    cdef const double* mp = _frame_real_data(mags)
    with nogil:
        got = c_regular_check(p, a, b, cells, variants, ap, mp, mirrors,
                              key, halo, opts, symmetric, budget)
    return _frame_pairs_result(got, _frame_dtype(first[0]), symmetric, _native)


cdef class _FramePairInput:
    cdef void finish(self) except *:
        cdef const int64_t[:, ::1] matrix
        if self.legacy is not None:
            matrix = self.legacy
            self.view = packed_pair_view(&matrix[0, 0] if matrix.shape[1] else NULL, matrix.shape[1])


cdef object _frame_pair_owner(array):
    if type(array) is _storage_table_types[2]:
        return array._native_pairs
    return array if type(array) is PairRows else None


cdef object _frame_endpoint(array, name):
    if type(array) is _storage_table_types[2]:
        value = _placement_slot(array, name)
    else:
        value = getattr(array, name)
    return value if isinstance(value, _PinnedColumn) else np.asarray(value)


cdef object _frame_pair_count(array):
    owner = _frame_pair_owner(array)
    if owner is not None:
        return owner.size
    if type(array) is _storage_table_types[2]:
        return len(_frame_endpoint(array, "a_x1"))
    return len(array.a_x1)


cdef _FramePairInput _frame_pair_input(array, owner, bint snapshot):
    cdef _FramePairInput result = _FramePairInput.__new__(_FramePairInput)
    if type(owner) is PairRows:
        result.owner = owner
        result.view = (<PairRows>owner)._coords.view()
        if snapshot:
            with nogil:
                result.snapshot = result.view.packed()
            result.view = packed_pair_view(result.snapshot.data(), (<PairRows>owner).size)
        return result
    fields = [_frame_endpoint(array, name) for name in _PAIR_NAMES]
    rows = len(fields[0]) if isinstance(fields[0], _PinnedColumn) or fields[0].ndim else -1
    cdef size_t c
    cdef _HierColumn col
    cdef bint narrow
    if any(not isinstance(v, _PinnedColumn) and (v.ndim != 1 or v.dtype.kind not in "iu")
           or len(v) != rows for v in fields):
        # NumPy defines ragged shape, object conversion and rank diagnostics.
        # Conversion of the second operand precedes the first rank check.
        result.legacy = np.ascontiguousarray(
            [v.export() if isinstance(v, _PinnedColumn) else v for v in fields], dtype=np.int64)
        return result
    result.admissions = []
    for c in range(8):  # loop-ok: eight endpoint columns
        narrow = _frame_dtype(fields[c]) == np.int32
        col = _hier_vector(fields[c], _h_exact if narrow else _h_int64)
        result.admissions.append(col)
        if narrow:
            result.view.columns[c] = CP4Coord(<const int32_t*>col.native.data, col.count)
        else:
            result.view.columns[c] = CP4Coord(col.native.words(), col.count)
    if snapshot:
        with nogil:
            result.snapshot = result.view.packed()
        result.view = packed_pair_view(result.snapshot.data(), rows)
        result.admissions = None
    return result


def join_check_pairs(first, second, bint symmetric, *, bint _native=False):
    """Join local and deep answers in C++, removing coincident markers.

    Parameters
    ----------
    first, second : EdgePairArray
        Route answers whose endpoint columns may be host or device tensors.
    symmetric : bool
        Whether exchanging the two edges preserves a marker.

    Returns
    -------
    numpy.ndarray
        Eight deduplicated coordinate columns at the source width.
    """
    from davinci.placement import _memory_box_bytes

    cdef uint64_t budget = _memory_box_bytes()
    if (_frame_pair_count(first) + _frame_pair_count(second)) * 128 > budget:
        raise MemoryError("check join: input copies exceed projection budget")
    left = _frame_pair_owner(first)
    cdef _FramePairInput a = _frame_pair_input(first, left, type(second) not in (_storage_table_types[2], PairRows))
    cdef _FramePairInput b = _frame_pair_input(second, _frame_pair_owner(second), False)
    a.finish()
    b.finish()
    cdef vector[int64_t] out
    with nogil:
        out = frame_join_views(a.view, b.view, symmetric, budget)
    left = _frame_pair_owner(first)
    dtype = left.dtype if left is not None else _frame_dtype(_frame_endpoint(first, "a_x1"))
    return _frame_pairs_result(out, dtype, symmetric, _native)


def retained_halo(dict plan, x, y, starts, sizes, owner, int64_t halo, bint exact, *, bint _native=False):
    """The halo columns for a C++-pruned regular operand plan.

    Parameters
    ----------
    plan, x, y, starts, sizes, owner, halo, exact
        Checked plan, contiguous attributed rows, reach and contact mode.

    Returns
    -------
    tuple
        First/second stored row pairs and lattice (row, row, cell) columns.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p = _frame_plan(plan, keep, &d64)
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    cdef CFrameCheckRows rows = _frame_check_rows((x, y, starts, sizes, owner), keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef int64_t variants = len(plan["cell_of"])
    cdef vector[int64_t] first, second, lattice
    with nogil:
        c_retained_halo(p, rows, cells, variants, halo, exact, first, second, lattice)
    table = _frame_result(take_result(lattice), _native)
    return (_frame_result(take_result(first), _native), _frame_result(take_result(second), _native),
            table if _native else table.reshape(-1, 3))


cdef object _retained_column(object source, const vector[int64_t]& ids, bint native):
    cdef _HierColumn col = _hier_column(source, _h_int64)
    col.check(True)
    dtype = _frame_dtype(source)
    # Unusual public dtypes still use their own NumPy export cast after gathering.
    kind = _column_kinds.get(dtype.name) if isinstance(dtype, np.dtype) and dtype.isnative else None
    cdef ColumnKind target = ColumnKind.Int64 if kind is None else <ColumnKind><int>kind
    cdef TypedSpan result
    with nogil:
        result = frame_retained_field(col.native.words(), col.count, ids, target)
    if kind is None:
        return numpy_column_v1(None, result).export().astype(dtype, copy=False)
    fmt = _gather_dtype(dtype).char.encode("ascii")
    return _p3_handle(result, False, fmt) if native else _formatted_column(None, result, fmt).export()


cdef object _copy_double(const vector[double]& values):
    # These callers retain the source vector. Export one independent public array.
    out = np.empty(values.size(), np.float64)
    cdef double[::1] target = out
    if values.size():
        with nogil:
            frame_export_field(values, &target[0])
    return out
