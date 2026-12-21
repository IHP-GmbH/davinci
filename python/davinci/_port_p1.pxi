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
# Whole-column shape and edge generators.


def _p1_field(table, str name):
    """Pass a generated column directly from its table to another command."""
    field = _array_raw(table, name)
    if isinstance(field, _P3Column):
        return _slot_argument(field)
    return _store_export(field)


cdef object _p1_result(const TypedSpan& span, bint native):
    if native:
        return _p3_handle(span)
    return pinned_column_v1(None, span).export()


cdef object _p1_column(vector[int64_t]& values, int width, bint native=False):
    cdef TypedSpan span
    with nogil:
        span = p1_result_column(values, width)
    return _p1_result(span, native)


cdef _StreamInput _p1_integer_input(values):
    """Admit a single integer argument, preserving empty and foreign array conversions."""
    cdef _StreamInput source
    values = _p2_current_column(values)
    if isinstance(values, _PinnedColumn):
        source = _stream_input("column", values, False)
        if source.column.count and source.dtype.kind not in "biu":
            raise TypeError("native columns must hold integers")
        source.column.is_unsigned = source.dtype.kind in "bu"
        return source
    if hasattr(values, "shape") and len(values.shape) == 1 and values.shape[0] == 0:
        return None
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    column = np.asarray(values)
    if column.ndim != 1:
        raise ValueError("native columns must be one-dimensional")
    if not column.size:
        return None
    if column.dtype == np.bool_:
        column = column.view(np.uint8)
    if column.dtype.kind not in "iu" or not column.dtype.isnative:
        raise TypeError("native columns must hold integers")
    source = _StreamInput.__new__(_StreamInput)
    source.raw = column
    source.bind_array()
    return source


cdef void _p1_load(vector[int64_t]& out, values) except *:
    cdef _StreamInput source = _p1_integer_input(values)
    if source is None:
        out.clear()
    else:
        with nogil:
            stream_fill64(out, source.column)


cdef class _P1Inputs:
    pass


cdef _P1Inputs _p1_input(columns):
    cdef _P1Inputs data = _P1Inputs.__new__(_P1Inputs)
    cdef size_t k, n = len(columns)
    cdef _StreamInput source
    cdef const CheckedView* pin
    data.table.resize(n)
    for k in range(n):  # loop-ok: one admission per argument field
        if columns[k] is None:
            data.table.zeros(k)
            continue
        source = _p1_integer_input(columns[k])
        if source is not None:
            pin = NULL
            if source.token is not None:
                pin = &source.pin
            with nogil:
                data.table.set(k, source.column, pin)
    return data


cdef vector[double] _p1_doubles(values):
    """Snapshot one strided float column before parsing the next argument."""
    cdef vector[double] out
    cdef _HierColumn pin
    cdef const double[:] column
    cdef size_t n
    values = _p2_current_column(values)
    if isinstance(values, _PinnedColumn):
        pin = _hier_vector(values, _h_real)
        if pin.count:
            with nogil:
                out.assign(<const double*>pin.native.data, <const double*>pin.native.data + pin.count)
    else:
        column = np.asarray(values, dtype=np.float64)
        n = column.shape[0]
        if n:
            with nogil:
                copy_strided(&column[0], column.strides[0], n, out)
    return out


cdef vector[double] _p1_parameters(values):
    # Preserve the public sequence's scalar conversion protocol for parameters.
    if isinstance(values, _PinnedColumn) or (type(values) is np.ndarray and values.ndim == 1
                                              and values.dtype.kind in "biuf"):
        return _p1_doubles(values)
    cdef vector[double] result = values
    return result


def port_p1_variant_matrix(columns):
    """Classify variants and return the placement reader's exact matrix entries."""
    cdef vector[double] angles = _p1_doubles(columns["angle"])
    cdef vector[double] mags = _p1_doubles(columns["mag"])
    cdef vector[int64_t] mirrors
    _p1_load(mirrors, columns["mirror"])
    cdef P1VariantSelection out
    with nogil:
        out = p1_variant_selection(angles, mags, mirrors)
    result = {"a": _p1_result(take_result(out.a), False), "b": _p1_result(take_result(out.b), False),
              "c": _p1_result(take_result(out.c), False), "d": _p1_result(take_result(out.d), False),
              "nvid": _p1_result(take_result(out.nonorthogonal), False),
              "ortho": _p1_result(take_mask(out.orthogonal), False),
              "q": _p1_result(take_result(out.quarter), False)}
    mirror = columns["mirror"]
    result["m"] = np.ascontiguousarray(mirror.export() if isinstance(mirror, _PinnedColumn) else mirror)
    return result


cdef tuple _p1_output(vector[vector[int64_t]]& data, int width, int kind, bint native=False):
    cdef vector[TypedSpan] fields
    with nogil:
        fields = p1_result_columns(data, width, kind)
    return tuple(_p1_result(fields[k], native) for k in range(fields.size()))


cdef bint _p1_dots(args, const vector[int64_t]& words) except *:
    if isinstance(args, _PinnedColumn):
        return words.size() > 9 and words[9] != 0
    return len(args) > 9 and args[9]


def port_p1_rings(columns, int op=0, args=(), values=(), int width=64, *, bint _native=False):
    """Execute a whole-ring generator with the interpreter lock released."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef vector[double] v = _p1_parameters(values)
    with nogil:
        out=p1_rings(data.table,op,a,v)
    return _p1_output(out,width,1 if op in (7, 9) or (op == 1 and _p1_dots(args, a)) else 0, _native)


def port_p1_extend_counts(bint reset=False):
    """Edges ``extended`` took with an exact integer length and with the exact search, since the last reset."""
    return {"exact": p1_extend_edge_count(True, reset), "searched": p1_extend_edge_count(False, reset)}


def port_p1_edges(columns, int op=0, args=(), values=(), int width=64, *, bint _native=False):
    """Execute a whole-edge generator with the interpreter lock released."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef vector[double] v = _p1_parameters(values)
    with nogil:
        out=p1_edges(data.table,op,a,v)
    return _p1_output(out,width,0 if op == 2 or (op == 1 and not _p1_dots(args, a)) else 1, _native)


def port_p1_pairs(columns, rows=None, int side=0, int width=64, *, bint _native=False):
    """Split symmetric pair sides and preserve their original row provenance."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] a
    if rows is not None:
        _p1_load(a,rows)
        side += 2
    with nogil:
        out=p1_pairs(data.table.columns(),a,side)
    return _p1_output(out,width,1, _native)


def port_p1_gather(columns, rows, int width=64, *, bint _native=False):
    """Gather ring rows without Python vertex work."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] a
    _p1_load(a,rows)
    with nogil:
        out=p1_gather(data.table.columns(),a)
    return _p1_output(out,width,0, _native)


def port_p1_metadata(sizes, *, bint _native=False):
    """Build offsets, variant ids and vertex counts in C++."""
    cdef vector[int64_t] a
    _p1_load(a,sizes)
    cdef vector[vector[int64_t]] out
    with nogil:
        out=p1_metadata(a)
    return _p1_column(out[0],64,_native), _p1_column(out[1],33,_native), _p1_column(out[2],33,_native)


def port_p1_hulls(Region region):
    """Read outer boundaries directly from the native polygon set."""
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_hulls(deref(region._impl))
    return Region.wrap(move(out),region.layer_key)


def port_p1_region(uint32_t key, columns, bint merge=True, bint spans=False, bint clockwise=False):
    """Build a native region without NumPy geometry validation or computation."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out = p1_region(key, data.table.columns(), merge, spans, clockwise)
    return Region.wrap(move(out), key)


def port_p1_vertices(columns):
    """Export one native ring as a writable (vertex, coordinate) array."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef bint narrow = _p3_original_dtype(_p2_current_column(columns[0])).itemsize == 4
    cdef TypedSpan out
    with nogil:
        out = p1_vertices(data.table.columns(), narrow)
    return _p1_result(out, False).reshape(-1, 2)


def port_p1_curved(Region region, int op, args):
    """Smooth or round native contours and perform the signed union in C++."""
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_curved(deref(region._impl),region.layer_key,op,a)
    return Region.wrap(move(out),region.layer_key)


def port_p1_curve_columns(uint32_t key, columns, int op, args):
    """Preserve isolated contour starts before the native curve operation."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_curved_columns(key,data.table.columns(),op,a)
    return Region.wrap(move(out),key)


def port_p1_store_pairs(columns, int width=64, *, bint _native=False):
    """Own the eight endpoint columns and optional symmetric flags in native buffers."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    with nogil:
        out = p1_stored_columns(data.table, True)
    return tuple(_p1_column(out[k], width if k < 8 else 8, _native) for k in range(9))


def port_p1_select(columns, rows, int width=64, int kind=2, *, bint _native=False):
    """Gather table rows in native code, retaining their order and duplicates."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] a
    _p1_load(a,rows)
    with nogil:
        out=p1_select(data.table.columns(),a)
    return _p1_output(out,width,kind,_native)


def port_p1_parity(dict hierarchy, cells):
    """Propagate mirror classes through native placements, without expanding arrays."""
    cdef list keep=[]
    cdef CHierarchyView h=_hierarchy_view(hierarchy,keep)
    cdef vector[int64_t] c, out
    _p1_load(c,cells)
    with nogil:
        out=p1_parity(h,c)
    return _p1_column(out,64)


def port_p1_store_columns(columns, int width=64, *, bint _native=False):
    """Own supplied metadata columns in native buffers without array computation."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    with nogil:
        out = p1_stored_columns(data.table, False)
    return _p1_output(out, width, 2, _native)


cdef _HierColumn _p1_real(values):
    values = _p2_current_column(values)
    if not isinstance(values, _PinnedColumn):
        if type(values) is not np.ndarray or values.dtype.kind not in "biuf" or values.ndim != 1:
            values = np.asarray(values, dtype=np.float64)
            if values.ndim != 1:
                raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {values.ndim})")
    return _hier_vector(values, _h_real)


cdef inline P1RealSpan _p1_real_span(_HierColumn col) noexcept nogil:
    return P1RealSpan(<const double*>col.native.data, col.count)


def port_p1_regular(angles, magnifications):
    """Classify whole variant columns in native code."""
    cdef _HierColumn a = _p1_real(angles)
    cdef vector[double] snapshot
    cdef P1RealSpan av = _p1_real_span(a)
    if (a.borrowed and a.count and not isinstance(magnifications, _PinnedColumn) and
            (type(magnifications) is not np.ndarray or magnifications.dtype.kind not in "biuf")):
        # The second converter can mutate the first public argument.
        snapshot.assign(<const double*>a.native.data, <const double*>a.native.data + a.count)
        av = P1RealSpan(snapshot.data(), snapshot.size())
    cdef _HierColumn m = _p1_real(magnifications)
    cdef cppbool out
    with nogil:
        out = p1_regular(av, _p1_real_span(m))
    return bool(out)


cdef class _P1RingInput:
    pass


cdef void _p1_ring_span(CRingSpan& span, rings, list held) except *:
    """Admit coordinates before sizes, retaining the coordinate buffers for the join."""
    x, y, sizes = rings
    cdef _P1RingInput owner = _P1RingInput.__new__(_P1RingInput)
    owner.x = _stream_input("x", _p2_current_column(x), True, True)
    owner.y = _stream_input("y", _p2_current_column(y), True, True)
    cdef _StreamInput xx = owner.x, yy = owner.y
    cdef int64_t nx = xx.column.count if xx.raw is None else xx.raw.shape[0]
    cdef int64_t ny = yy.column.count if yy.raw is None else yy.raw.shape[0]
    xd = xx.dtype if xx.raw is None else xx.raw.dtype
    yd = yy.dtype if yy.raw is None else yy.raw.dtype
    if nx != ny or (nx and xd != yd):
        raise ValueError("isolated frames: x and y must share one length and width")
    cdef bint narrow = nx and xd == np.int32
    dtype = np.int32 if narrow else np.int64
    cdef _StreamInput coord
    cdef bint first
    for coord, first in ((xx, True), (yy, False)):  # loop-ok: the two coordinate arguments
        coord.bind_array()
        if coord.retyped:
            raise TypeError("coordinates must hold integers")
        coord.empty_cast(dtype)
        with nogil:
            owner.storage.coordinate(coord.column, first, narrow)
    cdef _StreamInput counts = _stream_input("sizes", _p2_current_column(sizes))
    counts.empty_cast(np.int64)
    with nogil:
        span = owner.storage.finish(counts.column)
    held.append(owner)


def port_p1_unmagnified(magnifications):
    """Whether every variant has unit magnification."""
    cdef _HierColumn m = _p1_real(magnifications)
    cdef cppbool out
    with nogil:
        out = p1_unmagnified(_p1_real_span(m))
    return bool(out)


def port_p1_quarter_turns(angles):
    """Whether every variant turns by a multiple of 90 degrees."""
    cdef _HierColumn a = _p1_real(angles)
    cdef cppbool out
    with nogil:
        out = p1_quarter_turns(_p1_real_span(a))
    return bool(out)


cdef inline P1WordSpan _p1_word_span(_HierColumn col) noexcept nogil:
    return P1WordSpan(col.native.words(), col.count)


def port_p1_any_mirrored(mirrors):
    """Whether any int64-converted mirror flag is set."""
    cdef _HierColumn m = _hier_column(_p2_current_column(mirrors), _h_int64)
    if m.ndim != 1:
        raise ValueError("native columns must be one-dimensional")
    cdef cppbool out
    with nogil:
        out = p1_any_mirrored(_p1_word_span(m))
    return bool(out)


def port_p1_simple_rings(rings):
    """Whether every ring of ``(x, y, sizes)`` has three vertices or more and repeats none (``simple_rings``)."""
    cdef _P1Inputs data = _p1_input(rings)
    cdef cppbool out
    with nogil:
        out = p1_simple_rings(data.table.columns())
    return bool(out)


def port_p1_isolated_frames(images, stored, row_variant, variant_cell, cell_identity, int threads=0):
    """Whether a deep layer's polygons may be measured in their cells' frames.

    Parameters
    ----------
    images : tuple
        ``(x, y, sizes)`` of the layer's projected rings, top frame.
    stored : tuple
        ``(x, y, sizes)`` of its stored rings, cell frames.
    row_variant : array
        Variant id per stored row.
    variant_cell, cell_identity : array
        The plan's cell per variant and identity variant per cell.
    threads : int
        OpenMP team size; 0 for the runtime's default.

    Returns
    -------
    bool
        True when every row sits in its cell's identity frame, no two images
        share a point and no two rows of one cell share a point
        (``src/kernel/port/p1/generators.hpp``, ``isolated_frames``).
    """
    return _p1_isolated(images, stored, row_variant, variant_cell, cell_identity, threads)


def port_p1_isolated_cell_rows(stored, row_variant, variant_cell, cell_identity, int threads=0):
    """The stored-row half of :func:`port_p1_isolated_frames`, with no projection.

    Parameters
    ----------
    stored, row_variant, variant_cell, cell_identity, threads
        As :func:`port_p1_isolated_frames`.

    Returns
    -------
    bool
        True when every row sits in its cell's identity frame and no two rows
        of one cell share a point (``isolated_cell_rows``). False refuses the
        certificate without the projection; True leaves the images to check.
    """
    return _p1_isolated(None, stored, row_variant, variant_cell, cell_identity, threads)


cdef _HierColumn _p1_finish_word(pending):
    cdef _HierColumn column
    cdef const int64_t[::1] checked
    if isinstance(pending, _HierColumn):
        column = pending
        column.check()
        return column
    checked = pending
    return _hier_column(pending, _h_int64)


def _p1_isolated(images, stored, row_variant, variant_cell, cell_identity, int threads):
    """Prepare the certificate's columns once; ``images`` None asks the stored-row half only."""
    cdef CRingSpan a, b
    held = []
    if images is not None:
        _p1_ring_span(a, images, held)
    _p1_ring_span(b, stored, held)
    rv = _hier_pending_word(_p2_current_column(row_variant))
    vc = _hier_pending_word(_p2_current_column(variant_cell))
    ci = _hier_pending_word(_p2_current_column(cell_identity))
    if _hier_rows_of(rv) != b.rings:
        raise ValueError("isolated frames: one variant per stored row")
    cdef _HierColumn rows = _p1_finish_word(rv)
    cdef _HierColumn variants = _p1_finish_word(vc)
    cdef _HierColumn cells = _p1_finish_word(ci)
    cdef CRingSpan* projected = <CRingSpan*>NULL if images is None else &a
    cdef cppbool out
    with nogil:
        out = p1_isolated(projected, b, _p1_word_span(rows), _p1_word_span(variants),
                          _p1_word_span(cells), threads)
    return bool(out)


def port_p1_corner_frames(uint32_t key, columns, frames, identities, angles, int width=64, *, bint _native=False):
    """Build, tidy and attribute all deep corner markers in one compiled call."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] f, ids
    cdef vector[double] a = _p1_parameters(angles)
    _p1_load(f,frames)
    _p1_load(ids,identities)
    with nogil:
        out=p1_corner_frames(key,data.table.columns(),f,ids,a)
    return (_p1_column(out[0],width,_native),_p1_column(out[1],width,_native),
            _p1_column(out[2],64,_native),_p1_column(out[3],33,_native))


def port_p1_corner_frame_tidies():
    """Return the ring tidies port_p1_corner_frames has made (scaling tests): one per call, any frame count."""
    return p1_corner_frame_tidy_call_count()


def port_p1_generator_frames(uint32_t key, columns, frames, identities, int op, args=(), int width=64, *, bint _native=False):
    """Evaluate independent cell frames and retain their native attribution."""
    cdef _P1Inputs data = _p1_input(columns)
    cdef vector[vector[int64_t]] out
    cdef vector[int64_t] f, ids, a
    _p1_load(f,frames)
    _p1_load(ids,identities)
    _p1_load(a,args)
    with nogil:
        out=p1_generator_frames(key,data.table.columns(),f,ids,op,a)
    return (_p1_column(out[0],width,_native),_p1_column(out[1],width,_native),
            _p1_column(out[2],64,_native),_p1_column(out[3],33,_native))


def port_p1_generator_commutes(dict plan, int op, args=(), values=()):
    """Certify a local generator against the symbolic placement columns."""
    cdef _P1Inputs data = _p1_input((
        plan["ct_mirror"], (), plan["s_dx"], plan["s_dy"],
        plan["a_x"], plan["a_y"], plan["a_csx"], plan["a_csy"],
        plan["a_rsx"], plan["a_rsy"]))
    cdef vector[double] angles=_p1_doubles(plan["ct_angle"])
    cdef vector[double] mags=_p1_doubles(plan["ct_mag"]), v = _p1_parameters(values)
    cdef vector[int64_t] a
    cdef cppbool out
    _p1_load(a,args)
    with nogil:
        out=p1_generator_commutes(data.table.columns(),angles,mags,op,a,v)
    return bool(out)
