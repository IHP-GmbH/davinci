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
"""Bind layer declarations and checked native columns for connectivity commands."""


cdef class _ComponentInput:
    pass


cdef _RingInputs _net_coordinates(x, y):
    cdef _RingInputs cols = _RingInputs.__new__(_RingInputs)
    cols.xi = _stream_input("x", x, True, True)
    cols.yi = _stream_input("y", y, True, True)
    cols.xi.bind_array()
    cols.yi.bind_array()
    nx = cols.xi.column.count if cols.xi.raw is None else cols.xi.raw.shape[0]
    ny = cols.yi.column.count if cols.yi.raw is None else cols.yi.raw.shape[0]
    if nx != ny:
        raise ValueError(f"ring stream: x and y have {nx} and {ny} vertices")
    if nx and cols.xi.dtype != cols.yi.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {cols.xi.dtype} and {cols.yi.dtype}")
    cols.vertices = nx
    cols.narrow = nx != 0 and cols.xi.dtype == np.int32
    return cols


cdef _ComponentInput _component_stream(x, y, sizes, bint net, bint keep_width, bint borrow=False):
    # borrow: the caller's arguments run no code while they convert (_net_plain_stack), so plain
    # int64 sizes and wide coordinates are read where they lie instead of copied for the call
    cdef _ComponentInput stream = _ComponentInput.__new__(_ComponentInput)
    cdef _RingInputs cols = (_net_coordinates(x, y) if net else
                             _ring_inputs(x, y, sizes, keep_width, False, False))
    stream.columns = cols
    dtype = np.int32 if cols.narrow else np.int64
    if cols.xi.retyped or cols.yi.retyped:
        if not net:
            _ring_range(cols)
        cols.xi.cast_coordinate(dtype)
        cols.yi.cast_coordinate(dtype)
    if net:
        cols.xi.empty_cast(dtype)
        cols.yi.empty_cast(dtype)
    cdef Result result
    with nogil:
        result = stream.native.coordinates(cols.xi.column, cols.yi.column, cols.narrow, borrow)
    if net and result.failure == Failure.coordinate:
        name = "x" if result.field == Field.x else "y"
        raise OverflowError(f"net_components: a {name} coordinate beyond +-2**60, the geometry core's range")
    _range_error(result)
    # The reference counts vertices along axis zero, even when another
    # argument converter reshapes a previously accepted coordinate column.
    if net:
        cols.si = _stream_input("sizes", sizes)
        if cols.narrow and cols.xi.raw is not None and stream.native.layer.x == cols.xi.column.data:
            cols.vertices = cols.xi.raw.shape[0]
    cols.si.empty_cast(np.int64)
    with nogil:
        result = stream.native.sizes(cols.si.column, cols.vertices, net, borrow)
    _ring_size_error(result, cols.vertices)
    if not net:
        cols.xi.empty_cast(dtype)
        cols.yi.empty_cast(dtype)
    return stream


cdef _StreamInput _component_coordinate_view(_StreamInput col, const void* address, bint narrow, bint writable):
    cdef bint borrowed = address == col.column.data
    cdef const int32_t[::1] net_x32
    if borrowed and not writable and narrow and col.raw is not None and col.raw.dtype != col.dtype:
        # A size converter may retype an aliased net coordinate before its typed view is acquired.
        net_x32 = col.raw
    col.consumer_view(True, narrow, False)
    cdef bint readonly = (not col.raw.flags.writeable if borrowed and col.raw is not None else
                          not col.column.writable)
    if (writable and readonly and col.dtype == (np.int32 if narrow else np.int64)
            and (col.column.count < 2 or col.column.stride == <ptrdiff_t>col.column.width)):
        raise ValueError("buffer source array is read-only")
    # Only borrowed addresses need their external lease or checked pin during execution.
    return col if col.column.count and borrowed else None


cdef void _component_views(_ComponentInput stream, bint writable) except *:
    cdef _RingInputs cols = stream.columns
    cdef uint64_t capacity = min(cols.xi.column.count, cols.yi.column.count)
    cols.xi = _component_coordinate_view(cols.xi, stream.native.layer.x, cols.narrow, writable)
    cols.yi = _component_coordinate_view(cols.yi, stream.native.layer.y, cols.narrow, writable)
    # sizes the call reads where they lie keep their lease for it, as borrowed coordinates do
    if cols.si is not None and not (cols.si.column.count and
                                     <const void*>stream.native.layer.sizes == <const void*>cols.si.column.data):
        cols.si = None
    if stream.native.layer.vertices > capacity:
        raise ValueError("ring stream: coordinates changed size during conversion")


cdef bint _net_plain_stack(streams, pairs) except -1:
    """Whether every argument of a net command converts without running code.

    True for a list or tuple of (x, y, sizes) NumPy arrays (exactly ndarray) and pairs that are
    the native declarations or tuples of two ints -- what the engine's own extraction passes.
    Then no later conversion can change a column the call has checked, and the call reads plain
    int64 sizes and coordinates where they lie (as release 1.3.1 read every layer) instead of
    copying them: 8 bytes a ring, 16 a wide vertex, of the whole stack. Anything else keeps the
    copies the call owns.
    """
    if type(streams) is not list and type(streams) is not tuple:
        return False
    for stream in streams:  # loop-ok: layer declarations
        if (type(stream) is not tuple and type(stream) is not list) or len(stream) != 3:
            return False
        for column in stream:  # loop-ok: three columns
            if type(column) is not np.ndarray:
                return False
    if type(pairs) is _StackPairs:
        return True
    if type(pairs) is not list and type(pairs) is not tuple:
        return False
    for link in pairs:  # loop-ok: connection declarations
        if type(link) is not tuple or len(link) != 2 or type(link[0]) is not int or type(link[1]) is not int:
            return False
    return True


cdef tuple _net_command(streams, pairs, int threads, CNetLaneOptions lane, bint native):
    cdef NetCommandStack stack
    cdef vector[pair[uint32_t, uint32_t]] links
    cdef _ComponentInput stream
    cdef bint borrow = _net_plain_stack(streams, pairs)
    held = []
    for x, y, sizes in streams:  # loop-ok: layer declarations
        stream = _component_stream(x, y, sizes, True, True, borrow)
        _component_views(stream, False)
        stack.append(stream.native.layer)
        held.append(stream)
    n_layers = len(held)
    if type(pairs) is _StackPairs:
        links = ConnectState.links((<_StackPairs>pairs).links, n_layers)
    else:
        for a, b in pairs:  # loop-ok: connection declarations
            if not (0 <= a < n_layers and 0 <= b < n_layers):
                raise IndexError(f"net_components: the pair ({a}, {b}) names a layer past the {n_layers} given")
            links.push_back(pair[uint32_t, uint32_t](<uint32_t>a, <uint32_t>b))
    cdef CNetComponentStats stats
    cdef TypedSpan result
    with nogil:
        result = stack.label(links, threads, lane, stats)
    report = {"nets": stats.nets,
              "box_candidates": stats.box_candidates,
              "exact_tests": stats.exact_tests,
              "touching_pairs": stats.touching_pairs,
              "indexed_rings": stats.indexed_rings,
              "index_entries": stats.index_entries,
              "peak_prepared_bytes": stats.peak_prepared_bytes,
              "device_joins": stats.device_joins,
              "device_stack_seconds": stats.device_stack_seconds,
              "device_join_seconds": stats.device_join_seconds,
              "host_join_seconds": stats.host_join_seconds,
              "prepare_seconds": stats.prepare_seconds,
              "join_seconds": stats.join_seconds,
              "unite_seconds": stats.unite_seconds}
    return _p5_result(result, native), report


cdef class _LazyNetStack:
    """A stack read on demand for the C++ extraction: one provider per layer, held while joined."""
    cdef list providers
    cdef list held
    cdef object error


cdef cppbool _lazy_net_acquire(void* ctx, uint32_t k, CRingSpan* out) noexcept with gil:
    # The extraction asks for layer k just before its first join: the provider answers its
    # (x, y, sizes) -- the deep stack's expansion of the layer's copies, run now -- and the
    # converted stream is held until the layer's last join. A failure is kept for the caller
    # and answered as false (the C++ side then throws, and _net_command_source raises it).
    cdef _LazyNetStack stack = <_LazyNetStack>ctx
    cdef _ComponentInput stream
    try:
        source = stack.providers[k]
        if callable(source):
            source = source()
        x, y, sizes = source
        borrow = type(x) is np.ndarray and type(y) is np.ndarray and type(sizes) is np.ndarray
        stream = _component_stream(x, y, sizes, True, True, borrow)
        _component_views(stream, False)
        stack.held[k] = stream
        out[0] = stream.native.layer
        return True
    except BaseException as exc:
        stack.error = exc
        return False


cdef void _lazy_net_release(void* ctx, uint32_t k) noexcept with gil:
    # After the layer's last join: the converted stream and the provider's columns go.
    try:
        (<_LazyNetStack>ctx).held[k] = None
    except BaseException as exc:
        (<_LazyNetStack>ctx).error = exc


cdef tuple _net_command_source(providers, summaries, pairs, int threads, CNetLaneOptions lane, bint native):
    cdef _LazyNetStack stack = _LazyNetStack.__new__(_LazyNetStack)
    cdef vector[CLayerSummary] known
    cdef CLayerSummary one
    cdef CLayerSource source
    cdef vector[pair[uint32_t, uint32_t]] links
    stack.providers = list(providers)
    n_layers = len(stack.providers)
    if len(summaries) != n_layers:
        raise ValueError(f"net_components: {len(summaries)} summaries for {n_layers} layers")
    stack.held = [None] * n_layers
    stack.error = None
    for rings, vertices, banded in summaries:  # loop-ok: layer declarations
        if rings < 0 or vertices < 0 or banded < 0:
            raise ValueError("net_components: a layer summary below zero")
        one.rings = rings
        one.vertices = vertices
        one.banded_edges = banded
        known.push_back(one)
    if type(pairs) is _StackPairs:
        links = ConnectState.links((<_StackPairs>pairs).links, n_layers)
    else:
        for a, b in pairs:  # loop-ok: connection declarations
            if not (0 <= a < n_layers and 0 <= b < n_layers):
                raise IndexError(f"net_components: the pair ({a}, {b}) names a layer past the {n_layers} given")
            links.push_back(pair[uint32_t, uint32_t](<uint32_t>a, <uint32_t>b))
    source.ctx = <void*>stack
    source.summaries = known.data()
    source.layers = n_layers
    source.acquire = _lazy_net_acquire
    source.release = _lazy_net_release
    cdef CNetComponentStats stats
    cdef TypedSpan result
    try:
        with nogil:
            result = NetCommandStack.label_source(source, links, threads, lane, stats)
    except (RuntimeError, ValueError):
        if stack.error is not None:
            raise stack.error
        raise
    if stack.error is not None:
        raise stack.error
    report = {"nets": stats.nets,
              "box_candidates": stats.box_candidates,
              "exact_tests": stats.exact_tests,
              "touching_pairs": stats.touching_pairs,
              "indexed_rings": stats.indexed_rings,
              "index_entries": stats.index_entries,
              "peak_prepared_bytes": stats.peak_prepared_bytes,
              "device_joins": stats.device_joins,
              "device_stack_seconds": stats.device_stack_seconds,
              "device_join_seconds": stats.device_join_seconds,
              "host_join_seconds": stats.host_join_seconds,
              "prepare_seconds": stats.prepare_seconds,
              "join_seconds": stats.join_seconds,
              "unite_seconds": stats.unite_seconds}
    return _p5_result(result, native), report


cdef bint _component_plain(x, y, sizes, comp, take) except -1:
    """Whether a component command's arguments convert without running code.

    True for ``(x, y, sizes)``, ``comp`` and ``take`` that are NumPy arrays (exactly ndarray) or
    ``take`` None -- what the engine's own totals pass. Then the call reads plain int64 words --
    the sizes, wide coordinates and labels -- where they lie (as ``_net_plain_stack`` lets the
    extraction read a stack) instead of copying them: the IHP antenna deck's diode totals on
    basilisk (41 M rings, 165 M int64 vertices) copied 3.3 GB of the 5 GB the call held.
    """
    for column in (x, y, sizes, comp):  # loop-ok: four columns
        if type(column) is not np.ndarray:
            return False
    return take is None or type(take) is np.ndarray


cdef object _component_command(x, y, sizes, comp, int count, bint perimeter, take,
                               int threads, uint64_t band, uint64_t batch,
                               NetMeasureMethod method, bint native):
    cdef bint borrow = _component_plain(x, y, sizes, comp, take)
    cdef _ComponentInput stream = _component_stream(x, y, sizes, False, True, borrow)
    cdef _StreamInput ids = _stream_input("comp", comp)
    ids.empty_cast(np.int64)
    cdef NetMeasureCall measure
    with nogil:
        measure.prepare(stream.native.layer, ids.column, count, method, borrow)
    if stream.columns.si.readonly_i64() or ids.readonly_i64():
        raise ValueError("buffer source array is read-only")
    if not borrow:
        ids = None  # a borrowing call reads the labels where they lie: their view stays for the run
    _component_views(stream, True)
    cdef _HierColumn flags
    cdef const uint8_t* mask = NULL
    if take is not None:
        flags = _hier_column(take, _h_byte)
        flags.check(True)
        if flags.rows != <int64_t>stream.native.layer.rings:
            raise ValueError(f"{measure.name().decode()}: {flags.rows} take flags for {stream.native.layer.rings} rings")
        if flags.rows:
            mask = <const uint8_t*>flags.native.data
    cdef int32_t code
    with nogil:
        code = measure.run(perimeter, threads, band, batch, mask)
    if code:
        return _TOTALS_REFUSALS.get(code, f"refused ({code})")
    if method == NetMeasureMethod.Split:
        return (_p5_result(take_result(measure.sloped), native),
                _p5_result(take_result(measure.near), native))
    return (_p5_result(take_result(measure.area), native),
            _p5_result(take_result(measure.boundary), native))
