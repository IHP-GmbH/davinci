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
# Bulk native operations. Geometry remains in its existing native handles.
from libc.stdint cimport uintptr_t
from libcpp.string cimport string as p2_string
from libcpp.algorithm cimport fill as p2_fill_numbers


cdef _PinnedColumn _p2_pin64(vector[int64_t]& values):
    return numpy_column_v1(None, p2_take_column[int64_t](values, False))


cdef _PinnedColumn _p2_pin32u(vector[uint32_t]& values):
    return pinned_column_v1(None, p2_take_column[uint32_t](values, False))


cdef object _p2_expand_columns(tree, _PinnedColumn x, _PinnedColumn y, _PinnedColumn start,
                               _PinnedColumn size, _PinnedColumn owner, int threads, budget, bint with_source):
    from davinci._core import PlacementTree
    if type(tree) is PlacementTree:
        return tree._expand_p2(x, y, start, size, owner, with_source=with_source, threads=threads, budget=budget)
    # A caller-supplied tree receives the same writable arrays and keyword set as expand().
    args = (x.export(), y.export(), start.export(), size.export(), owner.export())
    if with_source:
        return tree.expand(*args, with_source=True, host=True, threads=threads, budget=budget)
    return tree.expand(*args, host=True, threads=threads, budget=budget)


def port_p2_split_contract(str command, str kind):
    """Read the native split route's relations and result kind."""
    cdef vector[p2_string] contract = p2_split_contract(command.encode('utf8'), kind.encode('utf8'))
    return (contract[0].decode('utf8'), contract[1].decode('utf8'), contract[2].decode('utf8'))


def port_p2_polygons(Region a, b, str operation, int64_t lo=1, int64_t hi=-1):
    """Apply one native relation to whole polygon or edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CPolygonSet] result
    cdef Region region
    cdef Edges edge
    if isinstance(b, Edges):
        edge=b
        with nogil:
            result=p2_polygon_edges(a._impl.get()[0],edge._impl.get()[0],op,lo,hi)
    else:
        region=b
        with nogil:
            result=p2_polygons(a._impl.get()[0],region._impl.get()[0],op,lo,hi)
    return Region.wrap(move(result), a.layer_key)


def port_p2_edges(Edges a, Edges b, str operation):
    """Apply one native operation to whole edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CEdgeSet] result
    with nogil:
        result = p2_edges(a._impl.get()[0], b._impl.get()[0], op)
    return Edges.wrap(move(result), a.layer_key)


def port_p2_merge(Region a, int64_t count=1):
    """Merge the sources with an integer coverage count."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_merge(a._impl.get()[0], count)
    return Region.wrap(move(result), a.layer_key)


def port_p2_identity(Region a, Region b, bint negate=False, *, bint owned=False):
    """Return source row positions matching another ring value."""
    cdef vector[int64_t] result
    with nogil:
        result = p2_identity(a._impl.get()[0], b._impl.get()[0], negate)
    return _p2_pin64(result) if owned else _copy64(result)


cdef const int64_t[::1] _p2_aligned_view(const int64_t[::1] values):
    # Align only after admission: a later conversion can still edit an earlier column.
    if values.shape[0] and <uintptr_t>&values[0] % sizeof(int64_t):
        return np.asarray(values).copy()
    return values


cdef inline P2RowSpan _p2_span(const int64_t[::1] values) noexcept nogil:
    if values.shape[0]:
        return P2RowSpan(&values[0], values.shape[0])
    return P2RowSpan()


cdef class _P2RowInput:
    """An admitted row column. Native pins own their data for the entire call."""

    cdef size_t length(self) noexcept:
        return self.external.shape[0] if self.borrowed else self.words.size()

    cdef P2RowSpan span(self) except *:
        if self.borrowed:
            self.external = _p2_aligned_view(self.external)
            return _p2_span(self.external)
        return self.words


cdef object _p2_current_column(value):
    # A caller may change the shape or dtype of its existing public view.
    cdef _PinnedColumn token
    if isinstance(value, _PinnedColumn):
        token = value
        if token._exported is not None:
            token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
            return token._exported
    return value


cdef _P2RowInput _p2_row_input(value, bint flatten=False):
    cdef _P2RowInput admitted = _P2RowInput.__new__(_P2RowInput)
    cdef _PinnedColumn token
    cdef StreamColumn source
    if isinstance(value, _PinnedColumn):
        token = value
        admitted.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if token._exported is None and admitted.pin.kind != ColumnKind.Float64:
            source.data = <const unsigned char*>admitted.pin.data
            source.count = admitted.pin.length
            source.width = admitted.pin.width
            source.stride = admitted.pin.stride * <ptrdiff_t>source.width
            source.is_unsigned = _stream_dtypes[<int>admitted.pin.kind].kind in "bu"
            with nogil:
                admitted.storage.assign(source, sizeof(int64_t))
            admitted.words = P2RowSpan(<const int64_t*>admitted.storage.data(), source.count)
            return admitted
        # An existing public export may have been reshaped or retyped in place.
        value = token.export()
    raw = np.ascontiguousarray(value, dtype=np.int64)
    admitted.external = raw.reshape(-1) if flatten else raw
    admitted.borrowed = True
    return admitted


def port_p2_join_indices(left, right, *, bint owned=False):
    """Merge sorted reference indices, refusing duplicate rows."""
    cdef _P2RowInput left_input = _p2_row_input(left)
    cdef _P2RowInput right_input = _p2_row_input(right)
    cdef P2RowSpan a = left_input.span(), b = right_input.span()
    cdef size_t n = a.size() + b.size()
    cdef int64_t* data = NULL
    cdef int64_t[::1] output
    cdef TypedSpan native
    cdef vector[int64_t] snapshot
    cdef bint defer_export = not owned and np.empty is not _property_empty
    cdef bint joined
    if n > <size_t>PY_SSIZE_T_MAX // sizeof(int64_t):
        raise RuntimeError("joined row count exceeds capacity")
    if owned:
        native = p2_allocate_words(n, data)
    elif defer_export:
        # A replacement allocator may edit either input or observe a refused join.
        snapshot.resize(n)
        data = snapshot.data()
    else:
        result = np.empty(n, dtype=np.int64)
        output = result
        if n:
            data = &output[0]
    with nogil:
        joined = p2_join_indices(a, b, data)
    if joined:
        if defer_export:
            return _copy64(snapshot)
        return numpy_column_v1(None, native) if owned else result
    return None


def port_p2_contributor_walks(bint reset=False):
    """The contributor-group walks since the last reset."""
    return p2_walk_count(reset)


def port_p2_merge_group_work(bint reset=False):
    """``(calls, clusters, shortcut, refined, refined_rows)`` of the group handbacks since the last reset."""
    cdef P2GroupCounts counts = p2_group_counts(reset)
    return counts[0], counts[1], counts[2], counts[3], counts[4]


cdef class P2Contributors:
    """One merge's contributor groups, walked once (or handed back by the merge) and read by every caller."""

    def columns(self):
        """``(start, rows)``: merged polygon i's source rows are ``rows[start[i]:start[i + 1]]``, ascending."""
        cdef Py_ssize_t n = self.groups.rows.size()
        rows = np.empty(n, dtype=np.int32)
        cdef int32_t[::1] view = rows
        if n:
            with nogil:
                export_group_rows(self.groups, &view[0])
        return _copy64(self.groups.start), rows


def port_p2_merge_groups(Region source):
    """Merge the sources (count 1, ``port_p2_merge(source, 1)`` path for path) and hand back its contributor groups.

    The groups come from the merge's own clusters; only clusters that wrote several polygons, or hold a row of no
    area, are walked (together, once). No contributor walk is counted.
    """
    cdef P2Contributors groups = P2Contributors.__new__(P2Contributors)
    cdef unique_ptr[CPolygonSet] result
    groups.component_last = False
    with nogil:
        result = p2_merge_groups(source._impl.get()[0], groups.groups)
    return Region.wrap(move(result), source.layer_key), groups


def port_p2_contributors(Region source, Region result, bint component_last=False):
    """The source rows contributing to each merged polygon (per component when ``component_last``)."""
    cdef P2Contributors out = P2Contributors.__new__(P2Contributors)
    out.component_last = component_last
    with nogil:
        out.groups = p2_walk(source._impl.get()[0], result._impl.get()[0], component_last)
    return out


def port_p2_merged_properties(Region source, Region result, properties, bint component_last=False,
                              P2Contributors contributors=None):
    """Reduce native columns over the existing merge's contributor groups (``contributors`` when held)."""
    cdef NumericProps props = NumericProps.from_props(properties, numeric_only=False)
    if props.size != source.count():
        raise ValueError("property rows do not match projected geometry")
    if contributors is None:
        contributors = port_p2_contributors(source, result, component_last)
    elif contributors.component_last != component_last:
        raise ValueError("contributor groups of another kind")
    cdef p2_groups* held = &contributors.groups
    cdef P2Props out = P2Props(held.start.size() - 1)
    cdef size_t col, pos
    cdef bint textual
    if _plain_property_store(props):
        # The store is mutable. Keep the GIL until the native command has finished reading it.
        p2_reduce_store(props._store, held[0], out._store)
        return out
    # A subclass or foreign key can implement its own name ordering and lookup.
    for name in props.names():
        col = props._required_slot(name)
        pos = out._claim(name)
        textual = props._text_key(name)
        if textual and _property_key_calls_python(name):
            # Publishing a text name to the result also invokes its hash.
            hash(name)
        p2_reduce_slot(props._store, col, textual, held[0], out._store, pos)
    return out


def port_p2_property_column(values, Py_ssize_t size):
    """Admit caller property buffers or broadcast one scalar in compiled code."""
    cdef double value
    cdef double[::1] view
    cdef P8Column column
    cdef _PinnedColumn token
    cdef CheckedView pin
    cdef list keep
    values = _p2_current_column(values)
    if isinstance(values, _PinnedColumn):
        token = values
        pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if <Py_ssize_t>pin.length != size:
            raise ValueError("a property column has one value per row")
        column.data, column.size = pin.data, pin.length
        column.type = _pin_buffer_types[<int>pin.kind]
        column.stride = pin.stride * <ptrdiff_t>pin.width
    elif isinstance(values, np.ndarray) and values.ndim == 1:
        if values.size != size:
            raise ValueError("a property column has one value per row")
        if values.dtype == object:
            return values.astype(object), "string"
        if (type(values) is not np.ndarray or np.empty is not _property_empty or
                not values.dtype.isnative or values.dtype.name not in _P8_TYPES):
            return values.astype(np.float64), "number"
        keep = []
        column = _p8_column(values, keep)
    elif isinstance(values, str):
        out = np.empty(size, dtype=object)
        out.fill(values)
        return out, "string"
    else:
        if not isinstance(values, (bool, int, float, np.number)):
            raise TypeError("properties must be numbers or strings")
        value = float(values)
        out = np.empty(size, dtype=np.float64)
        view = out
        if size:
            with nogil:
                p2_fill_numbers(&view[0], &view[0] + size, value)
        return out, "number"
    out = np.empty(size, dtype=np.float64)
    view = out
    if size:
        with nogil:
            export_property_numbers(column, &view[0])
    return out, "number"


def _p2_select_props(props, rows):
    """Give a custom property selector its public array argument."""
    if isinstance(rows, _PinnedColumn) and type(props) not in (NumericProps, P2Props):
        rows = (<_PinnedColumn>rows).export()
    return props.select(rows)


def _p2_reference_size(rows):
    """Read a reference's row count without exporting its index."""
    rows = _p2_current_column(rows)
    if isinstance(rows, _PinnedColumn):
        return (<_PinnedColumn>rows).span.length()
    return int(rows.shape[0])


cdef bint _p2_int64_index(value):
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span.kind() == ColumnKind.Int64
    return type(value) is np.ndarray and value.ndim == 1 and value.dtype == np.int64


def _p2_reference_rows(rows):
    """Keep a native int64 index or coerce the supplied positions to int64."""
    cdef _StreamInput column
    cdef vector[int64_t] words
    current = _p2_current_column(rows)
    if isinstance(rows, _PinnedColumn):
        if _p2_int64_index(rows) and (current is rows or
                (_p2_int64_index(current) and current.flags.c_contiguous and len(current) == len(rows))):
            return rows
        if current is rows:
            column = _stream_input("rows", rows, False)
            if column.dtype.kind != "f":
                with nogil:
                    stream_fill64(words, column.column)
                return _p2_pin64(words)
            current = rows.export()
    return np.ascontiguousarray(current, dtype=np.int64)


def port_p2_property_list(column):
    """Export a property column, representing absent numbers as None."""
    cdef Py_ssize_t i
    if column.dtype == object:
        return column.tolist()
    cdef const double[::1] values = np.ascontiguousarray(column, dtype=np.float64)
    return [None if isnan(values[i]) else values[i] for i in range(values.shape[0])]


def port_p2_source_boolean_engine_calls():
    """Return the whole-layer engine calls source_boolean has made (scaling tests)."""
    return p2_source_boolean_calls()


def port_p2_coverage_work():
    """Return (vertices handed to all counted sweeps, the most one sweep took) -- scaling tests."""
    cdef pair[int64_t, int64_t] got = p2_coverage_work()
    return got.first, got.second


def port_p2_raw_sized_frame_answers():
    """Return how many raw sizings one per-frame sizer call answered (route proof in tests)."""
    return p2_raw_sized_frame_answer_count()


def port_p2_raw_sized(Region a, int64_t dx, int64_t dy, int32_t mode):
    """Size independent raw polygons without merging between rows."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_raw_sized(a._impl.get()[0], dx, dy, mode)
    return Region.wrap(move(result), a.layer_key)


def port_p2_raw_holes(Region a):
    """Extract each raw polygon's holes independently."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_raw_holes(a._impl.get()[0])
    return Region.wrap(move(result), a.layer_key)


def port_p2_edge_relation(Edges a, b, str operation, int64_t lo=1, int64_t hi=-1):
    """Select native edges against polygon or edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CEdgeSet] result
    cdef Edges eb
    cdef Region pb
    if isinstance(b, Edges):
        eb = b
        with nogil:
            result = p2_edge_relation(a._impl.get()[0], eb._impl.get()[0], op, lo, hi)
    else:
        pb = b
        with nogil:
            result = p2_edge_relation(a._impl.get()[0], pb._impl.get()[0], op, lo, hi)
    return Edges.wrap(move(result), a.layer_key)


def port_row_hole_loops(x, y, sizes):
    """Each ring's hole count, KLayout's (port/ring_measures row_hole_loops, one ring per row).

    Parameters
    ----------
    x, y : numpy.ndarray
        int64 vertex columns, rings back to back.
    sizes : numpy.ndarray
        Vertices per ring.

    Returns
    -------
    numpy.ndarray
        int64, one hole count per ring.
    """
    cdef _P2RowInput xi = _p2_row_input(x, True)
    cdef _P2RowInput yi = _p2_row_input(y, True)
    cdef _P2RowInput si = _p2_row_input(sizes, True)
    cdef P2RowSpan xx = xi.span(), yy = yi.span(), ss = si.span()
    cdef vector[int64_t] got
    with nogil:
        got = ring_hole_counts(xx, yy, ss)
    return _p7_view(got) if not xx.size() else _copy64(got)


def port_p2_expression_work():
    """Return (whole-column node evaluations, perimeter edges measured) since load -- scaling tests."""
    cdef pair[int64_t, int64_t] got = p2_expression_work()
    return got.first, got.second


def port_hole_loop_work():
    """Return the boundary runs the hole count linked since load -- scaling tests."""
    return ring_hole_loop_work()


include "_port_p2_expression.pxi"


cdef class P2Props(NumericProps):
    """Native property store with copy support for facade metadata."""

    def missing(self, name):
        return port_p2_property_column(float('nan'), self.size)[0]

    def __deepcopy__(self, memo):
        result = self.copy()
        memo[id(self)] = result
        return result

    def copy(self):
        cdef P2Props out = P2Props(self.size)
        self._store.copy_to(out._store)
        if self._foreign is not None:
            out._foreign = self._foreign.copy()
        return out

    def select(self, rows):
        return _p2_property_wrap(NumericProps.select(self, rows))

    def concat(self, other):
        return _p2_property_wrap(NumericProps.concat(self, other))

    def join_max(self, group, n_group):
        return _p2_property_wrap(NumericProps.join_max(self, group, n_group))


cdef P2Props _p2_property_wrap(NumericProps store):
    cdef P2Props out = P2Props(store.size)
    out._take(store)
    return out


cdef object _p2_window_header(value):
    # The validation below also accepts duck-typed shape and dtype metadata.
    value = _p2_current_column(value)
    if isinstance(value, _PinnedColumn):
        token = <_PinnedColumn>value
        token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        return _p3_handle(token.span)
    return value


def port_p2_check_windows(x, y, sizes, starts):
    """Check all ring windows in compiled integer arithmetic."""
    species = (np.uint8, np.int8, np.int16, np.int32, np.int64, np.uint16, np.uint32)
    x = _p2_window_header(x)
    y = _p2_window_header(y)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("C++ bridge x/y must be equal one-dimensional columns")
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("C++ bridge x/y must share dynamic int32 or int64 width")
    sizes = _p2_window_header(sizes)
    starts = _p2_window_header(starts)
    if sizes.dtype not in species or starts.dtype not in species:
        raise TypeError("polygon sizes/starts must be integer index/count columns")
    if sizes.ndim != 1 or starts.ndim != 1 or sizes.shape[0] != starts.shape[0]:
        raise ValueError("polygon sizes/starts must be equal 1-D columns")
    cdef _P2RowInput si = _p2_row_input(sizes), oi = _p2_row_input(starts)
    cdef int64_t nv = x.shape[0]
    cdef P2RowSpan ss = si.span(), oo = oi.span()
    with nogil:
        p2_check_windows(ss, oo, nv)


cdef _P2RowInput _p2_edge_input(value):
    value = _p2_current_column(value)
    if isinstance(value, _PinnedColumn):
        token = <_PinnedColumn>value
        view = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if view.length and view.kind in (ColumnKind.Float64, ColumnKind.Bool):
            raise TypeError("coordinates must hold integers")
        if view.kind == ColumnKind.UInt64:
            try:
                p8_max(admitted_column(view))
            except OverflowError:
                raise OverflowError("coordinate exceeds int64") from None
        return _p2_row_input(value)
    return _p2_row_input(_coordinate_words(value))


cdef class _P2EdgeTable(_FormattedColumn):
    """Packed native four-word rows for placement and flat edge consumers."""

    cdef object edges(self, uint32_t key):
        cdef CheckedView view = self.span.view(ColumnKind.Int64, 8, 0, self.span.length())
        return Edges.wrap(edge_set_from_rows(key, <const int64_t*>view.data, view.length // 4, True), key)


def _p2_row_slot(owner, str name):
    """Read the current row metadata, keeping native slots pinned."""
    return _placement_slot(owner, name)


def _p2_array_edge_table(array, *, bint owned=False):
    """Admit the four facade slots, respecting public accessor overrides."""
    raw = tuple(_placement_slot(array, field) for field in ("x1", "y1", "x2", "y2"))
    args = tuple(v if isinstance(v, _PinnedColumn) else np.asarray(v) for v in raw)
    return port_p2_edge_columns(*args, owned=owned)


def port_p2_edge_columns(x1, y1, x2, y2, *, bint owned=False):
    """Admit four coordinate buffers into one native edge row table."""
    cdef _P2RowInput ai = _p2_edge_input(x1), bi = _p2_edge_input(y1)
    cdef _P2RowInput ci = _p2_edge_input(x2), di = _p2_edge_input(y2)
    cdef size_t n = ai.length()
    if bi.length() != n or ci.length() != n or di.length() != n:
        raise ValueError("edge column length mismatch")
    cdef P2RowSpan a = ai.span(), b = bi.span(), c = ci.span(), d = di.span()
    cdef int64_t* data = NULL
    cdef int64_t[:, ::1] table
    cdef _P2EdgeTable native
    if owned:
        native = _P2EdgeTable.__new__(_P2EdgeTable)
        native.span = p2_allocate_words(4 * n, data)
        native.fmt = _numpy_formats[<int>ColumnKind.Int64]
    else:
        out = np.empty((n, 4), dtype=np.int64)
        table = out
        if n:
            data = &table[0, 0]
    with nogil:
        p2_edge_columns(a, b, c, d, data)
    return native if owned else out


include "_port_p2_frames.pxi"


def port_p2_sized(Region a, int64_t dx, int64_t dy, int32_t mode):
    """Size native polygons with translation for large absolute coordinates."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_sized(a._impl.get()[0], dx, dy, mode)
    return Region.wrap(move(result), a.layer_key)


def port_p2_source_boolean(Region a, Region b, str operation, bint swap_and=True):
    """Clip deep source items independently, retaining their multiplicity."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_source_boolean(a._impl.get()[0], b._impl.get()[0], op, swap_and)
    return Region.wrap(move(result), a.layer_key)


def port_p2_edge_windows(Edges edges):
    """Each edge's closed box ``(x0, y0, x1, y1)`` as an ``(n, 4)`` int64 array, in ``rows()``' order."""
    cdef vector[int64_t] out
    with nogil:
        out = p2_edge_windows(edges._impl.get()[0])
    return _take64(out).reshape(-1, 4)


def port_p2_source_andnot(Region a, Region b):
    """Both halves of a deep source andnot, ``(a and b, a not b)``, from one merge of each side."""
    cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] result
    with nogil:
        result = p2_source_andnot(a._impl.get()[0], b._impl.get()[0])
    return Region.wrap(move(result.first), a.layer_key), Region.wrap(move(result.second), a.layer_key)


def port_p2_compose_rows(parent, within, *, bint owned=False):
    """Compose reference positions using checked native integer indexing."""
    cdef _P2RowInput parent_input = _p2_row_input(parent)
    cdef _P2RowInput within_input = _p2_row_input(within)
    cdef P2RowSpan source = parent_input.span(), index = within_input.span()
    cdef vector[int64_t] native
    cdef int64_t[::1] output
    if owned:
        with nogil:
            native.resize(index.size())
            if index.size():
                p2_compose_rows(source, index, native.data())
        if isinstance(parent, _P3Column) or isinstance(within, _P3Column):
            return _p3_result(native, True)
        return _p2_pin64(native)
    result = np.empty(index.size(), dtype=np.int64)
    output = result
    if index.size():
        with nogil:
            p2_compose_rows(source, index, &output[0])
    return result


def _p2_compose_reference(parent, rows):
    """Gather reference ids with the facade's integer conversion and bounds errors."""
    current = _p2_current_column(parent)
    if (isinstance(parent, _PinnedColumn) or isinstance(rows, _PinnedColumn)) and _p2_int64_index(current):
        try:
            return port_p2_compose_rows(parent, rows, owned=True)
        except IndexError as exc:
            if str(exc) == "row position outside its owner":
                raise IndexError("column row outside bounds") from exc
            raise
    return facade_column(current, "int64", rows=rows)


def port_p2_join_column(left, right, bint keep=True, *, bint owned=False):
    """Concatenate one integer metadata column or clear unrelated provenance."""
    cdef _P2RowInput ai = _p2_row_input(left), bi = _p2_row_input(right)
    cdef P2RowSpan a = ai.span(), b = bi.span()
    cdef size_t n = a.size() + b.size()
    cdef int64_t* data = NULL
    cdef int64_t[::1] output
    cdef TypedSpan joined
    if owned:
        joined = p2_allocate_words(n, data)
    else:
        result = np.empty(n, dtype=np.int64)
        output = result
        if n:
            data = &output[0]
    if n:
        with nogil:
            p2_join_column(a, b, keep, data)
    return numpy_column_v1(None, joined) if owned else result


def _p2_registry_ids(_PinnedColumn values not None):
    """Cast a joined int64 registry column with the facade's uint32 semantics."""
    cdef _StreamInput col = _stream_input("ids", values)
    cdef uint32_t* dest = NULL
    cdef TypedSpan out
    with nogil:
        out = p2_allocate_ids(col.column.count, dest)
        col.column.copy_to(4, dest)
    return pinned_column_v1(None, out)


def port_p2_project_edges(core, table, variants, *, key=None):
    """Place deep edge rows through every image of their cells, whole layer at once.

    Parameters
    ----------
    core : CoreLayout
        The layout whose placement tree places the rows.
    table : array
        ``(n, 4)`` int64 edge rows ``x1 y1 x2 y2``, each in its row's cell's frame.
    variants : array
        int64 variant per row; it names the row's cell (the coordinates are
        not transformed by it again).

    Returns
    -------
    tuple
        ``(rows, source)``: ``(m, 4)`` int64 placed edges and the input row
        of each.

    Notes
    -----
    One call of the placement tree's whole-layer expansion (the kernel
    1.2.0's flatten called), with each edge a two-vertex ring: every cell's
    images are composed once and each written for all of the cell's rows,
    a two-vertex row reversed under a mirrored image, every point placed
    with one rounding per chain. This replaces a hierarchy-path walk per
    output image (images x depth), for every plan, not only bent ones.
    Memory: 32 B per placed edge plus 8 B for its source row.
    """
    from davinci.placement import host_plan
    from davinci.settings import settings

    plan = retained_plan(host_plan(core), variants, _native=True)
    return _p2_expand_edges(core, table, variants, plan, settings.threads or 1, key=key)


def _p2_expand_edges(core, table, variants, plan, int threads=1, *, key=None):
    """Pack and place directed edge rows through one whole-layer expansion."""
    from davinci.placement import layout_tree, _memory_box_bytes

    cdef const int64_t[:, ::1] coords
    cdef CheckedView packed_view
    cdef const int64_t* data = NULL
    cdef Py_ssize_t n, width
    if isinstance(table, _P2EdgeTable):
        edge_pin = <_P2EdgeTable>table
        packed_view = edge_pin.span.view(ColumnKind.Int64, 8, 0, edge_pin.span.length())
        n, width = packed_view.length // 4, 4
        data = <const int64_t*>packed_view.data
    else:
        coords = np.ascontiguousarray(_coordinate_words(table), dtype=np.int64)
        n, width = coords.shape[0], coords.shape[1]
    cdef _PinnedColumn token = None
    variants = _p2_current_column(variants)
    if isinstance(variants, _PinnedColumn):
        token = variants
        original = variants
        variant_rows = token.span.length()
        dtype = _p2_clip_dtype(token)
    else:
        original = np.ascontiguousarray(variants)
        if original.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {original.ndim})")
        variant_rows, dtype = original.size, original.dtype
    cdef Py_ssize_t variant_count = len(plan["cell_of"])
    if width != 4 or n != variant_rows:
        raise ValueError("one variant per four-column edge row is required")
    if variant_rows and dtype.kind not in "iu":
        if token is not None:
            raise ValueError("edge variant outside its registry")
        original = _u32_ids(original, "edge variant outside its registry")
    cdef _P2RowInput ids = _p2_row_input(original)
    cdef P2RowSpan owner = ids.span()
    if owner.size() != n:
        raise ValueError("one variant per four-column edge row is required")
    if n and data == NULL:
        if <uintptr_t>&coords[0, 0] % sizeof(int64_t):
            coords = np.asarray(coords).copy()
        data = &coords[0, 0]
    cdef P2PlacementColumns packed
    with nogil:
        packed = p2_pack_placement(data, owner, variant_count)
    projected = _p2_expand_columns(layout_tree(core),
        pinned_column_v1(None, packed.x), pinned_column_v1(None, packed.y),
        pinned_column_v1(None, packed.starts), pinned_column_v1(None, packed.sizes),
        pinned_column_v1(None, packed.owners), threads, _memory_box_bytes(), True)
    return _p2_placed_edges(projected, key)


cdef object _p2_placed_edges(projected, key):
    _, px, py, source = projected
    cdef _P2RowInput x_pin, y_pin
    cdef const int64_t[::1] xv, yv
    cdef P2RowSpan x, y
    if isinstance(px, _PinnedColumn):
        x_pin = _p2_row_input(px)
        x = x_pin.span()
    else:
        xv = _p2_aligned_view(px)
        x = _p2_span(xv)
    if isinstance(py, _PinnedColumn):
        y_pin = _p2_row_input(py)
        y = y_pin.span()
    else:
        yv = _p2_aligned_view(py)
        y = _p2_span(yv)
    cdef size_t n = (<_PinnedColumn>source).span.length() if isinstance(source, _PinnedColumn) else len(source)
    cdef vector[int64_t] native
    cdef int64_t[:, ::1] external
    cdef int64_t* table = NULL
    if key is not None:
        native.resize(n * 4)
        table = native.data()
    else:
        out = np.empty((n, 4), dtype=np.int64)
        external = out
        if n:
            table = &external[0, 0]
    with nogil:
        p2_unpack_edges(x, y, n, table)
    if key is not None:
        return Edges.wrap(edge_set_from_rows(key, table, n, True), key), source
    return out, source.export() if isinstance(source, _PinnedColumn) else source


def port_p2_selected_rows(Region source, Region selected, *, bint owned=False):
    """Recover source positions without collapsing duplicate raw rows."""
    cdef vector[int64_t] rows
    with nogil:
        rows=p2_selected_rows(source._impl.get()[0],selected._impl.get()[0])
    return _p2_pin64(rows) if owned else _copy64(rows)


cdef object _p2_coordinate_arg(value):
    value = _p2_current_column(value)
    return value if isinstance(value, _PinnedColumn) else _coordinate_words(value)


cdef tuple _p2_window_pins(P2WindowColumns& out):
    return (numpy_column_v1(None, out.x), numpy_column_v1(None, out.y),
            numpy_column_v1(None, out.sizes))


cdef bint _p2_external_conversion(value):
    return not isinstance(value, _PinnedColumn) and not (type(value) is np.ndarray and value.dtype.kind in "iu")


cdef tuple _p2_narrow_window_pins(x, y, starts, sizes):
    cdef _StreamInput xi = _stream_input("x", _p2_current_column(x)), yi = _stream_input("y", _p2_current_column(y))
    cdef StreamBuffer xx, yy
    cdef vector[int32_t] saved_x, saved_y
    cdef const int32_t* xdata
    cdef const int32_t* ydata
    if _p2_external_conversion(sizes) or _p2_external_conversion(starts):
        # A user index converter can edit coordinates after their values were admitted.
        saved_x.resize(xi.column.count)
        saved_y.resize(yi.column.count)
        xi.column.copy_to(4, saved_x.data())
        yi.column.copy_to(4, saved_y.data())
        xdata, ydata = saved_x.data(), saved_y.data()
    else:
        xx.assign(xi.column, 4)
        yy.assign(yi.column, 4)
        xdata, ydata = <const int32_t*>xx.data(), <const int32_t*>yy.data()
    cdef _P2RowInput si = _p2_row_input(sizes), oi = _p2_row_input(starts)
    cdef P2RowSpan ss = si.span(), oo = oi.span()
    if xi.column.count != yi.column.count or ss.size() != oo.size():
        raise ValueError("ring column length mismatch")
    cdef P2WindowColumns result
    with nogil:
        result = p2_narrow_windows(xdata, ydata, xi.column.count, oo, ss)
    return _p2_window_pins(result)


cdef bint _p2_native_narrow(value):
    if isinstance(value, _PinnedColumn):
        if (<_PinnedColumn>value)._exported is None:
            return (<_PinnedColumn>value).span.kind() == ColumnKind.Int32
        value = (<_PinnedColumn>value)._exported
    return type(value) is np.ndarray and value.ndim == 1 and value.dtype == np.int32


def port_p2_window_rings(x, y, starts, sizes, *, bint owned=False):
    """Pack stored ring windows in their original local frames."""
    if owned and _p2_native_narrow(x) and _p2_native_narrow(y):
        return _p2_narrow_window_pins(x, y, starts, sizes)
    cdef _P2RowInput xi = _p2_row_input(_p2_coordinate_arg(x)), yi = _p2_row_input(_p2_coordinate_arg(y))
    cdef _P2RowInput si = _p2_row_input(sizes), oi = _p2_row_input(starts)
    cdef P2RowSpan xx = xi.span(), yy = yi.span(), ss = si.span(), oo = oi.span()
    cdef P2WindowColumns result
    if owned:
        with nogil:
            result = p2_packed_windows(xx, yy, oo, ss)
        return _p2_window_pins(result)
    if xx.size() != yy.size() or ss.size() != oo.size():
        raise ValueError("ring column length mismatch")
    cdef vector[P2RingWindow] windows
    cdef int64_t total
    with nogil:
        total = p2_window_offsets(oo, ss, xx.size(), windows)
    ox, oy = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
    cdef int64_t[::1] px = ox, py = oy
    if total:
        with nogil:
            p2_gather_windows(xx, yy, windows, &px[0], &py[0])
    return ox, oy, np.asarray(sizes.export() if isinstance(sizes, _PinnedColumn) else sizes, dtype=np.int64)


def port_p2_membership_positions(values, members, bint negate=False, *, bint owned=False):
    """Select projected positions by their stored source-row identities."""
    cdef _P2RowInput v = _p2_row_input(values), m = _p2_row_input(members)
    cdef P2RowSpan query = v.span(), keys = m.span()
    cdef vector[int64_t] rows
    with nogil:
        rows = p2_membership(query, keys, negate)
    return _p2_pin64(rows) if owned else _copy64(rows)


def port_p2_positions(int64_t size, *, bint owned=False):
    """Generate an ordered native row-identity column."""
    if size < 0:
        raise ValueError("row count must be non-negative")
    cdef vector[int64_t] rows
    cdef int64_t[::1] external
    cdef int64_t* data = NULL
    if owned and size <= <int64_t>(INT64_MAX // sizeof(int64_t)):
        rows.resize(size)
        data = rows.data()
    else:
        result = np.empty(size, dtype=np.int64)
        external = result
        if size:
            data = &external[0]
    if size:
        with nogil:
            p2_sequence(data, size)
    return _p2_pin64(rows) if owned else result


def port_p2_merge_members(Region source, Region merged, P2Contributors contributors=None, *, bint owned=False):
    """Name the first contributing row of each merged polygon (from ``contributors`` when held)."""
    if contributors is None:
        contributors = port_p2_contributors(source, merged)
    elif contributors.component_last:
        raise ValueError("contributor groups of another kind")
    cdef p2_groups* groups = &contributors.groups
    cdef vector[int64_t] rows
    with nogil:
        rows = p2_first_members(groups.start, groups.rows)
    return _p2_pin64(rows) if owned else _copy64(rows)


def port_p2_constant(int64_t size, int64_t value, *, bint owned=False):
    """Return one native constant index column for frame attribution."""
    if size < 0:
        raise ValueError("column size cannot be negative")
    cdef vector[int64_t] values
    with nogil:
        values = vector[int64_t](size, value)
    return _p2_pin64(values) if owned else _copy64(values)


def port_p2_clip(Edges edges, Region region, str operation, Region material=None):
    """Clip whole edge columns, scanning when optional indexes cannot fit.

    ``material``, when given, is ``region``'s merge already held by the
    caller; the parts then classify against it instead of merging again.
    """
    cdef p2_string op=operation.encode('ascii')
    cdef unique_ptr[CEdgeSet] answer
    cdef CPolygonSet* held = NULL
    if material is not None:
        held = material._impl.get()
    with nogil:
        if held == NULL:
            answer=p2_clip(edges._impl.get()[0], region._impl.get()[0], op)
        else:
            answer=p2_clip_material(edges._impl.get()[0], region._impl.get()[0], op, held)
    return Edges.wrap(move(answer), edges.layer_key)


cdef class ClipCutters:
    """An argument's cutters for the parts, found once from all of its rows (``port_p2_clip_cutters``)."""


    def nbytes(self):
        """The bytes the cutters hold.

        Returns
        -------
        int
            Their segments' and points' storage.
        """
        return self._impl.get().bytes()


cdef class _P2CutterStream:
    pass


cdef object _p2_clip_integer(str name, value):
    value = _p2_current_column(value)
    if not isinstance(value, _PinnedColumn):
        return _integers(name, value, 1)
    cdef _PinnedColumn token = value
    cdef CheckedView admitted = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
    if admitted.length and admitted.kind in (ColumnKind.Float64, ColumnKind.Bool):
        raise TypeError(f"ring stream: {name} must hold integers, not {_p2_clip_dtype(token)}")
    return token


cdef object _p2_cutter_coordinate(value):
    if not isinstance(value, _PinnedColumn):
        return _coordinate_words(value)
    cdef _PinnedColumn token = value
    cdef _P2RowInput source
    cdef P2RowSpan words
    if token.span.kind() == ColumnKind.UInt64:
        source = _p2_row_input(token)
        words = source.span()
        if words.size() and p2_min_word(words.data(), words.data() + words.size())[0] < 0:
            raise OverflowError("coordinate exceeds int64")
    return token


cdef void _p2_clip_span(CRingSpan& span, object rings, list held) except *:
    x, y, sizes = rings
    xs, ys = _p2_clip_integer("x", x), _p2_clip_integer("y", y)
    nx = (<_PinnedColumn>xs).span.length() if isinstance(xs, _PinnedColumn) else xs.shape[0]
    ny = (<_PinnedColumn>ys).span.length() if isinstance(ys, _PinnedColumn) else ys.shape[0]
    dtype = _p2_clip_dtype(xs)
    if nx != ny or (nx and dtype != _p2_clip_dtype(ys)):
        raise ValueError("isolated frames: x and y must share one length and width")
    cdef _P2CutterStream store = _P2CutterStream.__new__(_P2CutterStream)
    store.coordinates = _p2_clip_coordinates(_p2_cutter_coordinate(xs), _p2_cutter_coordinate(ys),
                                             nx != 0 and dtype == np.int32, False)
    cdef _P2RowInput source = _p2_row_input(_p2_clip_integer("sizes", sizes))
    cdef P2RowSpan ss = source.span()
    cdef SizeColumn counts
    span = store.coordinates.stream
    if span.vertices != store.coordinates.ny:
        raise ValueError("isolated frames: x and y must share one length and width")
    if ss.size():
        store.counts.assign(ss.data(), ss.data() + ss.size())
    counts.data, counts.count = store.counts.data(), store.counts.size()
    if counts.count and not tiles(counts, span.vertices, store.coordinates.ny):
        raise ValueError("isolated frames: ring sizes do not cover the vertices")
    span.sizes, span.rings = counts.data, counts.count
    held.append(store)


def port_p2_clip_cutters(rings, Region material):
    """An argument's cutters, kept to prepare any subject's parts clip without its rows.

    Parameters
    ----------
    rings : tuple
        ``(x, y, sizes)``: ALL of the argument's rows as drawn (int32 or
        int64), the rows ``material`` merges.
    material : Region
        Their merge.

    Returns
    -------
    ClipCutters or None
        Every cutting segment and every raw vertex that can add a cut, with
        no subject's near filter (``bridge::clip_cutters``); None when a
        coordinate leaves int32.
    """
    cdef CRingSpan span
    held = []
    _p2_clip_span(span, rings, held)
    cdef unique_ptr[CClipCutters] found
    with nogil:
        found = p2_clip_cutters(material._impl.get()[0], span)
    if found.get() == NULL:
        return None
    out = ClipCutters.__new__(ClipCutters)
    (<ClipCutters>out)._impl = move(found)
    return out


def port_p2_clip_prepare_held(Edges edges, ClipCutters cutters, str operation, bint outline=False):
    """:func:`port_p2_clip_prepare` with the argument's cutters already found: no rows are read.

    Parameters
    ----------
    edges : Edges
        The subject edges.
    cutters : ClipCutters
        The argument's (:func:`port_p2_clip_cutters`); not needed after this.
    operation : str
        ``"inside_part"`` or ``"outside_part"``.
    outline : bool, optional
        As :func:`port_p2_clip_prepare`'s.

    Returns
    -------
    PreparedClip or None
        The prepared clip, whose ``run(material)`` answers the same pieces as
        a preparation from all of the argument's rows; None for another
        operation.
    """
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CPreparedEdgeClip] prepared
    with nogil:
        prepared = p2_prepare_clip_held_cutters(edges._impl.get()[0], cutters._impl.get()[0], op, outline)
    if prepared.get() == NULL:
        return None
    out = PreparedClip.__new__(PreparedClip)
    (<PreparedClip>out)._impl = move(prepared)
    (<PreparedClip>out).layer_key = edges.layer_key
    (<PreparedClip>out)._edges = edges
    return out


cdef class PreparedClip:
    """A parts clip with its cuts prepared (``port_p2_clip_prepare``); :meth:`run` clips once."""

    # the subject edges: the preparation keeps no copy of them, the run reads them again

    def run(self, Region material):
        """The kept pieces against the material given to the preparation.

        Returns
        -------
        Edges
            The pieces; the prepared cuts are released by the call.
        """
        if self._impl.get() == NULL:
            raise RuntimeError("a prepared clip runs once")
        cdef unique_ptr[CEdgeSet] answer
        with nogil:
            answer = self._impl.get().run(material._impl.get()[0])
        self._impl.reset()
        self._edges = None
        return Edges.wrap(move(answer), self.layer_key)


def port_p2_clip_prepare(Edges edges, rings, str operation, Region material, bint outline=False,
                         bint whole=False):
    """Prepare :func:`port_p2_clip_rows`'s clip; the ring stream is not read again after this.

    Parameters
    ----------
    outline : bool, optional
        The caller knows ``edges`` are a merged polygon set's edges (their
        provenance): when every one is axis-parallel too -- checked as the
        clip runs -- their endpoints are not keyed as cuts, as none can lie
        strictly inside another (``bridge::prepare_edge_clip``).
    whole : bool, optional
        The caller knows ``rings`` are ALL of the argument's rows, so their
        box covers ``material`` (their merge): the outline is then read
        without testing it against the stream's box.

    Returns
    -------
    PreparedClip or None
        The prepared clip, whose ``run(material)`` answers what
        ``port_p2_clip_rows`` would; None where that answers None. The caller
        may drop its ring stream before running it.
    """
    cdef CRingSpan span
    held = []
    _p2_clip_span(span, rings, held)
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CPreparedEdgeClip] prepared
    with nogil:
        prepared = p2_prepare_clip_ring_cutters(edges._impl.get()[0], span, op, material._impl.get()[0], outline,
                                                whole)
    if prepared.get() == NULL:
        return None
    out = PreparedClip.__new__(PreparedClip)
    (<PreparedClip>out)._impl = move(prepared)
    (<PreparedClip>out).layer_key = edges.layer_key
    (<PreparedClip>out)._edges = edges
    return out


def port_p2_clip_rows(Edges edges, rings, str operation, Region material):
    """``inside_part`` / ``outside_part`` with the argument's rows as a ring stream beside its merge.

    Parameters
    ----------
    edges : Edges
        The subject edges.
    rings : tuple
        ``(x, y, sizes)`` of the argument's rows as drawn (int32 or int64).
    operation : str
        ``"inside_part"`` or ``"outside_part"``.
    material : Region
        The argument's merge.

    Returns
    -------
    Edges or None
        The kept pieces, the same as :func:`port_p2_clip` with the rows as a
        region; None when the stream leaves int32 or for another operation
        (the caller clips with the region then). No ring set or ring index is
        built over the rows (``bridge::clip_edges_with_ring_cutters``).
    """
    cdef CRingSpan span
    held = []
    _p2_clip_span(span, rings, held)
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CEdgeSet] answer
    with nogil:
        answer = p2_clip_ring_cutters(edges._impl.get()[0], span, op, material._impl.get()[0])
    if answer.get() == NULL:
        return None
    return Edges.wrap(move(answer), edges.layer_key)


def port_p2_clip_stats(bint reset=False):
    """The boundary-preserving clips' counts, for tests that count the work.

    Returns
    -------
    list of int
        ``[distinct points keyed (subject endpoints and cutting-ring vertices),
        point cuts found, lookup work (binary searches plus keys walked),
        cutting-ring edges, cutting segments indexed (off the merged outline
        and near a subject edge), cutting segments considered (off the merged
        outline), cuts those segments made, subject edges copied whole into
        memory, bands the off-outline segments were found in, raw vertices kept
        as cut points (no segment end or merged vertex at them), subject edges
        the crossing pass tested, subject edges it looked the segments up for,
        clips whose subject endpoints were not keyed (a merged axis-parallel
        outline), raw vertices found before the near filter and the segment
        ends (the points tested), the material's outline intervals gathered
        (near the stream, on a line holding a raw interval)]`` since the last
        reset
        (``bridge::edge_clip_stats``).
    """
    return list(edge_clip_stats(reset))


cdef class _P2TypedColumn:
    """Hold a narrow coordinate or floating placement column through the native call."""

    cdef const void* data(self) except? NULL:
        cdef P2NumericView rows
        if not self.source.size:
            return NULL
        if (self.target == self.source.type and
                (self.source.size == 1 or self.source.stride == <int64_t>self.width) and
                <uintptr_t>self.source.data % self.width == 0):
            return self.source.data
        if self.converted.get() == NULL:
            self.converted = p2_convert_numeric(self.source, self.target, rows, False)
        return self.converted.get().data()


cdef _P2TypedColumn _p2_typed_column(value, bint floating):
    cdef _P2TypedColumn out = _P2TypedColumn.__new__(_P2TypedColumn)
    cdef _PinnedColumn token
    value = _p2_current_column(value)
    out.target = <int>_pin_buffer_types[<int>ColumnKind.Float64 if floating else <int>ColumnKind.Int32]
    out.width = sizeof(double) if floating else sizeof(int32_t)
    if isinstance(value, _PinnedColumn):
        out.owner = value
        token = out.owner
        out.admitted = token.span.view(token.span.kind() if floating else ColumnKind.Int32,
                                       token.span.width() if floating else sizeof(int32_t), 0, token.span.length())
        out.source.type = _pin_buffer_types[<int>out.admitted.kind]
        out.source.data = out.admitted.data
        out.source.size = out.admitted.length
        out.source.stride = out.admitted.stride * <ptrdiff_t>out.admitted.width
        if out.target != out.source.type or out.source.stride != <int64_t>out.width:
            out.data()
    else:
        out.source.type = out.target
        out.source.stride = out.width
        if floating:
            out.real = np.ascontiguousarray(value, dtype=np.float64)
            out.source.size = out.real.shape[0]
            out.source.data = &out.real[0] if out.source.size else NULL
        else:
            out.narrow = np.ascontiguousarray(value)
            out.source.size = out.narrow.shape[0]
            out.source.data = &out.narrow[0] if out.source.size else NULL
    return out


def port_p2_regular_sizing(dict plan, int64_t dx, int64_t dy):
    """Decide sizing's placement admission over complete native columns."""
    cdef _P2TypedColumn angles = _p2_typed_column(plan['ct_angle'], True)
    cdef _P2TypedColumn magnifications = _p2_typed_column(plan['ct_mag'], True)
    cdef size_t n = angles.source.size
    if magnifications.source.size != angles.source.size:
        raise ValueError("sizing placement columns have unequal lengths")
    cdef const double* a = <const double*>angles.data()
    cdef const double* m = <const double*>magnifications.data()
    cdef bint regular
    with nogil:
        regular = p2_regular_sizing(a, m, n, dx != dy)
    return bool(regular)


def port_p2_single_cell(plan, first, second):
    """Admit two identity-owned streams of one singly placed cell in C++."""
    cdef _P2RowInput first_input = _p2_row_input(first), second_input = _p2_row_input(second)
    cdef _P2RowInput cell_input = _p2_row_input(plan['cell_of'])
    cdef _P2RowInput identity_input = _p2_row_input(plan['ident'])
    cdef _P2RowInput count_input = _p2_row_input(plan['_flat_multiplicity'])
    if identity_input.length() != count_input.length():
        raise ValueError("single-cell admission: unequal cell columns")
    if not first_input.length() or not second_input.length() or not cell_input.length() or not identity_input.length():
        return -1
    cdef int64_t result, top = int(plan['top'])
    cdef P2RowSpan a = first_input.span(), b = second_input.span(), cells = cell_input.span()
    cdef P2RowSpan identities = identity_input.span(), counts = count_input.span()
    with nogil:
        result = p2_single_cell(a.data(), a.size(), b.data(), b.size(), cells.data(), cells.size(),
                                identities.data(), counts.data(), identities.size(), top)
    return result


def _p2_region_pins(Region region not None):
    """Keep a region's clockwise raw ring stream in the native registry path."""
    cdef CRingStream stream
    rings_from_polygon_set(region._impl.get()[0], stream)
    return _p2_pin64(stream.x), _p2_pin64(stream.y), _p2_pin64(stream.sizes)


cdef object _p2_project_custom_rings(core, Region region, int64_t variant):
    from davinci.placement import layout_tree, _memory_box_bytes

    x, y, sizes = region.rings()
    cdef const int64_t[::1] counts = _p2_aligned_view(sizes)
    starts = np.empty(len(sizes), dtype=np.int64)
    owners = np.empty(len(sizes), dtype=np.uint32)
    cdef int64_t[::1] offsets = starts
    cdef uint32_t[::1] own = owners
    if variant < 0 or variant > 4294967295:
        raise ValueError("region projection variant is outside its registry")
    if counts.shape[0]:
        with nogil:
            p2_region_columns(_p2_span(counts), <uint32_t>variant, &offsets[0], &own[0])
    sizes, x, y = layout_tree(core).expand(x, y, starts, sizes, owners, host=True, threads=1,
                                           budget=_memory_box_bytes())
    return Region.from_rings(region.layer_key, x, y, sizes, merge=False)


def port_p2_project_region(core, Region region, int64_t variant):
    """Project a region through the placement tree and keep its original row order."""
    from davinci.placement import layout_tree, _memory_box_bytes

    cdef CRingStream stream
    cdef vector[int64_t] starts
    cdef vector[uint32_t] owners
    if type(region) is not Region:
        return _p2_project_custom_rings(core, region, variant)
    # Materializing an offloaded region updates its underlying PolygonSet.
    p2_projection_columns(region._impl.get()[0], variant, stream, starts, owners)
    sizes, x, y = _p2_expand_columns(
        layout_tree(core), _p2_pin64(stream.x), _p2_pin64(stream.y), _p2_pin64(starts),
        _p2_pin64(stream.sizes), _p2_pin32u(owners), 1, _memory_box_bytes(), False)
    return Region.from_rings(region.layer_key, x, y, sizes, merge=False)


cdef object _p2_clip_dtype(value):
    if isinstance(value, _PinnedColumn):
        return np.dtype(_column_format(value))
    return np.asarray(value).dtype


cdef class _P2ClipCoordinates:
    pass


cdef _P2ClipCoordinates _p2_clip_coordinates(x, y, bint narrow, bint exact):
    cdef _P2ClipCoordinates held = _P2ClipCoordinates.__new__(_P2ClipCoordinates)
    cdef P2RowSpan xx, yy
    cdef const int64_t[::1] vx, vy
    held.stream.wide = not narrow
    if narrow:
        held.x32 = _p2_typed_column(x, False)
        held.y32 = _p2_typed_column(y, False)
        held.stream.x = held.x32.data()
        held.stream.y = held.y32.data()
        held.stream.vertices = held.x32.source.size
        held.ny = held.y32.source.size
    else:
        if exact and not isinstance(x, _PinnedColumn):
            vx = np.ascontiguousarray(x)
            x = vx
        held.x64 = _p2_row_input(x)
        if exact and not isinstance(y, _PinnedColumn):
            vy = np.ascontiguousarray(y)
            y = vy
        held.y64 = _p2_row_input(y)
        xx = held.x64.span()
        yy = held.y64.span()
        held.stream.x = xx.data()
        held.stream.y = yy.data()
        held.stream.vertices = xx.size()
        held.ny = yy.size()
    return held


def port_p2_rows_sloped(x, y, sizes):
    """Whether any ring has an edge whose two coordinates both change."""
    cdef _P2RowInput counts = _p2_row_input(sizes)
    if not counts.length():
        return False
    x, y = _p2_current_column(x), _p2_current_column(y)
    cdef bint narrow = _p2_clip_dtype(x) == np.int32 and _p2_clip_dtype(y) == np.int32
    cdef _P2ClipCoordinates coords = _p2_clip_coordinates(x, y, narrow, False)
    cdef size_t available = min(coords.stream.vertices, coords.ny)
    if not available:
        raise IndexError("Out of bounds on buffer access (axis 0)")
    cdef P2RowSpan ss = counts.span()
    coords.stream.sizes = ss.data()
    coords.stream.rings = ss.size()
    cdef bint answer
    with nogil:
        answer = p2_checked_sloped(coords.stream, available)
    return bool(answer)


def port_p2_contour_boolean(Region a_rows, Region b_rows, Region a_merged, Region b_merged, str operation):
    """Sweep the groups holding a sloped edge as drawn, the rest from the merged operands."""
    cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
    if operation not in codes:
        raise ValueError(f"unknown boolean {operation!r}")
    cdef int32_t code = codes[operation]
    cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] result
    with nogil:
        result = p2_contour_boolean(a_rows._impl.get()[0], b_rows._impl.get()[0],
                                    a_merged._impl.get()[0], b_merged._impl.get()[0], code)
    pieces = Region.wrap(move(result.first), a_merged.layer_key)
    if result.second.get() == NULL:
        return pieces, None
    return pieces, Region.wrap(move(result.second), a_merged.layer_key)


def port_p2_has_sloped_edge(Region region):
    """Whether the region holds an edge neither horizontal nor vertical."""
    cdef bint answer
    with nogil:
        answer = p2_has_sloped_edge(region._impl.get()[0])
    return bool(answer)


def port_p2_original_boolean(Region a, Region b, str operation):
    """Sweep original contour groups without rounding an operand merge first."""
    cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
    if operation not in codes:
        raise ValueError(f"unknown boolean {operation!r}")
    cdef int32_t code = codes[operation]
    cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] result
    with nogil:
        result = p2_original_boolean(a._impl.get()[0], b._impl.get()[0], code)
    pieces = Region.wrap(move(result.first), a.layer_key)
    if result.second.get() == NULL:
        return pieces, None
    return pieces, Region.wrap(move(result.second), a.layer_key)


# Only moved resolver vectors have this owner and no mutable alias.
cdef object _p2_resolver_owner = object()


cdef tuple _p2_resolved_inputs(CResolveAnswer64& result, bint narrow, bint export, bytes coord_format):
    cdef TypedSpan x, y
    cdef bint fits
    with nogil:
        fits = p2_resolved_coord(result.x, narrow, x) and p2_resolved_coord(result.y, narrow, y)
    if not fits:
        return None
    if coord_format is None:
        coord_format = _numpy_formats[<int>x.kind()]
    px, py = _formatted_column(None, x, coord_format), _formatted_column(None, y, coord_format)
    if export:
        return (px.export(), py.export(),
                _p2_pin64(result.sizes).export(), _p2_pin64(result.frame).export(), _p2_pin64(result.pid).export())
    return (px, py,
            numpy_column_v1(_p2_resolver_owner, p2_take_column[int64_t](result.sizes, True)),
            numpy_column_v1(_p2_resolver_owner, p2_take_column[int64_t](result.frame, True)),
            numpy_column_v1(_p2_resolver_owner, p2_take_column[int64_t](result.pid, True)))


cdef bint _p2_immutable_input(value, _P2RowInput column):
    return (not column.borrowed and not column.pin.writable and isinstance(value, _PinnedColumn) and
            (<_PinnedColumn>value)._owner is _p2_resolver_owner)


cdef object _p2_label_coordinate(value):
    value = _p2_current_column(value)
    return value if isinstance(value, _PinnedColumn) else np.asarray(value)


cdef object _p2_label_output(vector[int64_t]& values, bint owned):
    cdef _PinnedColumn out = _p2_pin64(values)
    return out if owned else out.export()


def _p2_label_ids(labels, size_t rows):
    """Admit a net column with one label per resolved row."""
    labels = _p2_current_column(labels)
    if isinstance(labels, _PinnedColumn):
        return labels if (<_PinnedColumn>labels).span.length() == rows else None
    labels = np.asarray(labels)
    return labels if labels.ndim == 1 and labels.shape[0] == rows else None


def _p2_generated_columns(_PinnedColumn x not None, _PinnedColumn y not None, _PinnedColumn sizes not None, ident,
                          _PinnedColumn frames not None, bint narrow, int threads):
    """Tidy merged rows at the run width and return their registry columns."""
    cdef _P2RowInput ii = _p2_row_input(ident)
    cdef P2RowSpan identities = ii.span()
    cdef P2Generated cols
    with nogil:
        cols = p2_finish_labels(x.span, y.span, sizes.span, identities, frames.span, narrow, threads)
    return (pinned_column_v1(None, cols.x), pinned_column_v1(None, cols.y), pinned_column_v1(None, cols.sizes),
            pinned_column_v1(None, cols.counts), pinned_column_v1(None, cols.variants),
            pinned_column_v1(None, cols.offsets))


def port_p2_labelled_merge(uint32_t layer_key, x, y, sizes, frame, ring_row, row_label, int threads=0, *, bint owned=False):
    """Merge resolved rings frame by frame and label each merged ring natively.

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The resolved rings' vertices, int32 or int64 (one width for both).
    sizes, frame, ring_row : numpy.ndarray
        int64 per ring: vertices, the frame it resolves in, and the row of
        ``row_label`` it came from.
    row_label : numpy.ndarray
        int64 label per source row.
    threads : int
        Worker threads; 0 takes the run's OpenMP default.
    owned : bool, optional
        Return pinned native columns for the next command.

    Returns
    -------
    tuple
        ``((x, y, sizes), frame, label, 0)`` -- int64 columns, one clockwise
        ring per merged polygon, frames ascending -- or ``(None, None, None,
        refusal)`` when a frame's merge was refused.
    """
    cdef _P2RowInput counts = _p2_row_input(sizes), frames = _p2_row_input(frame)
    cdef _P2RowInput rows = _p2_row_input(ring_row), labels = _p2_row_input(row_label)
    xs = _p2_label_coordinate(x)
    ys = _p2_label_coordinate(y)
    nx = (<_PinnedColumn>xs).span.length() if isinstance(xs, _PinnedColumn) else xs.shape[0]
    ny = (<_PinnedColumn>ys).span.length() if isinstance(ys, _PinnedColumn) else ys.shape[0]
    x_size = nx if isinstance(xs, _PinnedColumn) else xs.size
    dtype = _p2_clip_dtype(xs)
    if nx != ny or (x_size and dtype != _p2_clip_dtype(ys)):
        raise ValueError("labelled merge: x and y must share one length and width")
    if frames.length() != counts.length() or rows.length() != counts.length():
        raise ValueError("labelled merge: frame and row columns need one entry per ring")
    if dtype not in (np.int32, np.int64):
        if not isinstance(xs, _PinnedColumn):
            xs = np.ascontiguousarray(xs, dtype=np.int64)
        if not isinstance(ys, _PinnedColumn):
            ys = np.ascontiguousarray(ys, dtype=np.int64)
    cdef _P2ClipCoordinates coords = _p2_clip_coordinates(xs, ys, dtype == np.int32,
                                                          dtype in (np.int32, np.int64))
    cdef P2RowSpan ss = counts.span(), fs = frames.span(), rs = rows.span(), ls = labels.span()
    if coords.stream.vertices != coords.ny:
        raise ValueError("labelled merge: x and y must share one length and width")
    if fs.size() != ss.size() or rs.size() != ss.size():
        raise ValueError("labelled merge: frame and row columns need one entry per ring")
    cdef bint immutable = (_p2_immutable_input(sizes, counts) and _p2_immutable_input(frame, frames) and
                           _p2_immutable_input(ring_row, rows))
    coords.stream.sizes = ss.data()
    coords.stream.rings = ss.size()
    cdef P2LabelledMerge got
    with nogil:
        got = p2_labelled_columns(layer_key, coords.stream, fs, rs, ls, threads, immutable)
    if got.refusal:
        return None, None, None, got.refusal
    return ((_p2_label_output(got.x, owned), _p2_label_output(got.y, owned), _p2_label_output(got.sizes, owned)),
            _p2_label_output(got.frame, owned), _p2_label_output(got.label, owned), 0)


def port_merge_normalize_counts():
    """The global unions a region's merge normalisation has run in this process.

    Returns
    -------
    tuple
        ``(unions, input_paths)``: a command that reads an already merged
        region in place adds nothing to either.
    """
    return int(p2_merge_normalize_unions()), int(p2_merge_normalize_union_paths())
