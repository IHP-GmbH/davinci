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


def port_p5_bytes_copied(bint reset=False):
    """Return input, output and widening byte counts since the last reset."""
    cdef CopyCounts counts = copy_counts(reset)
    return {"into": counts.into, "out_of": counts.out_of, "widened": counts.widened}


cdef class _P5Input:
    def __dealloc__(self):
        if self.acquired:
            PyBuffer_Release(&self.buffer)


cdef _P5Input _p5_array(values, str name="graph column", bint endpoint=False):
    """Admit an F0 span or borrow the caller's array for one graph command."""
    cdef _P5Input arg = _P5Input.__new__(_P5Input)
    cdef _PinnedColumn token
    cdef StreamColumn source
    cdef bint boolean
    values = _p5_column_argument(values)
    if isinstance(values, _PinnedColumn):
        token = values
        arg.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if arg.pin.length and (arg.pin.kind == ColumnKind.Float64 or
                               (endpoint and arg.pin.kind == ColumnKind.Bool)):
            dtype = "bool" if arg.pin.kind == ColumnKind.Bool else "float64"
            raise TypeError(f"ring stream: {name} must hold integers, not {dtype}")
        arg.column.bind(arg.pin, endpoint)
        return arg

    arr = np.asarray(values)
    boolean = arr.dtype == np.bool_
    if arr.ndim != 1 or (arr.size and arr.dtype.kind not in "iu" and (endpoint or not boolean)):
        _integers(name, arr, 1)
    if not arr.size:
        # Empty foreign dtypes can still refuse the historical unsafe cast.
        if arr.dtype.kind not in "iub":
            np.ascontiguousarray(arr, dtype=np.int64)
        return arg
    PyObject_GetBuffer(arr, &arg.buffer, PyBUF_STRIDES)
    arg.acquired = True
    source.data = <const unsigned char*>arg.buffer.buf
    source.count = arg.buffer.shape[0]
    source.stride = arg.buffer.strides[0]
    source.width = arr.itemsize
    source.is_unsigned = arr.dtype.kind == "u"
    source.swapped = not arr.dtype.isnative
    arg.column.bind(source, boolean, endpoint)
    if arg.column.contiguous.data != source.data:
        PyBuffer_Release(&arg.buffer)
        arg.acquired = False
    return arg


cdef P5View _p5_column(values, list hold) except *:
    """Keep the admitted storage alive until the compiled call returns."""
    if values is None:
        return P5View()
    cdef _P5Input arg = _p5_array(values)
    hold.append(arg)
    return arg.column.view


cdef P5View _p5_of(vector[int64_t]& values):
    """A view of a native column the binding owns."""
    return P5View(values.data(), values.size())


cdef vector[int64_t] _p5_copy(values) except *:
    """Copy the admitted column into independently owned kernel storage."""
    cdef list hold = []
    cdef P5View view = _p5_column(values, hold)
    return copy_column(view)


cdef object _p5_result(const TypedSpan& span, bint retain):
    cdef _PinnedColumn result = pinned_column_v1(None, span)
    return result if retain else result.export()


cdef object _p5_take(vector[int64_t]& values, bint retain=False):
    """Move a result into its native owner and export at the array boundary."""
    if values.empty():
        return numpy_column_v1(None, take_column(values)) if retain else np.empty(0, dtype=np.int64)
    return _p5_result(take_column(values), retain)


cdef object _p5_take_as(vector[int64_t]& values, dtype, bint retain=False):
    """Cast coordinates or flags in one pass into the requested output."""
    dtype = np.dtype(dtype)
    if dtype == np.int64:
        return _p5_take(values, retain)
    cdef TypedSpan narrow
    if retain and dtype == np.int32:
        narrow = take_as(values, ColumnKind.Int32)
        count_output_bytes(narrow.length() * narrow.width())
        return _p5_result(narrow, True)
    if values.empty() or dtype.kind not in "iub":
        # Empty streams may request any NumPy export dtype.
        out = _p5_take(values).astype(dtype)
        count_output_bytes(out.nbytes)
        return out
    out = np.ndarray((values.size(),), dtype=dtype)
    cdef Py_buffer target
    cdef bint boolean = dtype.kind == "b", swapped = not dtype.isnative
    cdef size_t width = dtype.itemsize
    PyObject_GetBuffer(out, &target, PyBUF_WRITABLE)
    try:
        if <size_t>target.len // width < values.size():
            raise IndexError("Out of bounds on buffer access (axis 0)")
        with nogil:
            if boolean:
                export_mask(values, <uint8_t*>target.buf)
            else:
                export_integer(values, target.buf, width, swapped)
    finally:
        PyBuffer_Release(&target)
    stream_release64(values)
    return out


cdef object _p5_take_mask(vector[int64_t]& values, bint retain):
    if retain:
        return _p5_result(take_mask(values), True)
    return _p5_take_as(values, bool)


cdef object _p5_take_flags(vector[uint8_t]& flags, bint retain=False):
    """Move a byte mask and expose it with the boolean column kind."""
    if not retain and flags.empty():
        return np.empty(0, dtype=bool)
    return _p5_result(take_flags(flags), retain)


def port_p5_components(a, b, int64_t nodes, int64_t offset_b=0,
                       bint active_only=False, bint dense=True, int threads=0, *, bint _retain=False):
    """Label an edge list with the net join's union-find.

    Returns
    -------
    tuple
        Labels and component count; isolated nodes are optional.
    """
    if nodes < 0:
        raise ValueError("components: negative node count")
    cdef _P5Input av = _p5_array(a, "a", True), bv = _p5_array(b, "b", True)
    if av.column.view.size() != bv.column.view.size():
        raise ValueError("components: endpoint column lengths differ")
    cdef int64_t[::1] dest
    cdef int64_t* data = NULL
    cdef TypedSpan labels
    if _retain:
        labels = component_labels(nodes, data)
    else:
        out = np.empty(nodes, dtype=np.int64)
        dest = out
        if dest.shape[0] < nodes:
            raise IndexError("Out of bounds on buffer access (axis 0)")
        if nodes:
            data = &dest[0]
    cdef int64_t count
    with nogil:
        count = p5_components(av.column.view, bv.column.view, nodes, offset_b,
                              active_only, dense, threads, data)
    return (numpy_column_v1(None, labels) if _retain else out), count


def port_p5_pairs_ptr(a, b, int64_t nodes, *, bint _retain=False):
    """Validate and cast sorted pairs to CSR offsets.

    Returns
    -------
    array
        Offsets; edge columns remain owned by the caller.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_pairs_ptr(av, bv, nodes)
    return _p5_take(out, _retain)


def port_p5_group_csr(labels, int64_t groups, *, bint _retain=False):
    """Stable counting sort of nodes by label.

    Returns
    -------
    tuple
        Group offsets and members.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View lv = _p5_column(labels, hold)
    cdef vector[int64_t] ptr, members
    with nogil:
        p5_group_csr(lv, groups, ptr, members)
    return _p5_take(ptr, _retain), _p5_take(members, _retain)


def port_p5_segment(ptr, values, bint maximum=False, int64_t fill=9223372036854775807, *, bint _retain=False):
    """Reduce a whole column by CSR segments.

    Returns
    -------
    array
        One integer value per segment.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(ptr, hold), vv = _p5_column(values, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_segment(pv, vv, maximum, fill)
    return _p5_take(out, _retain)


def port_p5_dominators(parent, child, level, int64_t root, *, bint _retain=False):
    """Build the immediate dominator tree of a placement DAG.

    Returns
    -------
    tuple
        Immediate dominator and tree depth per cell.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(parent, hold), cv = _p5_column(child, hold)
    cdef P5View lv = _p5_column(level, hold)
    cdef vector[int64_t] idom, depth
    with nogil:
        p5_dominators(pv, cv, lv, root, idom, depth)
    return _p5_take(idom, _retain), _p5_take(depth, _retain)


def port_p5_lca(a, b, idom, depth, *, bint _retain=False):
    """Find common dominators for entire columns of cell pairs.

    Returns
    -------
    array
        A cell per pair.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_lca(av, bv, iv, dv)
    return _p5_take(out, _retain)


def port_p5_group_dominators(ptr, cells, idom, depth, *, bint _retain=False):
    """Reduce each member group to its common dominator.

    Returns
    -------
    array
        A cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(ptr, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_group_dominators(pv, cv, iv, dv)
    return _p5_take(out, _retain)


def port_p5_combine_dominators(gid, cells, int64_t groups, idom, depth, *, bint _retain=False):
    """Fold additional cell constraints into group dominators.

    Returns
    -------
    array
        A cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View gv = _p5_column(gid, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_combine_dominators(gv, cv, groups, iv, dv)
    return _p5_take(out, _retain)


def port_p5_interaction_groups(a, b, int64_t nodes, level=None, cell=None,
                               top=None, cell_level=None, idom=None, depth=None,
                               int threads=0, *, bint _retain=False):
    """Build the complete interaction partition in one compiled call.

    Returns
    -------
    dict
        Adjacency, partition, and optional group frames.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef P5View lv = _p5_column(level, hold), cv = _p5_column(cell, hold)
    cdef P5View clv = _p5_column(cell_level, hold), iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef bint hl = level is not None, hc = cell is not None and top is not None
    cdef bint hcl = cell_level is not None
    cdef int64_t top_id = 0 if top is None else top
    cdef P5GraphResult out
    with nogil:
        out = p5_interaction_groups(av, bv, nodes, lv, cv, top_id, clv, iv, dv,
                                     hl, hc, hcl, threads)
    return {"indptr": _p5_take(out.indptr, _retain),
            "indices": _p5_take(out.indices, True) if _retain else b,
            "group_ptr": _p5_take(out.ptr, _retain), "members": _p5_take(out.members, _retain),
            "group_of": _p5_take(out.labels, _retain),
            "top_cell": _p5_take(out.top_cell, _retain) if hc else None,
            "top_level": _p5_take(out.top_level, _retain) if hl or (hc and hcl) else None}


def port_p5_sparse_graph(row, col, int64_t nodes, *, bint _retain=False):
    """Build a duplicate-counting CSR in C++.

    Returns
    -------
    tuple
        Offsets, column indices, and integer multiplicities.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View rv = _p5_column(row, hold), cv = _p5_column(col, hold)
    cdef P5SparseGraph out
    with nogil:
        out = p5_sparse_graph(rv, cv, nodes)
    return _p5_take(out.ptr, _retain), _p5_take(out.indices, _retain), _p5_take(out.data, _retain)


def port_p5_graph_depth(child, parent, int64_t nodes, roots, *, bint _retain=False):
    """Breadth-first hierarchy depths from selected tops.

    Returns
    -------
    array
        Depth per cell, -1 when unreachable.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View cv = _p5_column(child, hold), pv = _p5_column(parent, hold)
    cdef P5View rv = _p5_column(roots, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_graph_depth(cv, pv, nodes, rv)
    return _p5_take(out, _retain)


def port_p5_ring_starts(sizes, *, bint _retain=False):
    """Compute checked ring offsets in C++.

    Returns
    -------
    array
        One more offset than rings.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sv = _p5_column(sizes, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_starts(sv)
    return _p5_take(out, _retain)


def port_p5_take_rings(x, y, sizes, ids, int threads=0, *, bint _retain=False):
    """Gather whole rings in the supplied row order.

    Returns
    -------
    tuple
        X, Y and sizes columns.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), iv = _p5_column(ids, hold)
    cdef P5Rings out
    with nogil:
        out = p5_take_rings(xv, yv, sv, iv, threads)
    return _p5_take(out.x, _retain), _p5_take(out.y, _retain), _p5_take(out.sizes, _retain)


def port_p5_ring_areas(x, y, sizes, int threads=0, *, bint _retain=False):
    """Measure ring areas with exact wide integer products.

    Returns
    -------
    array
        Floored absolute shoelace area per ring.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_areas(xv, yv, sv, threads)
    return _p5_take(out, _retain)


def port_p5_rows_and_forks(labels, source, int64_t rows, bint force=False, *, bint _retain=False):
    """Map copy labels to stored rows and detect torn rows.

    Returns
    -------
    tuple
        Last-copy label and split flag per stored row.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View lv = _p5_column(labels, hold), sv = _p5_column(source, hold)
    cdef vector[int64_t] out
    cdef vector[uint8_t] split
    with nogil:
        out = p5_rows_and_forks(lv, sv, rows, force, split)
    return _p5_take(out, _retain), _p5_take_flags(split, _retain)


def port_p5_first_ring_order(roots, new_roots, int64_t groups, *, bint _retain=False):
    """Number merged components by first global ring.

    Returns
    -------
    array
        Dense rank per component.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View rv = _p5_column(roots, hold), nv = _p5_column(new_roots, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_first_ring_order(rv, nv, groups)
    return _p5_take(out, _retain)


cdef P5Fraction _p5_fraction(value):
    cdef P5Fraction out
    out.numerator = str(value.numerator).encode("ascii")
    out.denominator = str(value.denominator).encode("ascii")
    try:
        out.value = float(value)
    except OverflowError:
        out.value = float("inf") if value.numerator >= 0 else -float("inf")
    return out


cdef P5Operand _p5_operand(spec):
    cdef P5Operand out
    out.area = _p5_copy(spec[0])
    out.perimeter = _p5_copy(spec[1])
    out.af = _p5_fraction(spec[2])
    out.pf = _p5_fraction(spec[3])
    return out


cdef vector[P5Diode] _p5_diodes(specs):
    cdef vector[P5Diode] out
    cdef P5Diode diode
    for area, factor in specs:  # loop-ok: argument specs
        diode.area = _p5_copy(area)
        diode.factor = _p5_fraction(factor)
        out.push_back(move(diode))
    return out


def port_p5_antenna_verdict(ratio, gate, metal, diodes, int64_t dbu, int threads=0, *, bint _retain=False):
    """Decide a whole antenna column using exact rational integers in C++.

    Returns
    -------
    array
        Boolean violation per net.
    """
    cdef P5Fraction r = _p5_fraction(ratio)
    cdef P5Operand g = _p5_operand(gate), m = _p5_operand(metal)
    cdef vector[P5Diode] d = _p5_diodes(diodes)
    cdef vector[int64_t] out
    with nogil:
        out = p5_antenna_verdict(r, g, m, d, dbu, threads)
    return _p5_take_mask(out, _retain)


cdef vector[P5ValueColumn] _p5_antenna_columns(ratio, gate, metal, diodes, int64_t dbu, selected) except *:
    cdef P5Fraction r = _p5_fraction(ratio)
    cdef P5Operand g = _p5_operand(gate), m = _p5_operand(metal)
    cdef vector[P5Diode] d = _p5_diodes(diodes)
    cdef list hold = []
    cdef P5View ids = _p5_column(selected, hold)
    cdef bint has_selected = selected is not None
    cdef vector[P5ValueColumn] out
    with nogil:
        out = p5_antenna_values(r, g, m, d, dbu, ids, has_selected)
    return out


cdef class _P5AntennaTable:
    def properties(self, net, keys=None):
        """Write the final per-ring columns directly into the result's native store."""
        from davinci._port_p5_cmds import host
        cdef NumericProps out = P2Props(len(net))
        cdef list hold
        cdef P5View rows, mask, lookup
        cdef vector[int64_t] positions
        cdef size_t i, slot
        for i in range(self.columns.size()):  # loop-ok: property columns
            hold = []
            rows = _p5_column(host(net), hold)
            lookup = _p5_column(host(keys), hold)
            mask = _p5_column(self.masks[i], hold)
            if keys is not None:
                positions = p5_lookup_keys(lookup, rows)
            else:
                positions = rows.widened()
            rows = _p5_of(positions)
            check_property_rows(rows, mask.size())
            if rows.size() != <size_t>out.size:
                raise ValueError("a property column has one value per row")
            name = self.columns[i].name.decode("utf-8")
            slot = out._allocate_slot(name, self.columns[i].textual)
            if self.columns[i].textual:
                property_text(self.columns[i].text, mask, rows,
                              out._store.text[slot], out._store.present[slot])
            else:
                out._store.numbers[slot].resize(rows.size())
                property_numbers(self.columns[i].values.data(), mask, rows, out._store.numbers[slot].data())
        return out


def _p5_antenna_table(ratio, gate, metal, diodes, int64_t dbu):
    """Hold generated numbers and UTF-8 until the result's ring IDs are available."""
    cdef _P5AntennaTable table = _P5AntennaTable.__new__(_P5AntennaTable)
    table.columns = _p5_antenna_columns(ratio, gate, metal, diodes, dbu, None)
    table.masks = [_p5_take_mask(table.columns[i].present, True) for i in range(table.columns.size())]
    return table


def port_p5_antenna_values(ratio, gate, metal, diodes, int64_t dbu, selected=None):
    """Compute antenna report values with the reference's double order.

    Returns
    -------
    dict
        Property names to value and presence columns.
    """
    cdef vector[P5ValueColumn] out = _p5_antenna_columns(ratio, gate, metal, diodes, dbu, selected)
    cdef size_t i
    cdef P5Value text
    result = {}
    for i in range(out.size()):  # loop-ok: property columns
        if out[i].textual:
            text.textual = True
            text.strings.swap(out[i].text)
            column = _p5_value_array(text)
        else:
            column = _copy_double(out[i].values)
        result[out[i].name.decode("utf-8")] = (column, _p5_take_as(out[i].present, bool))
    return result


def port_p5_extend_components(old_dense, old_bounds, int64_t old_nets, sub,
                               sub_layers, sub_starts, new_counts, int threads=0, *, bint _retain=False):
    """Extend a stack's component labels without Python graph operations.

    Returns
    -------
    tuple
        All-copy labels, earlier-net remap, and net count.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View od = _p5_column(old_dense, hold), ob = _p5_column(old_bounds, hold)
    cdef P5View sv = _p5_column(sub, hold), sl = _p5_column(sub_layers, hold)
    cdef P5View ss = _p5_column(sub_starts, hold), nc = _p5_column(new_counts, hold)
    cdef P5ExtensionResult out
    with nogil:
        out = p5_extend_components(od, ob, old_nets, sv, sl, ss, nc, threads)
    return _p5_take(out.labels, _retain), _p5_take(out.remap, _retain), out.groups


cdef P5View _p5_graph_endpoint(object value, list hold, CheckedView* pin) except *:
    if not isinstance(value, _PinnedColumn):
        return _p5_column(value, hold)
    cdef _PinnedColumn endpoint = value
    pin[0] = endpoint.span.view(ColumnKind.Int64, sizeof(int64_t), 0, endpoint.span.length())
    if pin[0].stride != 1:
        raise ValueError("Buffer not C contiguous.")
    return P5View(<const int64_t*>pin[0].data, pin[0].length)


cdef class PortP5CellGraph:
    """The layout's native CSR, with NumPy buffer accessors.

    Parameters
    ----------
    row, col : array
        Child and parent cells per edge; duplicate edges add multiplicity.
    nodes : int
        Cell count.
    """

    def __cinit__(self):
        self._graph = make_shared[P5SparseGraph]()

    def __init__(self, row, col, int64_t nodes):
        cdef list hold = []  # the input arrays, alive for the compiled call
        cdef CheckedView row_pin, col_pin
        cdef P5View rv = _p5_graph_endpoint(row, hold, &row_pin)
        cdef P5View cv = _p5_graph_endpoint(col, hold, &col_pin)
        cdef shared_ptr[P5SparseGraph] graph
        try:
            with nogil:
                graph = hold_graph(p5_sparse_graph(rv, cv, nodes))
        except:
            self._nodes = nodes
            raise
        self._nodes = nodes
        self._graph = move(graph)

    @property
    def shape(self):
        return self._nodes, self._nodes

    @property
    def dtype(self):
        return np.dtype(np.int64)

    @property
    def nnz(self):
        return self._graph.get().indices.size()

    @property
    def indptr(self):
        return _p5_result(graph_span(self._graph, self._graph.get().ptr), False)

    @property
    def indices(self):
        return _p5_result(graph_span(self._graph, self._graph.get().indices), False)

    @property
    def data(self):
        return _p5_result(graph_span(self._graph, self._graph.get().data), False)

    def toarray(self):
        cdef shared_ptr[P5SparseGraph] graph = self._graph
        cdef int64_t nodes = self._nodes
        cdef vector[int64_t] values
        with nogil:
            values = p5_sparse_dense(graph.get()[0], nodes)
        return _p5_take(values).reshape(nodes, nodes)

    def tocsr(self):
        return self

    def tocoo(self):
        from types import SimpleNamespace
        cdef shared_ptr[P5SparseGraph] graph = self._graph
        cdef int64_t nodes = self._nodes
        cdef vector[int64_t] rows
        with nogil:
            rows = p5_sparse_rows(graph.get()[0])
        if type(self) is not PortP5CellGraph:
            return SimpleNamespace(row=_p5_take(rows), col=self.indices, data=self.data,
                                   nnz=self.nnz, shape=self.shape, dtype=self.dtype)
        return SimpleNamespace(row=_p5_take(rows),
                               col=_p5_result(graph_span(graph, graph.get().indices), False),
                               data=_p5_result(graph_span(graph, graph.get().data), False),
                               nnz=graph.get().indices.size(), shape=(nodes, nodes), dtype=self.dtype)

    def __ne__(self, PortP5CellGraph other):
        cdef PortP5CellGraph out = PortP5CellGraph.__new__(PortP5CellGraph)
        if other is None:
            return NotImplemented
        cdef shared_ptr[P5SparseGraph] left = self._graph, right = other._graph
        out._nodes = self._nodes
        with nogil:
            out._graph = hold_graph(p5_sparse_compare(left.get()[0], right.get()[0]))
        return out


def port_p5_net_geometry(x, y, sizes, net, int64_t nets, bint perimeter=True,
                         bint geometry=True, int threads=0, bint own=False, wanted=None):
    """Merge and measure all net components in one compiled call.

    Parameters
    ----------
    wanted : array, optional
        One flag a net: only the flagged nets are merged and measured (the
        others' totals are zero). None merges every net.

    Returns
    -------
    tuple
        Ring stream, net per ring, area per net, perimeter per net.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), nv = _p5_column(net, hold)
    cdef P5View wv = _p5_column(wanted, hold)
    if wanted is not None and <int64_t>wv.size() != nets:
        raise ValueError("nets: the wanted mask needs one flag a net")
    cdef P5NetGeometry out
    with nogil:
        if wanted is None:
            out = p5_net_geometry(xv, yv, sv, nv, nets, perimeter, geometry, threads)
        else:
            out = p5_net_geometry_of(xv, yv, sv, nv, nets, wv, perimeter, geometry, threads)
    if own:
        return PortP5Geometry.wrap(move(out))
    return ((_p5_take(out.rings.x), _p5_take(out.rings.y), _p5_take(out.rings.sizes)),
            _p5_take(out.net), _p5_take(out.area), _p5_take(out.boundary))


def port_p5_gather(values, indices, *, bint _retain=False):
    """Gather an integer column in C++.

    Returns
    -------
    array
        Selected values.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold), iv = _p5_column(indices, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_gather(vv, iv)
    return _p5_take(out, _retain)


def port_p5_net_remap(int64_t nets, groups, int threads=0, *, bint _retain=False):
    """Join declared net-id groups to their smallest roots.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef NetGroups admitted
    cdef list hold = []
    cdef vector[int64_t] out
    for group in groups:  # loop-ok: declarations
        admitted.begin_group()
        admitted.append(_p5_column(group, hold))
        hold.clear()
    with nogil:
        out = admitted.remap(nets, threads)
    return _p5_take(out, _retain)


def port_p5_nonzero(values, *, bint _retain=False):
    """Select nonzero rows of a compiled result column.

    Returns
    -------
    array
        Row indices.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_nonzero(vv)
    return _p5_take(out, _retain)


def port_p5_ring_order(x, y, sizes, frame, *, bint _retain=False):
    """Sort ring rows by frame and bounding box in C++.

    Returns
    -------
    array
        Stable row order.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), fv = _p5_column(frame, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_order(xv, yv, sv, fv)
    return _p5_take(out, _retain)


def port_p5_join_columns(int64_t nets, groups, int threads=0, *, bint _retain=False):
    """Join global declarations over whole layer columns.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef NetGroups admitted
    cdef list hold = []
    cdef vector[int64_t] out
    for group in groups:  # loop-ok: declarations
        admitted.begin_group()
        for column in group:  # loop-ok: layer columns
            admitted.append(_p5_column(column, hold))
            hold.clear()
    with nogil:
        out = admitted.remap(nets, threads)
    return _p5_take(out, _retain)


from libcpp.map cimport map as cppmap


cdef void _p5_expr(node, P5Expr& out) except *:
    kind = node[0]
    out.kind = kind.encode("utf-8")
    children = ()
    if kind == "num":
        out.number = node[1]
    elif kind in ("str", "name"):
        out.text = node[1].encode("utf-8")
    elif kind == "seq":
        children = node[1]
    elif kind in ("var", "un", "bin", "call"):
        out.text = node[1].encode("utf-8")
        children = node[2] if kind == "call" else node[2:]
    elif kind == "if":
        children = node[1:]
    elif kind == "attr":
        out.text = node[2].encode("utf-8")
        children = (node[1],)
    else:
        raise ValueError("expression: unsupported syntax node")
    for child in children:  # loop-ok: syntax nodes
        _p5_expr(child, out.append())


cdef void _p5_real_pin(_PinnedColumn token, CheckedView& pin, P8Column& source) except *:
    pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
    source.data = pin.data
    source.size = pin.length
    source.stride = pin.stride * <ptrdiff_t>pin.width
    source.type = _pin_buffer_types[<int>pin.kind]


cdef P5Value _p5_value(value):
    cdef P5Value out
    cdef CheckedView pin
    cdef P8Column source
    cdef const double[::1] numeric
    cdef list hold = []
    if isinstance(value, str):
        out.textual = True
        out.strings.push_back(value.encode("utf-8"))
        return out
    if isinstance(value, _PinnedColumn):
        _p5_real_pin(value, pin, source)
    else:
        arr = np.asarray(value)
        if arr.ndim > 1:
            raise ValueError("expression variable must be scalar or one-dimensional")
        if arr.ndim == 1 and arr.dtype.isnative and arr.dtype.name in _P8_TYPES:
            source = _p8_column(arr, hold)
        else:
            numeric = np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
            prepare_numbers(&numeric[0] if numeric.shape[0] else NULL, NULL, numeric.shape[0], out.numbers)
            return out
    # Snapshot borrowed inputs before admitting the next variable.
    import_variable(source, out)
    return out


cdef object _p5_value_array(const P5Value& value):
    cdef double[::1] dest
    if not (value.object_kind or value.textual):
        out = np.empty(value.numbers.size(), dtype=np.float64)
        dest = out
        if <size_t>dest.shape[0] < value.numbers.size():
            raise IndexError("Out of bounds on buffer access (axis 0)")
        if not value.numbers.empty():
            memcpy(&dest[0], value.numbers.data(), value.numbers.size() * sizeof(double))
        return out
    out = np.empty(value.strings.size(), dtype=object)
    export_expression_objects(value, out, type(out) is np.ndarray)
    return out


cdef class _P5WrittenColumn:
    pass


def _p5_put_written(store, name, column):
    """Publish in program order, allowing foreign stores to inspect each array."""
    cdef NumericProps target
    cdef _P5WrittenColumn held
    cdef size_t size
    if type(column) is not _P5WrittenColumn:
        return store.put(name, column)
    held = column
    if type(store) is not NumericProps and type(store) is not P2Props:
        return store.put(name, _p5_value_array(held.value))
    target = store
    if held.value.object_kind and (target._foreign is not None or type(name) is not str):
        return store.put(name, _p5_value_array(held.value))
    size = held.value.strings.size() if held.value.textual else held.value.numbers.size()
    if size != <size_t>target.size:
        raise ValueError("a property column has one value per row")
    cdef vector[double] numbers
    cdef vector[string] texts
    cdef vector[uint8_t] valid
    if not prepare_written(held.value, numbers, texts, valid):
        raise AttributeError("'float' object has no attribute 'encode'")
    target._replace_column(name, numbers, texts, valid, held.value.textual or held.value.object_kind)


from cython.operator cimport preincrement


def port_p5_evaluate_nets(tree, net, area, boundary, secondary, int64_t dbu,
                          variables=None, *, bint _retain=False, bint _retain_skip=False):
    """Execute a parsed net program over whole compiled columns.

    Returns
    -------
    tuple
        Written property columns and the skip mask.
    """
    cdef P5Expr program
    _p5_expr(tree, program)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View nv = _p5_column(net, hold), av = _p5_column(area, hold), bv = _p5_column(boundary, hold)
    cdef vector[P5NetMeasure] measures
    cdef P5NetMeasure measure
    cdef cppmap[string, P5Value] params
    cdef P5ExpressionResult out
    cdef cppmap[string, P5Value].iterator entry
    cdef P5Value* result
    cdef _P5WrittenColumn held
    for name, totals in secondary.items():  # loop-ok: secondary layers
        measure.name = str(name).encode("utf-8")
        measure.area = _p5_copy(totals[0])
        measure.boundary = _p5_copy(totals[1])
        measures.push_back(move(measure))
    for name, value in (variables or {}).items():  # loop-ok: arguments
        params[str(name).encode("utf-8")] = _p5_value(value)
    with nogil:
        out = p5_evaluate_nets(program, nv, av, bv, measures, dbu, params)
    written = {}
    entry = out.written.begin()
    while entry != out.written.end():  # loop-ok: property columns
        result = &deref(entry).second
        if _retain and (not (result.textual or result.object_kind) or valid_text(result.strings)):
            held = _P5WrittenColumn.__new__(_P5WrittenColumn)
            held.value = move(result[0])
            value = held
        else:
            value = _p5_value_array(result[0])
        written[deref(entry).first.decode("utf-8")] = value
        preincrement(entry)
    return written, _p5_take_mask(out.skipped, _retain_skip)


def port_p5_property_rows(column, present, net, keys=None):
    """Wrap selected native property values as final output columns.

    Returns
    -------
    array
        Per-ring numeric or text values, with absent entries blanked.
    """
    cdef CheckedView pin
    cdef P8Column source
    cdef bint pinned = isinstance(column, _PinnedColumn)
    if pinned:
        _p5_real_pin(column, pin, source)
    else:
        arr = np.asarray(column)
    cdef list hold = []
    cdef _P5Input selection
    cdef P5View ids
    if net is not None:
        selection = _p5_array(net)
        ids = selection.column.view
    cdef P5View kv = _p5_column(keys, hold)
    cdef P5View mask = _p5_column(present, hold)
    cdef const double[::1] numeric
    cdef const double* numbers = NULL
    cdef P5Value snapshot
    cdef double[::1] dest
    cdef object[:] texts, target
    cdef vector[int64_t] looked
    if keys is not None:
        with nogil:
            looked = p5_lookup_keys(kv, ids)
        ids = _p5_of(looked)
    elif net is not None:
        selection.column.snapshot()
        ids = selection.column.view
    if pinned:
        if <size_t>source.size != mask.size():
            raise ValueError("property: value and presence column lengths differ")
    elif arr.ndim != 1 or arr.shape[0] != mask.size():
        raise ValueError("property: value and presence column lengths differ")
    check_property_rows(ids, mask.size())
    if not pinned and arr.dtype.kind in ("O", "U", "S"):
        texts = np.ascontiguousarray(arr, dtype=object)
        out = np.empty(ids.size(), dtype=object)
        target = out
        gather_property_objects(texts, mask, ids, target)
    else:
        if not pinned:
            if arr.dtype == np.float64 and arr.flags.c_contiguous:
                # The public conversion borrowed this array across output allocation.
                numeric = arr
                numbers = &numeric[0] if numeric.shape[0] else NULL
            elif arr.dtype.isnative and arr.dtype.name in _P8_TYPES:
                # Snapshot before the output allocator can run caller code.
                import_variable(_p8_column(arr, hold), snapshot)
                numbers = snapshot.numbers.data()
            else:
                numeric = np.ascontiguousarray(arr, dtype=np.float64)
                numbers = &numeric[0] if numeric.shape[0] else NULL
        out = np.empty(ids.size(), dtype=np.float64)
        dest = out
        if <size_t>dest.shape[0] < ids.size():
            raise IndexError("Out of bounds on buffer access (axis 0)")
        if ids.size():
            with nogil:
                if pinned:
                    gather_property_numbers(source, mask, ids, &dest[0])
                else:
                    property_numbers(numbers, mask, ids, &dest[0])
    return out


def port_p5_same_rings(a, b):
    """Compare complete ring streams in C++.

    Returns
    -------
    bool
        True when the streams have identical rows and vertices.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View ax = _p5_column(a[0], hold), ay = _p5_column(a[1], hold), az = _p5_column(a[2], hold)
    cdef P5View bx = _p5_column(b[0], hold), by = _p5_column(b[1], hold), bz = _p5_column(b[2], hold)
    cdef cppbool result
    with nogil:
        result = p5_same_rings(ax, ay, az, bx, by, bz)
    return result


cdef vector[string] _p5_names(values) except *:
    cdef const vector[string]* native = _retained_text(values)
    if native != NULL:
        return native[0]
    return import_names(values or ())


cdef vector[P5NameRule] _p5_name_rules(rules, bint implicit):
    if type(rules) is _ConnectRules:
        return (<_ConnectRules>rules).snapshot()
    cdef vector[P5NameRule] out
    cdef P5NameRule rule
    for cell, names in rules:  # loop-ok: declarations
        rule.has_cell = cell is not None
        rule.cell = str(cell).encode("utf-8") if cell is not None else b""
        rule.names = _p5_names([names] if implicit else names)
        out.push_back(move(rule))
    return out


def port_p5_name_remap(int64_t nets, columns, implicit, explicit, top, int threads=0, *, bint _retain=False):
    """Apply implicit and explicit joins over complete label columns.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef vector[P5NamedColumn] names
    cdef P5NamedColumn column
    cdef PortP5TextColumn owner
    cdef list owners = []
    cdef vector[P5NameRule] ir = _p5_name_rules(implicit, True), er = _p5_name_rules(explicit, False)
    cdef string top_name = str(top).encode("utf-8")
    cdef vector[int64_t] out
    for strings, labels in columns:  # loop-ok: text layers
        if isinstance(strings, PortP5TextColumn):
            owner = strings
        else:
            owner = PortP5TextColumn.wrap(_p5_names(strings))
        owners.append(owner)
        column.borrow_names(owner._data)
        column.labels = _p5_copy(labels)
        names.push_back(move(column))
    with nogil:
        out = p5_name_remap(nets, names, ir, er, top_name, threads)
    return _p5_take(out, _retain)


def port_p5_text_markers(x, y, *, bint _retain=False):
    """Make two-dbu square markers around placed label points.

    Returns
    -------
    tuple
        Marker ring stream.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5Rings out
    with nogil:
        out = p5_text_markers(xv, yv)
    return _p5_take(out.x, _retain), _p5_take(out.y, _retain), _p5_take(out.sizes, _retain)


def _p5_placed_texts(array, source):
    """Gather immutable reader labels or snapshot the exposed list before source admission."""
    cdef _PinnedLabels names = _pinned_source(array)
    if names is None:
        return port_p5_take_texts(array.text, source, own=True)
    cdef list hold = []
    cdef P5View src = _p5_column(source, hold)
    cdef const vector[string]* data = names.labels
    cdef vector[string] out
    with nogil:
        out = p5_take_texts(data[0], src)
    return PortP5TextColumn.wrap(move(out))


def port_p5_take_texts(names, source, bint own=False):
    """Expose placed label strings in the same order as their markers.

    Returns
    -------
    list
        Output string interface.
    """
    cdef vector[string] values, out
    cdef const vector[string]* data = _retained_text(names)
    if data == NULL:
        values = import_names(names or ())
        data = &values
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View src = _p5_column(source, hold)
    with nogil:
        out = p5_take_texts(data[0], src)
    if own:
        return PortP5TextColumn.wrap(move(out))
    return export_names(out)


def port_p5_keep_rows(skip, *, bint _retain=False):
    """Return rows retained by a compiled skip mask.

    Returns
    -------
    array
        Kept row ids.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sv = _p5_column(skip, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_keep_rows(sv)
    return _p5_take(out, _retain)


def port_p5_carry_totals(values, remap, int64_t nets, *, bint _retain=False):
    """Carry exact totals through an incremental extraction's net join.

    Returns
    -------
    array
        Per-net integer totals.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold), rv = _p5_column(remap, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_carry_totals(vv, rv, nets)
    return _p5_take(out, _retain)


def port_p5_group_union_calls():
    """Return the union / coverage engine calls merge_groups made since load -- scaling tests."""
    return p5_group_union_calls()


def port_p5_interaction_map(dict hier, dict rows, int64_t top, int64_t halo=0,
                            int threads=0, PlacementTable placements=None, side=None, *, bint _native_frames=False):
    """Find hierarchical pairs, lattice contacts and relative frames in C++.

    Returns
    -------
    tuple or None
        Pair columns, lattice columns and frame CSR; None for a refused map.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView r = _rows_view(rows, keep)
    cdef CSharedPlacements shared
    cdef P5InteractionMap out
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sides = _p5_column(side, hold)
    if side is not None and len(side) != len(rows["sizes"]):
        raise ValueError("interaction map: side column length differs from rows")
    if placements is not None:
        shared = placements._impl
    if halo < 0:
        raise ValueError("halo must be a non-negative dbu distance")
    with nogil:
        out = p5_interaction_map(h, r, top, halo, threads, shared, sides)
    return _p5_map_result(out, _p3_original_dtype(_p5_column_argument(rows["x"])), _native_frames)


cdef object _p5_frame_reals(vector[double]& values, bint native):
    return _p5_result(take_result(values), False) if native else _copy_double(values)


cdef object _p5_map_result(P5InteractionMap& out, object width, bint native):
    if out.refused:
        return None
    angles = _p5_frame_reals(out.angle, native)
    return ((_p5_take(out.first), _p5_take(out.second)),
            (_p5_take(out.lp), _p5_take(out.lq), _p5_take(out.la),
             _p5_take(out.lc), _p5_take(out.lr), _p5_take(out.lcell)),
            {"ptr": _p5_take(out.ptr), "angle": angles,
             "mag": _p5_frame_reals(out.mag, native) if out.mag.size() else facade_sequence(len(angles), "float64", 1),
             "mirror": _p5_take_as(out.mirror, bool),
             "dx": _p5_take_as(out.dx, width),
             "dy": _p5_take_as(out.dy, width)})


def port_p5_raise_groups(top_cell, group_of, first, second, cells, idom, depth, *, bint _retain=False):
    """Raise group frames to every lattice contact's common ancestor.

    Returns
    -------
    array
        One resolution cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View tv = _p5_column(top_cell, hold), gv = _p5_column(group_of, hold)
    cdef P5View fv = _p5_column(first, hold), sv = _p5_column(second, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_raise_groups(tv, gv, fv, sv, cv, iv, dv)
    return _p5_take(out, _retain)


def port_p5_merge_groups(x, y, sizes, pid, group_of, top_cell, ident,
                         selected=None, int64_t overlap=1, int threads=0):
    """Merge lifted rows per interaction group in compiled columns.

    Returns
    -------
    dict
        Ring coordinates, sizes, frame variants and group ids.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold), sv = _p5_column(sizes, hold)
    cdef P5View pv = _p5_column(pid, hold), gv = _p5_column(group_of, hold), tv = _p5_column(top_cell, hold)
    cdef P5View iv = _p5_column(ident, hold), selectedv = _p5_column(selected, hold)
    cdef bint has_selection = selected is not None, narrow = _p3_original_dtype(_p5_column_argument(x)) == np.int32
    cdef P5GroupGeometry out
    with nogil:
        out = p5_merge_groups(xv, yv, sv, pv, gv, tv, iv, selectedv, has_selection, overlap, threads, narrow)
    if out.refused:
        return None
    return {"x": _p5_take(out.rings.x), "y": _p5_take(out.rings.y), "sizes": _p5_take(out.rings.sizes),
            "group": _p5_take(out.group), "cell_trans_id": _p5_take(out.variant)}


def port_p5_all_equal(values, int64_t value):
    """Test an entire integer column against one value in C++.

    Returns
    -------
    bool
        Whether every item equals the scalar.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef cppbool result
    with nogil:
        result = p5_all_equal(vv, value)
    return result


cdef P5Words _p5_words(const int64_t[::1] values) noexcept nogil:
    return P5Words(&values[0] if values.shape[0] else NULL, values.shape[0])


cdef bint _p5_within(const int64_t[::1] values, int64_t low, int64_t high):
    with nogil:
        return p5_in_range(_p5_words(values), low, high)


cdef void _p5_check_net_sizes(const int64_t[::1] sizes, int64_t vertices) except *:
    with nogil:
        p5_net_sizes(_p5_words(sizes), vertices)


def port_p5_ring_count(host):
    """Sum admitted layer lengths for the device budget, before stack validation."""
    cdef vector[int64_t] lengths
    for stream in host:
        lengths.push_back(stream[2].shape[0])
    cdef pair[uint64_t, uint64_t] count = p5_ring_count(lengths)
    return (int(count.first) << 64) + int(count.second)


def _p5_bounds_counts(bounds):
    """Use wide Python subtraction for exotic bounds or a difference outside int64."""
    cdef list keep = []
    cdef vector[int64_t] counts
    if (type(bounds) is np.ndarray and bounds.ndim == 1 and bounds.dtype in (np.int32, np.uint32, np.int64)
            and bounds_counts(_p8_column(bounds, keep), counts)):
        return <list>counts
    return [int(b) - int(a) for a, b in zip(bounds[:-1], bounds[1:])]


cdef bint _p5_int_key(key):
    return type(key) is int and -0x8000000000000000 <= key <= INT64_MAX


cdef bint _p5_pair_keys(pairs, vector[int64_t]& keys) except *:
    if type(pairs) not in (tuple, list):
        return False
    for pair in pairs:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            return False
        for key in pair:
            if not _p5_int_key(key):
                return False
            keys.push_back(key)
    return True


def _p5_involved(pairs):
    """Preserve the first equal key object passed to each stream reader."""
    cdef vector[int64_t] keys, order
    cdef int64_t pos
    if not _p5_pair_keys(pairs, keys) or not first_key_positions(keys, order):
        return None
    return [pairs[pos // 2][pos % 2] for pos in order]


def _p5_local_links(involved, pairs):
    """Read the declarations again after all stream callbacks have finished."""
    cdef vector[int64_t] keys, endpoints, positions
    cdef size_t i
    if all(_p5_int_key(k) for k in involved) and _p5_pair_keys(pairs, endpoints):
        keys = involved
        if local_endpoints(keys, endpoints, positions):
            local_ids = list(range(len(involved)))
            return [(local_ids[positions[i]], local_ids[positions[i + 1]]) for i in range(0, positions.size(), 2)]
    return None


def port_p5_layer_ends(streams, first):
    """Scan ordinary stream lengths. Foreign iterators require ordered Python access."""
    cdef vector[int64_t] lengths, ends
    if type(streams) not in (list, tuple) or type(first) is not int or not 0 <= first <= INT64_MAX:
        return None
    for stream in streams:
        if type(stream) not in (tuple, list) or len(stream) != 3:
            return None
        sizes = stream[2]
        if type(sizes) is PortP5Column:
            lengths.push_back(len(sizes))
            continue
        if type(sizes) is not np.ndarray or not sizes.ndim:
            return None
        lengths.push_back(sizes.shape[0])
    if p5_layer_ends(lengths, first, ends):
        return <list>ends
    return None


def port_p5_stack_rows(labels, source, int64_t rows, bint force):
    """Keep the copy-label view for a split layer, or publish the stored labels."""
    cdef list hold = []
    cdef P5View lv = _p5_column(labels, hold), sv = _p5_column(source, hold)
    cdef vector[int64_t] stored
    cdef vector[uint8_t] flags
    cdef cppbool split
    with nogil:
        split = p5_stack_rows(lv, sv, rows, force, stored, flags)
    return (labels if split else _p5_take(stored)), _p5_take_flags(flags)


cdef bint _p5_stack_array(object value, object dtype):
    if type(value) is PortP5Column:
        return value.dtype == dtype and len(value.shape) == 1
    return type(value) is np.ndarray and value.ndim == 1 and value.dtype == dtype


def port_p5_torn_layers(torn, bounds, Py_ssize_t layers):
    """Select layer IDs without materializing the indices of every split row."""
    cdef list hold = []
    cdef P8Column flags, starts
    cdef vector[int64_t] ids
    if layers <= 0:
        return set()
    if (_p5_stack_array(torn, np.bool_) and _p5_stack_array(bounds, np.int64)
            and len(bounds) > layers):
        flags = _p8_column(torn, hold)
        starts = _p8_column(bounds, hold)
        with nogil:
            ids = p5_torn_layers(flags, starts, layers)
        return set(<list>ids)
    return {k for k in range(layers)
            if len(port_p5_nonzero(torn[int(bounds[k]):int(bounds[k + 1])]))}


def port_p5_torn_sources(sources, torn, counts):
    """Reduce the stored-row flag segments for layers that own a source."""
    cdef list hold = []
    cdef P8Column flags
    cdef vector[int64_t] lengths, ids
    cdef vector[uint8_t] present
    retained = []
    if (type(sources) in (list, tuple) and type(counts) in (list, tuple)
            and _p5_stack_array(torn, np.bool_)):
        for src, n in zip(sources, counts):
            if type(n) is not int or n < 0 or n > INT64_MAX:
                break
            lengths.push_back(n)
            present.push_back(src is not None)
            retained.append(src)
        else:
            flags = _p8_column(torn, hold)
            with nogil:
                ids = p5_torn_source_layers(flags, lengths, present)
            return {k: retained[k] for k in ids}
    # Foreign iterators and slice objects can execute code between layers.
    out, at = {}, 0
    for k, (src, n) in enumerate(zip(sources, counts)):
        if src is not None and not port_p5_all_equal(torn[at:at + n], 0):
            out[k] = src
        at += n
    return out


cdef void _p5_concat_input(vector[P8Column]& views, list hold, object column) except *:
    cdef _P5Input arg
    if column is not None:
        arg = _p5_array(column)
        if arg.column.view.size():
            hold.append(arg)
            views.push_back(arg.column.contiguous)


def port_p5_concat(columns, bint boolean=False, *, bint _retain=False):
    """Marshal several native columns into a single output buffer.

    Returns
    -------
    array
        Concatenated output, with the requested interface dtype.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef vector[P8Column] views
    cdef vector[int64_t] out
    cdef vector[uint8_t] flags
    cdef _P5ColumnTable table = None
    if type(columns) is PortP5Columns:
        table = (<PortP5Columns>columns)._table
    if table is not None and not table.custom_export:
        for entry in table.entries:  # loop-ok: layer columns
            _p5_concat_input(views, hold, table.handle(entry))
    else:
        for column in columns:  # loop-ok: layer columns
            _p5_concat_input(views, hold, column)
    with nogil:
        p5_concat_columns(views, boolean, out, flags)
    return _p5_take_flags(flags, _retain) if boolean else _p5_take(out, _retain)


def port_p5_stack_labels(counts, edges, int threads=0, *, bint _retain=False):
    """Label a stack from declared edge columns in a single C++ call.

    Returns
    -------
    tuple
        One component column per layer and the net count.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View cv = _p5_column(counts, hold)
    cdef vector[P5StackEdge] ev
    cdef P5StackEdge edge
    cdef P5StackLabels out
    cdef size_t i
    for a, b, first, second in edges:  # loop-ok: declared layer pairs
        edge.a, edge.b = a, b
        edge.first, edge.second = _p5_column(first, hold), _p5_column(second, hold)
        ev.push_back(edge)
    with nogil:
        out = p5_stack_components(cv, ev, threads)
    return [_p5_take(out.labels[i], _retain) for i in range(out.labels.size())], out.groups


def port_p5_unique_count(values):
    """Count distinct integer ids in C++.

    Returns
    -------
    int
        Number of distinct values.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef size_t result
    with nogil:
        result = p5_unique_count(vv)
    return result


cdef class _P5Buffer:
    """Interface buffer pinning its owning C++ column."""

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        buffer.buf = self._data
        buffer.obj = self
        buffer.len = self._shape * self._stride
        buffer.readonly = 0
        buffer.itemsize = self._stride
        buffer.format = self._format
        buffer.ndim = 1
        buffer.shape = &self._shape
        buffer.strides = &self._stride
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer* buffer):
        pass


cdef object _p5_buffer_view(object owner, const void* data, size_t count,
                             Py_ssize_t itemsize, bytes fmt):
    cdef _P5Buffer buffer = _P5Buffer.__new__(_P5Buffer)
    buffer._owner = owner
    buffer._data = <void*>data
    buffer._shape = count
    buffer._stride = itemsize
    buffer._format = fmt
    return np.asarray(buffer)


_P5_HELD = (np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.uint32), np.dtype(np.bool_))


cdef object _p5_column_argument(value):
    if type(value) is PortP5Column and (<PortP5Column>value)._token is not None:
        return (<PortP5Column>value)._argument()
    return value


cdef _PinnedColumn _p5_alias_array(arr):
    """Pin the producer allocation, or the lease on a caller-owned buffer."""
    storage = memoryview(arr)
    cdef Py_buffer* buf = PyMemoryView_GET_BUFFER(storage)
    record = _store_column(arr)
    cdef shared_ptr[void] owner
    anchor = None
    if isinstance(record, _RecordColumn):
        owner = (<_RecordColumn>record).handle
        anchor = (<_RecordColumn>record).owner
    else:
        owner = store_exporter_pin(storage)
    cdef ColumnKind kind = <ColumnKind><int>_column_kinds[arr.dtype.name]
    return _formatted_column(anchor, alias_column(owner, buf.buf, buf.shape[0], kind, not buf.readonly),
                             arr.dtype.char.encode("ascii"))


cdef _PinnedColumn _p5_copy_array(arr):
    dtype = arr.dtype
    if dtype not in _P5_HELD:
        _integers("graph column", arr, 1)
        if dtype.kind not in "iu":
            arr = np.ascontiguousarray(arr, dtype=np.int64)
        dtype = np.dtype(np.int64)
    storage = memoryview(arr)
    cdef Py_buffer* buf = PyMemoryView_GET_BUFFER(storage)
    cdef StreamColumn source
    source.data = <const unsigned char*>buf.buf
    source.stride, source.count = buf.strides[0], buf.shape[0]
    source.width, source.is_unsigned = buf.itemsize, arr.dtype.kind in "ub"
    source.swapped = not arr.dtype.isnative
    return _formatted_column(None, copied_column(source, _P8_TYPES[dtype.name]), dtype.char.encode("ascii"))


cdef _PinnedColumn _p5_retain_pin(_PinnedColumn token):
    cdef CheckedView pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
    dtype = _hier_dtypes[<int>pin.kind]
    if dtype in _P5_HELD and (pin.stride == 1 or (pin.stride == 0 and pin.kind == ColumnKind.Int64)):
        return token
    if pin.length and dtype.kind not in "iub":
        raise TypeError(f"ring stream: graph column must hold integers, not {dtype}")
    cdef StreamColumn source
    source.data = <const unsigned char*>pin.data
    source.stride = pin.stride * <ptrdiff_t>pin.width
    source.count, source.width = pin.length, pin.width
    source.is_unsigned = dtype.kind in "bu"
    target = _P8_TYPES[dtype.name] if dtype in _P5_HELD else _P8_TYPES["int64"]
    fmt = _column_format(token) if dtype in _P5_HELD else _numpy_formats[<int>ColumnKind.Int64]
    return _formatted_column(None, copied_column(source, target), fmt)


cdef tuple _p5_retain_input(values):
    cdef TypedSpan sequence
    cdef PortP5Column column
    if type(values) is PortP5Column:
        column = values
        if column._token is not None:
            header = column._header()
            if header is None:
                return _p5_retain_pin(column._token), None
            values = header
    if isinstance(values, _PinnedColumn):
        return _p5_retain_pin(values), None
    if type(values) in (list, tuple) and integer_sequence(values, sequence):
        return numpy_column_v1(None, sequence), None
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("native column must be one-dimensional")
    if arr.shape[0] and arr.strides[0] == 0:
        return numpy_column_v1(None, p5_constant_column(int(arr[0]), arr.shape[0])), None
    if arr.dtype in _P5_HELD and arr.flags.c_contiguous:
        return _p5_alias_array(arr), _column_weakref.ref(arr)
    return _p5_copy_array(arr), None


cdef class PortP5Column:
    """A retained native column with a lazy NumPy export.

    Parameters
    ----------
    values : array-like
        Contiguous int64, int32, uint32 and bool inputs share their storage.
        A broadcast holds one integer. Other integer inputs are copied once.
    """

    def __init__(self, values):
        self._token, self._alias = _p5_retain_input(values)

    cdef object _header(self):
        if self._alias is not None:
            header = self._alias()
            if header is not None:
                return header
            self._alias = None
        return self._token._exported if self._token is not None else None

    cdef object _argument(self):
        # A public header can change, and an owning array can reallocate.
        header = self._header()
        if header is not None and (header.flags.owndata or header.shape != (len(self._token),) or
                                   header.dtype != _hier_dtypes[<int>self._token.span.kind()] or
                                   not header.flags.c_contiguous or not header.flags.writeable):
            return header
        return self._token

    def __len__(self):
        return self.shape[0]

    @property
    def shape(self):
        header = self._header()
        return (len(self._token),) if header is None and self._token is not None else header.shape

    @property
    def size(self):
        return self.shape[0]

    @property
    def dtype(self):
        header = self._header()
        if header is None and self._token is not None:
            return np.dtype(_column_format(self._token))
        return header.dtype

    def __array__(self, dtype=None, copy=None):
        held = self._header()
        if held is None and self._token is not None:
            if not self._token.span.length():
                _admit_export(self._token)
                if self._token._export_view.writable:
                    self._token._exported = np.empty(0, dtype=self.dtype)
            held = self._token.export()
        elif self._alias is not None:
            self._token._exported = held
            self._alias = None
        if dtype is not None and np.dtype(dtype) != held.dtype:
            return held.astype(dtype)
        return held.copy() if copy else held

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __iter__(self):
        return iter(np.asarray(self))

    def tolist(self):
        return np.asarray(self).tolist()

    def astype(self, dtype, copy=True):
        return np.asarray(self).astype(dtype, copy=copy)


cdef class _P5ColumnTable:
    """Native spans plus the Python metadata needed to reproduce public aliases."""

    def __cinit__(self):
        self.entries = []

    cdef void append(self, value) except *:
        cdef _PinnedColumn token
        if value is None or isinstance(value, PortP5Column):
            self.custom_export |= value is not None and type(value) is not PortP5Column
            self.entries.append(value)
        elif isinstance(value, _PinnedColumn):
            # Keep an existing handle's public header and live generation.
            self.entries.append(PortP5Column(value))
        else:
            token, alias = _p5_retain_input(value)
            self.entries.append((len(self.entries), self.spans.size(), token._owner, alias))
            self.spans.push_back(token.span)

    cdef object handle(self, entry):
        cdef PortP5Column column
        if type(entry) is tuple:
            row, slot, anchor, alias = entry
            # A slice can outlive a reentrant lookup of this same entry.
            if self.entries[row] is entry:
                column = PortP5Column.__new__(PortP5Column)
                column._token = pinned_column_v1(anchor, self.spans[slot])
                column._alias = alias
                self.entries[row] = column
                self.spans[slot] = TypedSpan()
            return self.entries[row]
        return entry

    cdef object export(self, entry):
        return None if entry is None else np.asarray(self.handle(entry))


cdef object _p5_table_entries(_P5ColumnTable table):
    return None if table is None else table.entries


cdef class PortP5Columns:
    """A table of retained columns, with lazy interface views.

    Parameters
    ----------
    columns : iterable
        Layer columns to own. None entries are metadata sentinels.
    """

    def __init__(self, columns):
        cdef _P5ColumnTable table = _P5ColumnTable()
        for column in columns:  # loop-ok: layer columns
            table.append(column)
        self._table = table

    def __len__(self):
        return len(_p5_table_entries(self._table))

    def __getitem__(self, key):
        cdef _P5ColumnTable table = self._table
        entry = _p5_table_entries(table)[key]
        if isinstance(key, slice):
            return tuple(table.export(item) for item in entry)
        return table.export(entry)

    def __iter__(self):
        cdef _P5ColumnTable table = self._table
        return iter(tuple(table.export(entry) for entry in _p5_table_entries(table)))

    def column(self, key):
        """Return an owning handle without exposing a NumPy view.

        Returns
        -------
        PortP5Column or None
            The retained buffer. Slices return a list of handles.
        """
        cdef _P5ColumnTable table = self._table
        entry = _p5_table_entries(table)[key]
        if isinstance(key, slice):
            return [table.handle(item) for item in entry]
        return table.handle(entry)


cdef class PortP5Geometry:
    """Immutable per-net geometry and totals owned by the compiled core."""

    @staticmethod
    cdef PortP5Geometry wrap(P5NetGeometry value):
        cdef PortP5Geometry out = PortP5Geometry.__new__(PortP5Geometry)
        out._data = move(value)
        return out

    def __len__(self):
        return 4

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(4)))
        if key == 0:
            return (_p5_buffer_view(self, self._data.rings.x.data(), self._data.rings.x.size(), 8, b"q"),
                    _p5_buffer_view(self, self._data.rings.y.data(), self._data.rings.y.size(), 8, b"q"),
                    _p5_buffer_view(self, self._data.rings.sizes.data(), self._data.rings.sizes.size(), 8, b"q"))
        if key == 1:
            return _p5_buffer_view(self, self._data.net.data(), self._data.net.size(), 8, b"q")
        if key == 2:
            return _p5_buffer_view(self, self._data.area.data(), self._data.area.size(), 8, b"q")
        if key == 3:
            return _p5_buffer_view(self, self._data.boundary.data(), self._data.boundary.size(), 8, b"q")
        raise IndexError(key)

    def __iter__(self):
        return iter((self[0], self[1], self[2], self[3]))


from libcpp.algorithm cimport count as _p5_count


cdef class PortP5TextColumn:
    """Placed label names retained by the compiled extraction."""

    @staticmethod
    cdef PortP5TextColumn wrap(vector[string] values):
        cdef PortP5TextColumn out = PortP5TextColumn.__new__(PortP5TextColumn)
        out._data = move(values)
        return out

    def __len__(self):
        return self._data.size()

    def __getitem__(self, Py_ssize_t key):
        if key < 0:
            key += self._data.size()
        if key < 0 or <size_t>key >= self._data.size():
            raise IndexError(key)
        return self._data[key].decode("utf-8")


    def count(self, value):
        """Count a label name in the owning compiled column.

        Returns
        -------
        int
            Occurrences of the supplied string.
        """
        if not isinstance(value, str):
            return 0
        cdef string key = value.encode("utf-8")
        cdef Py_ssize_t result
        with nogil:
            result = _p5_count(self._data.begin(), self._data.end(), key)
        return result

    def __contains__(self, value):
        return self.count(value) != 0


def port_p5_unit_magnification(values):
    """Check a complete magnification column without a Python reduction.

    Returns
    -------
    bool
        Whether every retained variant has unit magnification.
    """
    cdef _HierColumn column = _hier_column(_p5_column_argument(values), _h_real)
    column.check()
    cdef cppbool result
    with nogil:
        result = p5_unit_magnification(<const double*>column.native.data, column.count)
    return result


cdef vector[double] _p5_doubles(values) except *:
    cdef _HierColumn column = _hier_column(_p5_column_argument(values), _h_real)
    column.check()
    return column.native.take_reals(column.count)


cdef CResolvePlan64 _p5_lift_plan(dict plan, list keep, int64_t* dummy):
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    for names in (("s_parent", "s_ref_cell", "s_ref_ct", "s_dx", "s_dy"),
                  ("a_parent", "a_ref_cell", "a_ref_ct", "a_x", "a_y", "a_cols", "a_rows", "a_csx", "a_csy", "a_rsx", "a_rsy")):
        if any(len(plan[name]) != len(plan[names[0]]) for name in names):
            raise ValueError("interaction groups: invalid placement columns")
    if p.n_cells < 0 or len(plan["level"]) != p.n_cells:
        raise ValueError("interaction groups: invalid cell levels")
    p.level = _i64_ptr(_p5_column_argument(plan["level"]), keep, dummy)
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(_p5_column_argument(plan["s_parent"]), keep, dummy)
    p.s_ref_cell = _i64_ptr(_p5_column_argument(plan["s_ref_cell"]), keep, dummy)
    p.s_ref_ct = _i64_ptr(_p5_column_argument(plan["s_ref_ct"]), keep, dummy)
    p.s_dx = _i64_ptr(_p5_column_argument(plan["s_dx"]), keep, dummy)
    p.s_dy = _i64_ptr(_p5_column_argument(plan["s_dy"]), keep, dummy)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(_p5_column_argument(plan["a_parent"]), keep, dummy)
    p.a_ref_cell = _i64_ptr(_p5_column_argument(plan["a_ref_cell"]), keep, dummy)
    p.a_ref_ct = _i64_ptr(_p5_column_argument(plan["a_ref_ct"]), keep, dummy)
    p.a_x = _i64_ptr(_p5_column_argument(plan["a_x"]), keep, dummy)
    p.a_y = _i64_ptr(_p5_column_argument(plan["a_y"]), keep, dummy)
    p.a_cols = _i64_ptr(_p5_column_argument(plan["a_cols"]), keep, dummy)
    p.a_rows = _i64_ptr(_p5_column_argument(plan["a_rows"]), keep, dummy)
    p.a_csx = _i64_ptr(_p5_column_argument(plan["a_csx"]), keep, dummy)
    p.a_csy = _i64_ptr(_p5_column_argument(plan["a_csy"]), keep, dummy)
    p.a_rsx = _i64_ptr(_p5_column_argument(plan["a_rsx"]), keep, dummy)
    p.a_rsy = _i64_ptr(_p5_column_argument(plan["a_rsy"]), keep, dummy)
    return p


def port_p5_retained_interaction_map(dict plan, x, y, sizes, variant,
                                    int64_t halo=0, int threads=0, side=None,
                                    bint original_array_ids=True, *, bint _native_frames=False):
    """Find a stored operand's map, including general placement frames.

    Returns
    -------
    tuple or None
        Pair, lattice and relative-frame columns; None for unusable row
        attribution or a scaled halo query.
    """
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef CResolvePlan64 p = _p5_lift_plan(plan, keep, &dummy)
    p.top = int(plan["top"])
    if p.top < 0 or p.top >= p.n_cells or len(plan["e_parent"]) != len(plan["e_child"]):
        raise ValueError("interaction map: invalid top or graph columns")
    p.e_parent = _i64_ptr(_p5_column_argument(plan["e_parent"]), keep, &dummy)
    p.e_child = _i64_ptr(_p5_column_argument(plan["e_child"]), keep, &dummy)
    p.n_edges = len(plan["e_parent"])
    # The row-cell pointer is replaced by the compiled variant gather.
    cdef CRowsView r = _rows_view(dict(x=_p5_column_argument(x), y=_p5_column_argument(y),
                                     sizes=_p5_column_argument(sizes), cell=_p5_column_argument(variant)), keep)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(variant, hold), cv = _p5_column(plan["cell_of"], hold)
    cdef P5View mv = _p5_column(plan["ct_mirror"], hold), sides = _p5_column(side, hold)
    cdef vector[double] av = _p5_doubles(plan["ct_angle"]), mag = _p5_doubles(plan["ct_mag"])
    cdef P5InteractionMap out
    if halo < 0:
        raise ValueError("halo must be a non-negative dbu distance")
    if side is not None and len(side) != len(sizes):
        raise ValueError("interaction map: side column length differs from rows")
    with nogil:
        out = p5_retained_interaction_map(p, r, vv, cv, av, mag, mv,
                                         halo, threads, sides, original_array_ids)
    return _p5_map_result(out, _p3_original_dtype(_p5_column_argument(x)), _native_frames)


def port_p5_lift_groups(dict plan, x, y, sizes, variant, group_of, top_cell,
                         selected=None, int threads=0, *, bint _retain=False):
    """Lift whole interaction groups, including general placement transforms.

    Returns
    -------
    tuple
        Coordinates, sizes and original stored-row ids, owned by C++ buffers.
    """
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef CResolvePlan64 p = _p5_lift_plan(plan, keep, &dummy)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold), sv = _p5_column(sizes, hold)
    cdef P5View vv = _p5_column(variant, hold), cv = _p5_column(plan["cell_of"], hold)
    cdef P5View mv = _p5_column(plan["ct_mirror"], hold)
    cdef P5View gv = _p5_column(group_of, hold), tv = _p5_column(top_cell, hold), sel = _p5_column(selected, hold)
    cdef vector[double] av = _p5_doubles(plan["ct_angle"]), mag = _p5_doubles(plan["ct_mag"])
    cdef bint has_selection = selected is not None, narrow = _p3_original_dtype(_p5_column_argument(x)) == np.int32
    cdef P5GroupLift out
    with nogil:
        out = p5_lift_groups(p, xv, yv, sv, vv, cv, av, mag, mv, gv, tv, sel, has_selection, narrow, threads)
    width = _p3_original_dtype(_p5_column_argument(x))
    return (_p5_take_as(out.rings.x, width, _retain),
            _p5_take_as(out.rings.y, width, _retain), _p5_take(out.rings.sizes, _retain), _p5_take(out.pid, _retain))


def run_context_resources():
    """Read the cached native resource observation as small scalars."""
    cdef NativeThreadResources value = native_thread_resources()
    return {"machine_cores": value.machine_cores, "usable_cores": value.usable_cores,
            "idle_cores": value.idle_cores, "reserve_cores": value.reserve_cores}


def _thread_plan(int machine, int usable, int idle, int host_team):
    """Evaluate the native default rule with supplied resource observations."""
    cdef NativeThreadResources value = native_plan_threads(machine, usable, idle, host_team)
    return value.default_threads, value.reserve_cores


def _parse_cpu_quota(str text):
    """Parse cpu.max text: rounded-up CPUs, or zero for unlimited."""
    return native_parse_cpu_quota(text.encode())


def configure_run_context(int threads, int ceiling, str device, bint native,
                          double memory_gb):
    """Set the scalar settings of this thread's compiled run context."""
    native_run_context().configure(threads, ceiling, device.encode(), native, memory_gb)


def run_context_threads():
    """Read the resolved native team size."""
    return native_run_context().threads


def run_context_device():
    """Read the effective device without importing a tensor backend."""
    return native_run_context().device().decode()


def run_context_width(str dtype):
    """Validate coordinate metadata and retain its width in the context."""
    return native_run_context().width(dtype.encode())


def run_context_memory():
    """Read the configured ceiling, or None for no explicit ceiling."""
    cdef double value = native_run_context().memory_gb
    return None if value < 0 else value


def run_context_accelerated(value=None):
    """Read or set the native accelerated-block state; return its old value."""
    cdef cppbool before = native_run_context().accelerated
    if value is not None:
        native_run_context().accelerated = bool(value)
    return bool(before)


def port_p5_ring_starts_read():
    """How many ring sizes the ring-offset prefix has read in this process.

    Returns
    -------
    int
        A whole-layer prefix rebuilt per group or net adds rings x groups;
        one shared by a call adds about the call's rings.
    """
    return int(p5_ring_starts_read())
