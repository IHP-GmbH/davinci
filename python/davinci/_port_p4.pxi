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

from cython.operator cimport preincrement
from libcpp.map cimport map
from libcpp.utility cimport pair
from libc.stdint cimport INT64_MAX


cdef CP4Options _p4_options(object plan):
    cdef CP4Options out
    out.subject_faces = <CFacingSide><int>_FACING[plan.subject_faces]
    out.partner_faces = <CFacingSide><int>_FACING[plan.partner_faces]
    out.pool = _POOLS[plan.pool]
    out.different_polygons = plan.different_polygons
    out.metric = <CMetric><int>_METRICS[plan.metric]
    out.angle_limit_deg = plan.angle
    out.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[plan.zero_distance]
    out.min_proj_dbu = plan.min_projection
    out.max_proj_dbu = plan.max_projection
    out.with_shielding = plan.shielded
    out.whole_edges = plan.whole_edges
    out.rect_modes = plan.rect_modes
    out.net_match = <CNetMatch><int>_NET_MATCH[plan.net_match]
    return out


include "_port_p4_nets.pxi"


def port_p4_net_pairs(Region subject, Region partner, plan, subject_nets, partner_nets, bint wide,
                      *, bint owned=False, int64_t lane_budget=0):
    """Run a batched distance check and transfer its pair and label allocations.

    ``lane_budget`` (host bytes, 0: none) offers the check to the device lane, which answers
    the subjects it can decide under the net constraint and leaves the rest to the CPU kernels;
    the rows are the CPU kernels' either way.
    """
    cdef CP4Options opts = _p4_options(plan)
    opts.rule_dbu = plan.d
    opts.lane_budget_bytes = lane_budget
    cdef CPolygonSet* other = NULL
    cdef CP4PairColumns columns
    cdef vector[int64_t] labels
    cdef vector[int64_t]* copied = &labels if plan.copy_props else NULL
    cdef _P4Words mine = _p4_input(subject_nets), theirs = _P4Words()
    if partner is not None:
        other = partner._impl.get()
        theirs = _p4_input(partner_nets)
    with nogil:
        p4_net_pairs(subject._impl.get()[0], other, <CCompareOp>0, opts, wide,
                     columns, &mine.words, &theirs.words, copied)
    cdef vector[uint8_t] flags
    if owned:
        flags.assign(columns.rows(), bool(plan.symmetric))
        pairs = _p4_adopt_pairs(columns, flags, wide)
    else:
        pairs = _owned_columns(columns.release(), columns.rows(), wide)
    return pairs, None if copied == NULL else _p4_output(labels, owned)


def port_p4_merge_net_rings(uint32_t key, x, y, sizes, nets, *, bint owned=False):
    """Merge rings in net order and retain the labels beside the region."""
    cdef _P4Words vx = _p4_input(x, True), vy = _p4_input(y, True)
    cdef _P4Words counts = _p4_input(sizes), labels = _p4_input(nets)
    cdef CP4Coord px = vx.view(), py = vy.view()
    cdef vector[int64_t] polygon_labels
    cdef unique_ptr[CPolygonSet] region
    with nogil:
        region = p4_merge_net_rings(key, px, py, counts.words, labels.words, polygon_labels)
    return Region.wrap(move(region), key), _p4_output(polygon_labels, owned)


def port_p4_net_merge_calls():
    """Return the merge-engine calls the per-net merge made since load -- scaling tests."""
    return p4_net_merge_calls()


def port_p4_projection_frames():
    """Return the placement-walk frames the deep edge projection visited since load -- scaling tests."""
    return p4_projection_frame_count()


def port_p4_top_nets(nets, frames, int64_t top):
    """Prove every used label resolved in the top cell."""
    cdef _P4Words labels = _p4_input(nets), cells = _p4_input(frames)
    cdef cppbool valid
    with nogil:
        valid = p4_top_net_labels(labels.words, cells.words, top)
    return bool(valid)


def port_p4_singleton_nets(nets, frames, multiplicity):
    """Prove every used resolution cell has one occurrence."""
    cdef _P4Words labels = _p4_input(nets), cells = _p4_input(frames), copies = _p4_input(multiplicity)
    cdef cppbool valid
    with nogil:
        valid = p4_singleton_net_labels(labels.words, cells.words, copies.words)
    return bool(valid)


def port_p4_project_net_rings(tree, columns, nets, uint64_t budget):
    """Expand through the placement-tree interface, then gather by its source rows."""
    x, y, sizes, owners = columns
    cdef const int64_t[::1] counts = np.ascontiguousarray(sizes, dtype=np.int64)
    starts = np.empty(counts.shape[0], dtype=np.int64)
    cdef int64_t[::1] offsets = starts
    with nogil:
        p5_projection_starts(_p5_words(counts), &offsets[0] if offsets.shape[0] else NULL)
    projected = tree.expand(x, y, starts, sizes, owners, with_source=True,
                            threads=1, budget=budget, host=True)
    cdef _P4Words source = _p4_input(projected[3])
    return projected[1], projected[2], projected[0], _p4_gather_net(nets, source.words, False)


def port_p4_expression(Region subject, Region partner, plan,
                       int64_t below, int64_t start, bint mode_or,
                       bint both_edges, subject_nets=None, partner_nets=None, *, bint owned=False):
    """Evaluate two bounds over the same native edge streams."""
    cdef CP4Options opts = _p4_options(plan)
    cdef CPolygonSet* other = NULL
    cdef vector[int64_t] out
    cdef bint copy_props = plan.copy_props
    cdef _P4Words mine = _P4Words() if subject_nets is None else _p4_input(subject_nets)
    cdef _P4Words theirs = _P4Words() if partner_nets is None else _p4_input(partner_nets)
    if partner is not None:
        other = partner._impl.get()
    with nogil:
        out = p4_expression(subject._impl.get()[0], other, opts,
                            below, start, mode_or, both_edges, copy_props, mine.words, theirs.words)
    return _p4_edge_output(out, owned)


def port_p4_edge_expression(Edges subject, Edges partner, plan,
                            int64_t below, int64_t start, bint mode_or, bint both_edges, *, bint owned=False):
    """Evaluate edge-collection bounds on one merged native scanner stream."""
    cdef CP4Options opts = _p4_options(plan)
    cdef CEdgeSet* other = NULL
    cdef vector[int64_t] out
    if partner is not None:
        other = partner._impl.get()
    with nogil:
        out = p4_edge_expression(subject._impl.get()[0], other, opts,
                                 below, start, mode_or, both_edges)
    return _p4_edge_output(out, owned)


cdef uint64_t _p4_coordinate_exports = 0


def port_p4_pair_exports():
    """Count explicit coordinate exports from native pair owners."""
    return _p4_coordinate_exports


cdef CP4Coord _p4_coord(object values) except *:
    """Borrow one normalized column. Its caller retains the array."""
    cdef const int32_t[::1] narrow
    cdef const int64_t[::1] wide
    if values.dtype == np.int32:
        narrow = values
        return CP4Coord(&narrow[0] if narrow.shape[0] else NULL, <size_t>narrow.shape[0])
    wide = values
    return CP4Coord(&wide[0] if wide.shape[0] else NULL, <size_t>wide.shape[0])


cdef class _P4NarrowRing:
    pass


cdef object _p4_raw_coord(vector[int64_t]& values, object dtype):
    if dtype != np.int32:
        if dtype == np.int64:
            return _p2_pin64(values).export().view(dtype)
        return _p5_take(values).astype(dtype, copy=False)
    if values.empty():
        return np.empty(0, dtype=np.int32)
    cdef _P4NarrowRing owner = _P4NarrowRing.__new__(_P4NarrowRing)
    with nogil:
        p4_narrow_ring(values, owner.values)
    return _p5_buffer_view(owner, owner.values.data(), owner.values.size(), 4, b"i")


def port_p4_pair_polygons(array, distance, layer):
    """Build the merged region and retain independent raw rings in input order."""
    from davinci.cpproute import _key

    cdef CP4PairView pairs
    cdef int64_t enlargement, low, high
    cdef int64_t[::1] writable
    cdef size_t c
    if type(array) is PairRows:
        width = (<PairRows>array).dtype
        pairs = (<PairRows>array)._coords.view()
        enlargement = int(distance)
    else:
        source = tuple(getattr(array, name) for name in _PAIR_NAMES)
        host = tuple(np.asarray(v.cpu() if hasattr(v, "cpu") else v) for v in source)
        enlargement = int(distance)
        width = host[0].dtype
        # Foreign object arrays may run conversion callbacks. Keep the original
        # left-to-right int64 snapshots in that case.
        plain = all(not v.dtype.hasobject for v in host)
        n = np.atleast_1d(host[0]).shape[0]
        if any(v.ndim > 1 or np.atleast_1d(v).shape[0] != n for v in host):
            raise ValueError("pair_polygons: eight one-dimensional columns of one length")
        columns = [np.ascontiguousarray(_coordinate_words(v),
                                        dtype=np.int32 if plain and v.dtype == np.int32 else np.int64)
                   for v in host]
        for c in range(8):
            # The original wide binding requests writable int64 memory.
            if columns[c].dtype == np.int64 and not columns[c].flags.writeable:
                writable = columns[c]
            if not columns[c].flags.aligned:
                columns[c] = columns[c].copy()
            pairs.columns[c] = _p4_coord(columns[c])

    cdef CRingStream rings
    cdef cppbool ok
    with nogil:
        ok = p4_pair_rings(pairs, enlargement, rings)
    if not ok:
        return None
    if width != np.int64 and not rings.x.empty():
        info = np.iinfo(width)
        low, high = info.min, min(info.max, 9223372036854775807)
        with nogil:
            ok = p4_rings_fit(rings, low, high)
        if not ok:
            return None
    cdef uint32_t key = _key(layer)
    cdef unique_ptr[CPolygonSet] region
    with nogil:
        region = polygon_set_from_rings(key, rings.x.data(), rings.y.data(),
                                       rings.sizes.data(), rings.sizes.size(), True)
    return (Region.wrap(move(region), key),
            (_p4_raw_coord(rings.x, width), _p4_raw_coord(rings.y, width), _p2_pin64(rings.sizes).export()))


include "_port_p4_filter.pxi"


cdef CP4Column _p4_vm_value(object value):
    cdef CP4Column out
    if value is None:
        out.missing()
    elif isinstance(value, str):
        out.string(value.encode("utf-8"))
    elif isinstance(value, (int, float, bool, np.number)):
        out.number(float(value))
    elif isinstance(value, _PinnedColumn):
        _p8_numeric_argument(value, out)
    else:
        _p8_vm_argument(value, out)
    # This entry infers broadcast from length, including singleton arrays.
    p8_expression_kind(out, True, False, False)
    return move(out)


cdef bint _p4_owned_property(object props, object key, CP4Column& value, bint facade) except *:
    # Each VM takes a snapshot of the property at the same point as column().
    # Retain the public decoder when a foreign encoder supplied invalid bytes.
    if (type(props) is not NumericProps and type(props) is not P2Props) or type(key) is not str:
        return False
    cdef NumericProps store = props
    if not _p8_string_keys(store):
        return False
    cdef Py_ssize_t slot = store._slot(key)
    if slot < 0:
        return False
    if store._store.textual(slot):
        if store._store.text[slot].size() != <size_t>store.size or not valid_text(store._store.text[slot]):
            return False
        value.text = True
        value.strings = store._store.text[slot]
        value.present = store._store.present[slot]
    else:
        value.numbers = store._store.numbers[slot]
    if facade:
        p8_expression_kind(value, False, False, False)
    return True


cdef object _p4_vm_output(const CP4Column& value, bint scalar=True):
    cdef size_t count = value.size()
    if scalar and count == 1:
        return expression_text_item(value, 0) if value.text else value.numbers[0]
    if value.text:
        out = np.empty(count, dtype=object)
        export_expression_text(value, out)
        return out
    return _copy_double(value.numbers)


cdef int _p4_vm_input(CP4Program& program, object name, object value) except -1:
    cdef CP4Column column = _p4_vm_value(value)
    cdef string key = name.encode("utf-8")
    return bind_expression_input(program, key, column)


cdef int _p4_vm_node(CP4Program& program, object node, object ctx, set local_names) except -1:
    from davinci import expressions as ex
    cdef vector[int] children
    cdef CP4Column column
    cdef string kind = node[0].encode("utf-8"), name = b"", op = b""
    tag = node[0]
    if tag in ("num", "str"):
        column = _p4_vm_value(node[1])
        kind = b"const"
    elif tag == "attr":
        return _p4_vm_input(program, "@shape:" + ex._spell(node), ex._attr(node, ctx, native=True))
    elif tag == "name":
        name = node[1].encode("utf-8")
        if node[1] not in local_names:
            if node[1] in ctx.locals:
                program.input(name, _p4_vm_value(ctx.locals[node[1]]))
            elif node[1] in ctx.variables:
                program.input(name, _p4_vm_value(ctx.variables[node[1]]))
            elif node[1] in ctx.scalars:
                program.input(name, _p4_vm_value(ex._column(ctx.scalars, node[1])))
            elif (type(ctx) is ex.Context
                  and _p4_owned_property(ctx.props, node[1], column, False)):
                program.input(name, move(column))
                column = CP4Column()
            elif ctx.props is not None and ctx.props.column(node[1]) is not None:
                program.input(name, _p4_vm_value(ctx.props.column(node[1])))
    elif tag == "call":
        if node[1] in ("value", "put", "skip"):
            if node[1] == "value":
                if len(node[2]) != 1:
                    raise ValueError("value(name) takes exactly one name")
                key = ex._literal(node[2][0], "value")
                if type(ctx) is ex.Context and _p4_owned_property(ctx.props, key, column, False):
                    name = ("@property:" + key).encode("utf-8")
                    return bind_expression_input(program, name, column)
                value = None if ctx.props is None else ctx.props.column(key)
                return _p4_vm_input(program, "@property:" + key, float("nan") if value is None else value)
            if node[1] == "put":
                if len(node[2]) != 2:
                    raise ValueError("put(name, value) takes a name and a value")
                name = ex._literal(node[2][0], "put").encode("utf-8")
                children.push_back(_p4_vm_node(program, node[2][1], ctx, local_names))
            else:
                if len(node[2]) > 1:
                    raise ValueError("skip takes one argument at most")
                if node[2]:
                    children.push_back(_p4_vm_node(program, node[2][0], ctx, local_names))
            kind = node[1].encode("utf-8")
        elif node[1] in ctx.keyed:
            if len(node[2]) != 1:
                raise ValueError(f"{node[1]}(symbol) takes exactly one symbol")
            return _p4_vm_input(program, "@keyed:" + repr(node), ex._keyed(ctx, node[1], node[2][0]))
        else:
            raise ValueError(f"{node[1]}() is not part of the expression language this engine implements")
    elif tag == "seq":
        for child in node[1]:
            children.push_back(_p4_vm_node(program, child, ctx, local_names))
    elif tag == "var":
        children.push_back(_p4_vm_node(program, node[2], ctx, local_names))
        name = node[1].encode("utf-8")
        local_names.add(node[1])
    else:
        if tag in ("bin", "un"):
            op = node[1].encode("utf-8")
            args = node[2:]
        else:
            args = node[1:]
        for child in args:
            children.push_back(_p4_vm_node(program, child, ctx, local_names))
    return program.add(kind, op, name, children, column)


def port_p4_program(tree, context):
    """Bind expression metadata once and execute all row columns in C++."""
    cdef CP4Program program = CP4Program(context.size, True)
    cdef int root = _p4_vm_node(program, tree, context, set())
    cdef CP4Column result
    cdef map[string, CP4Column].iterator entry
    with nogil:
        result = program.run(root)
    entry = program.written.begin()
    while entry != program.written.end():
        context.written[deref(entry).first.decode("utf-8")] = _p4_vm_output(deref(entry).second)
        preincrement(entry)
    entry = program.locals.begin()
    while entry != program.locals.end():
        context.locals[deref(entry).first.decode("utf-8")] = _p4_vm_output(deref(entry).second)
        preincrement(entry)
    context.skipped = _p3_mask(program.skipped, False)
    return _p4_vm_output(result)


cdef int64_t _p4_empty_coordinate = 0


cdef bint _p4_plain_geometry(value):
    return (isinstance(value, _PinnedColumn) or
            (type(value) is np.ndarray and value.ndim == 1 and value.dtype.kind in "ibu"))


cdef CP4Coord _p4_geometry_column(value, list keep, bint borrow=False) except *:
    """Retain native coordinate width and the original int64 admission diagnostics."""
    cdef bint narrow_pin = (isinstance(value, _PinnedColumn)
                            and (<_PinnedColumn>value).span.kind() == ColumnKind.Int32)
    cdef _HierColumn arg
    cdef _P4Words snapshot
    cdef bint narrow = narrow_pin or (type(value) is np.ndarray and value.dtype == np.int32 and value.ndim == 1)
    if narrow and not narrow_pin and not borrow:
        # The original int64 conversion captured this column before later callbacks.
        snapshot = _p4_input(value, True)
        keep.append(snapshot)
        if len(snapshot):
            return snapshot.view()
        return CP4Coord(&_p4_empty_coordinate, 1)
    arg = _hier_column(value, _h_exact if narrow else _h_int64)
    arg.check(not narrow)
    keep.append(arg)
    if not arg.count:
        # The original pointer interface supplied one addressable zero for an empty input.
        return CP4Coord(&_p4_empty_coordinate, 1)
    if narrow:
        return CP4Coord(<const int32_t*>arg.native.data, arg.count)
    return CP4Coord(arg.native.words(), arg.count)


def port_p4_measure(layer, str key, *, bint _native=False):
    """Measure all stored rows at their admitted coordinate width."""
    from davinci._port_p3_cmds import _flat_area_columns
    x, y, sizes, offsets = _flat_area_columns(layer)
    cdef list keep = []
    x, y, offsets = _slot_argument(x), _slot_argument(y), _slot_argument(offsets)
    if isinstance(sizes, _PinnedColumn) and (<_PinnedColumn>sizes)._exported is not None:
        sizes = facade_column(_slot_argument(sizes), "int64")
    cdef CP4Coord px = _p4_geometry_column(x, keep), py = _p4_geometry_column(y, keep)
    cdef CP4Coord ps = _p4_geometry_column(sizes, keep), po = _p4_geometry_column(offsets, keep)
    cdef int64_t n = len(sizes), dbu = layer._dbu()
    cdef string name = key.encode("utf-8")
    cdef vector[double] out
    with nogil:
        out = p4_measure(px, py, ps, po, n, name, dbu)
    return pinned_column_v1(None, take_result(out)) if _native else _copy_double(out)


def port_p4_symmetry(int64_t n, bint flag, *, bint _native=False):
    cdef vector[uint8_t] out
    with nogil:
        out = p4_symmetry(n, flag)
    return _p3_handle(take_mask(out)) if _native else _p3_mask(out, False)


def port_p4_edge_windows(Region region, int64_t reach, int64_t sloped_reach, *, bint _native=False):
    cdef vector[int64_t] out
    with nogil:
        out = p4_edge_windows(region._impl.get()[0], reach, sloped_reach)
    return _p3_result(out, _native, True)


def port_p4_edge_windows_rows(Edges edges, int64_t reach, *, bint _native=False):
    cdef vector[int64_t] out
    cdef const int64_t[:, ::1] view
    cdef CP4Coord rows
    if type(edges) is Edges:
        with nogil:
            out = p4_edge_set_windows(edges._impl.get()[0], reach)
    else:
        # Preserve a subclass's rows() interface and its conversion errors.
        view = np.ascontiguousarray(edges.rows(), dtype=np.int64)
        if view.shape[0] and view.shape[1] < 4:
            raise ValueError("edge rows need four coordinates")
        rows = CP4Coord(&view[0, 0] if view.shape[0] else <const int64_t*>NULL, 4 * view.shape[0])
        with nogil:
            out = p4_edge_windows_rows(rows, reach)
    return _p3_result(out, _native, True)


def port_p4_ring_boxes(x, y, sizes, *, bint _native=False):
    cdef list keep = []
    cdef int64_t n = len(sizes)
    cdef bint plain = _p4_plain_geometry(x) and _p4_plain_geometry(y) and _p4_plain_geometry(sizes)
    cdef CP4Coord px = _p4_geometry_column(x, keep, plain), py = _p4_geometry_column(y, keep, plain)
    cdef CP4Coord ps = _p4_geometry_column(sizes, keep, plain)
    cdef vector[int64_t] out
    with nogil:
        out = p4_ring_boxes(px, py, ps, n)
    return _p3_result(out, _native, True)


def port_p4_grown_boxes(Region region, int64_t reach):
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out = p4_grown_boxes(region._impl.get()[0], reach)
    return Region.wrap(move(out), region.layer_key)


def port_p4_kept(skipped, *, bint _native=False):
    cdef _HierColumn flags = _hier_vector(skipped, _h_byte)
    cdef vector[int64_t] out
    cdef bint filtered
    with nogil:
        filtered = p4_kept_rows(<const uint8_t*>flags.native.data, flags.count, out)
    if not filtered:
        return None
    return _p3_result(out, True) if _native else _copy64(out)


cdef object _p4_take_buffer(object column, const vector[int64_t]& rows):
    cdef list keep = []
    cdef P8Column pinned
    cdef const uint8_t[::1] source
    cdef const uint8_t* ps = NULL
    cdef int64_t count, stride, width
    column = _slot_argument(column)
    cdef bint native = isinstance(column, _PinnedColumn)
    if native:
        pinned = _p8_column(column, keep)
        dtype = _p3_dtype((<_PinnedColumn>column).span.kind())
        count, stride, ps = pinned.size, pinned.stride, <const uint8_t*>pinned.data
    else:
        values = np.ascontiguousarray(column)
        dtype = values.dtype
        count, stride = values.shape[0], dtype.itemsize
    width = dtype.itemsize
    out = np.empty(rows.size(), dtype=dtype)
    if not native:
        source = values.view(np.uint8)
        ps = &source[0] if source.shape[0] else NULL
    cdef uint8_t[::1] target = out.view(np.uint8)
    cdef uint8_t* pt = &target[0] if target.shape[0] else NULL
    if width and rows.size() > <size_t>target.shape[0] // width:
        raise ValueError("selection output buffer is too small")
    with nogil:
        p4_gather_strided_bytes(ps, count, width, stride, rows, pt)
    return out


cdef object _p4_take_property(object column, const vector[int64_t]& rows):
    column = _slot_argument(column)
    if isinstance(column, _PinnedColumn) or np.asarray(column).dtype.kind != "O":
        return _p4_take_buffer(column, rows)
    cdef CP4Column source = _p4_vm_value(column)
    cdef CP4Column out
    with nogil:
        out = p4_select_column(source, rows)
    return _p4_vm_output(out, False)
