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
"""Command operand admission and lazy handle materialisation."""


cdef RouteKind _route_kind(kind):
    if kind == "polygon":
        return RouteKind.Polygon
    if kind == "polygon_ref":
        return RouteKind.PolygonRef
    if kind == "edge":
        return RouteKind.Edge
    if kind == "edge_ref":
        return RouteKind.EdgeRef
    return RouteKind.Other


cdef int _route_layer_probe(void* ctx, RouteProbe query) except -1:
    layer = <object>ctx
    if query == RouteProbe.Hollow:
        return bool(layer._cpp_hollow())
    if query == RouteProbe.DeepEdgeRows:
        from davinci._cppcmds import _deep_edge_rows
        return bool(_deep_edge_rows(layer))
    from davinci import flatness
    if query == RouteProbe.Flat:
        return bool(flatness._is_flat_already(layer))
    if query == RouteProbe.Top:
        from davinci._core import Layout, _placement_variants
        from davinci.placement import layout_tree
        core = layer._layout
        if type(core) is not Layout:
            return bool(flatness._all_in_top(layer))
        variants = frame_variants(layer)
        if variants is None or not len(variants):
            return False
        top = layout_tree(core).top
        identities = p7_variants(_placement_variants(core), core.cell_count, _native=True)["ident"]
        return p7_all_equal(variants, _layer_int_at(identities, top))
    if query == RouteProbe.DeepEdges:
        return bool(flatness._deep_edge_owner(layer))
    # These two predicates belong inside the projection refusal boundary.
    from davinci.placement import can_flatten_natively
    try:
        if query == RouteProbe.CoreLayout:
            return bool(can_flatten_natively(layer._layout))
        return bool(flatness._flattens_natively(layer))
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") from exc


def _operand_project(layer, own_frame, windows, bint native):
    from davinci.placement import _native_route_projection, route_projection
    if native and route_projection is _native_route_projection:
        return route_projection(layer, own_frame=own_frame, windows=windows, _native=True)
    if windows is None:
        return route_projection(layer, own_frame=own_frame)
    if isinstance(windows, _PinnedColumn) and route_projection is not _native_route_projection:
        windows = windows.export().reshape(-1, 4)
    return route_projection(layer, own_frame=own_frame, windows=windows)


def _operand_flat_rows(layer, own_frame, bint native):
    from davinci.cpproute import _host
    kind = object.__getattribute__(layer, "_lay_type")
    cdef RouteFlat read = RouteOperand.flat_read(_route_kind(kind), <void*>layer, _route_layer_probe)
    if read == RouteFlat.Stored:
        x, y, sizes, _ = frame_vertices(layer) if native else layer._host_row_vertices()
        return x, y, sizes, False, False
    if read == RouteFlat.Refuse:
        raise NotImplementedError(f"no C++ bridge for a {kind!r} layer here")
    try:
        if read == RouteFlat.Compose:
            sizes, x, y = layer._flatten_compose(layer._flatten_plan())[:3]
            return _host(x), _host(y), _host(sizes), False, False
        sizes, x, y, merged = _operand_project(layer, own_frame, None, native)
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") from exc
    return x, y, sizes, True, merged


def _operand_near_cover(partner, most_polygons, most_vertices):
    cdef vector[int64_t] boxes
    cdef Region region
    cdef bint admitted
    cdef int64_t polygons, vertices
    cdef _HierColumn x, y, sizes
    cdef list pending
    if (type(partner) is Region and type(most_polygons) is int and type(most_vertices) is int and
            -2**63 <= most_polygons < 2**63 and -2**63 <= most_vertices < 2**63):
        region, polygons, vertices = partner, most_polygons, most_vertices
        with nogil:
            admitted = RouteOperand.near_cover(region._impl.get()[0], polygons, vertices, boxes)
        return _p3_result(boxes, True) if admitted else None
    if int(partner.count()) > most_polygons or int(partner.vertex_count()) > most_vertices:
        return None
    px, py, counts = partner.hull_and_hole_rings()
    pending = []
    x, y, sizes = _p7_word(px, pending), _p7_word(py, pending), _p7_word(counts, pending)
    if x.count != y.count:
        raise ValueError("ring x/y counts differ")
    if pending:
        _p7_finish(pending)
    with nogil:
        boxes = RouteOperand.grown_cover(x.native.words(), y.native.words(), x.count, sizes.native.words(), sizes.count)
    return _p3_result(boxes, True)


def _operand_empty(layer):
    if not object.__getattribute__(layer, "_valid"):
        return False
    cdef RouteCount field = RouteOperand.count_field(_route_kind(object.__getattribute__(layer, "_lay_type")))
    if field == RouteCount.Index:
        rows = _route_raw(layer, "_index_ref")
        return rows is not None and _p2_reference_size(rows) == 0
    if field == RouteCount.Sizes:
        sizes = _route_raw(layer, "_sizes")
        return sizes is not None and len(sizes) == 0
    return False


cdef object _route_raw(layer, str name):
    # Read the descriptor directly. A hollow layer must not materialise here.
    descriptor = getattr(type(layer), name, None)
    if type(descriptor) is ReadColumnSlot:
        return _p2_current_column(_layer_buffer_argument((<ReadColumnSlot>descriptor).raw(layer)))
    return object.__getattribute__(layer, name)


def _operand_host(column, bint native=False):
    if isinstance(column, _PinnedColumn):
        return column if native else column.export()
    if isinstance(column, np.ndarray):
        return column
    device = getattr(column, "device", None)
    try:
        if device is not None and hasattr(column, "detach"):
            return column.detach().cpu().numpy()
        return np.asarray(column)
    except (TypeError, ValueError, RuntimeError):
        return None


def _operand_check(layer):
    # The starts gather must fail before coordinate or count admission.
    cdef bint plain = type(layer) is _layer_base
    cdef _PinnedColumn pin
    if plain:
        rows = layer._reference_index() if layer.is_ref else None
        layer._require_kind("polygon")
        base = layer._refbase()
        offsets = _frame_slot(layer, "_offsets") if base is None else _placement_slot(base, "offsets")
        if rows is not None:
            starts = port_p3_gather(offsets, rows, _owned=True)
        elif isinstance(offsets, _PinnedColumn):
            pin = offsets
            starts = pinned_column_v1(pin, pin.span.prefix(pin.span.length() - 1)) if len(pin) else pin
        else:
            starts = offsets[:-1]
        x = _frame_slot(layer, "_x") if base is None else _placement_slot(base, "x")
        y = _frame_slot(layer, "_y") if base is None else _placement_slot(base, "y")
        values = (x, y, _layer_sizes(layer), starts)
    else:
        starts = (port_p3_gather(layer.offsets, layer.index_ref, _owned=True)
                  if layer.is_ref and isinstance(layer.index_ref, np.ndarray) else layer.starts)
        values = layer.x, layer.y, layer.sizes, starts
    inputs = tuple(_operand_host(c, True) for c in values)
    if any(c is None for c in inputs):
        raise TypeError("native ring admission requires host buffers")
    port_p2_check_windows(*inputs)


def _operand_stream(x, y, sizes, bint native):
    if not native:
        return check_stream(x, y, sizes)
    # Unusual external columns retain the full public coercion protocol.
    if not all(isinstance(c, _PinnedColumn) or (type(c) is np.ndarray and c.ndim == 1
               and c.dtype.isnative and c.dtype.kind in "iu") for c in (x, y, sizes)):
        return check_stream(x, y, sizes)
    cdef _RingInputs inputs = _ring_inputs(x, y, sizes, False, False, False)
    _ring_range(inputs)
    cdef Result totals
    with nogil:
        inputs.sizes.assign(inputs.si.column, 8)
        totals = inputs.sizes.sizes(inputs.rings, inputs.vertices)
    _ring_size_error(totals, inputs.vertices)
    return _ring_pin(x, np.int64), _ring_pin(y, np.int64), _ring_pin(sizes, np.int64)


def _operand_edges(layer, bint owned):
    kind = object.__getattribute__(layer, "_lay_type")
    if not RouteOperand.flat_edges(_route_kind(kind), <void*>layer, _route_layer_probe):
        raise NotImplementedError(f"no C++ bridge for a {kind!r} layer here")
    return _p2_array_edge_table(layer.edge_array, owned=owned)


def _operand_windows(corners, size):
    cdef tuple boxes
    if corners is None:
        empty = _p3_handle(projection_buffer(0, True))
        return empty, empty, empty
    x, y = (_ring_pin(v, np.int64) if isinstance(v, _PinnedColumn) else np.asarray(v, dtype=np.int64)
            for v in corners)
    if type(size) not in (tuple, list) or len(size) != 2:
        boxes = facade_point_boxes(x, y, 0, 0, *size)
    else:
        boxes = _p8_views(_point_box_stream(x, y, 0, 0, size[0], size[1]), True)
    # The layer factory also accepts these typed views of the native result.
    cols = tidy_rings(*boxes, _native=True)
    return tuple(_p3_buffer(v) for v in cols)


def _operand_flat_count(layer):
    from davinci import flatness
    try:
        if not RouteOperand.polygon(_route_kind(object.__getattribute__(layer, "_lay_type"))):
            return None
        from davinci._core import Layout, _placement_counts
        if type(getattr(layer, "_layout", None)) is not Layout:
            return int(flatness._flat_size(layer))
        if flatness._is_flat_already(layer):
            return int(layer.size)
        variants = frame_variants(layer)
        if variants is None:
            return None
        cells, mult = _placement_counts(layer._layout, True)
        return p7_row_count(mult, p7_take(cells, variants, _native=True))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        pass
    return None


cdef class _OperandMergedSlot:
    def __get__(self, layer, cls):
        if layer is None:
            return self
        value = self.member.__get__(layer, cls)
        if value is not None:
            return value
        cdef _LayerState owner = _layer_state_slot.__get__(layer, cls)
        return False if owner.native.pending_merge() else None

    def __set__(self, layer, value):
        cdef _LayerState owner
        try:
            owner = _layer_state_slot.__get__(layer, type(layer))
        except AttributeError:
            owner = _LayerState()
            _layer_state_slot.__set__(layer, owner)
        owner.native.pending_merge(value is False)
        self.member.__set__(layer, None if value is False else value)

    def __delete__(self, layer):
        self.member.__delete__(layer)
        cdef _LayerState owner = _layer_state_slot.__get__(layer, type(layer))
        owner.native.pending_merge(False)


def _operand_handle_slots(cls):
    cdef _OperandMergedSlot merged = _OperandMergedSlot()
    merged.member = cls.__dict__["_mhandle"]
    cls._mhandle = merged
    cdef _LayerScalar flag
    for name, field in (("_split", route_split_field()), ("_outline", route_outline_field())):
        flag = _LayerScalar()
        flag.name, flag.field = name, field
        setattr(cls, name, flag)
    return cls


cdef RouteView _route_view(merged, rows) noexcept:
    return RouteOperand.view(merged is False, merged is not None, rows is not None)


def _operand_held(layer):
    merged = layer._mhandle
    cdef RouteView state = _route_view(merged, None)
    if state == RouteView.Pending:
        return None
    return merged if state == RouteView.Merged else layer._handle


def _operand_join_order(left, right, share):
    if type(left) is Region and type(right) is Region and type(share) is float:
        return RouteOperand.join_order((<Region>left)._impl.get()[0], (<Region>right)._impl.get()[0], share)
    first = int(left.count()) <= int(right.count())
    small, large = (left, right) if first else (right, left)
    if int(small.count()) > int(large.count()) * share:
        return 0
    return 1 if first else -1


cdef int _route_pair_probe(void* ctx, RouteProbe query) except -1:
    from davinci._cppcmds import _deep_pair_wanted
    from davinci._cpphier_cover import cover_takes
    left, right = <object>ctx
    if query == RouteProbe.Cover:
        return bool(cover_takes(left, right))
    if query == RouteProbe.BuiltPair:
        return bool(_deep_pair_wanted(left, right, built_ok=True))
    return bool(_deep_pair_wanted(left, right))


def _operand_lift(layer, other, op, native_only):
    from functools import partial
    from davinci._cppcmds import _deep_lifted
    pair = layer, other
    cdef RouteLift choice = RouteOperand.lift(op in ("and", "not"), <void*>pair, _route_pair_probe)
    if choice == RouteLift.Fresh:
        return partial(_deep_lifted, layer, other, op, native_only=native_only)
    if choice == RouteLift.Built:
        return partial(_deep_lifted, layer, other, op, built_ok=True, native_only=native_only)


def _operand_stitchable(name, handle):
    cdef unique_ptr[CPolygonSet] repaired
    cdef bint ok
    cdef Region region
    if type(handle) is Region:
        region = handle
        with nogil:
            ok = RouteOperand.stitchable(region._impl.get()[0], repaired)
        if ok:
            return region if repaired.get() == NULL else Region.wrap(move(repaired), region.layer_key)
    elif handle.exportable():
        return handle
    else:
        placed = handle.with_stranded_holes_placed()
        if placed is not None and placed.exportable():
            return placed
    raise NotImplementedError(f"{name}: a hole of the answer is not inside its hull, "
                              "so its rings cannot be stitched")


def _operand_rectilinear(x, y, sizes):
    if isinstance(x, _PinnedColumn):
        if not len(x):
            return True
    elif not x.size:
        return True
    return not port_p2_rows_sloped(x, y, sizes)


cdef Region _route_merge(uint32_t key, object pieces):
    cdef Region region
    cdef CFlatBuildCounts counts
    cdef size_t rings = 0
    cdef unique_ptr[CPolygonSet] got
    cdef uint64_t before, fallen
    if type(pieces) is not Region:
        return Region.from_spans(key, *pieces.hull_and_hole_rings(), clockwise=True)
    region = pieces
    before, fallen = c_strip_merge_fallbacks(), c_strip_merge_fallback_rings()
    with nogil:
        got = RouteOperand.merge_rows(region._impl.get()[0], key, counts, rings)
    out = Region.wrap(move(got), key, &counts)
    _warn_if_strips_fell_back(before, fallen, rings)
    return out


def _operand_region(layer):
    from davinci import _cppcmds, _flatlog
    from davinci._cppheld import region_built, region_read, take_lent_region
    from davinci.cpproute import _key

    merged = layer._mhandle
    rows = layer._handle if merged is None else None
    cdef RouteView state = _route_view(merged, rows)
    if state == RouteView.Pending:
        ticket = _flatlog.start(layer, "derived / flat result")
        layer._mhandle = _route_merge(_key(layer), layer._handle)
        _flatlog.finish(ticket, layer._mhandle)
        return layer._mhandle
    if state == RouteView.Merged:
        return merged
    if state == RouteView.Rows:
        region_read(layer)
    elif _operand_empty(layer._source):
        layer._handle = Region.empty(_key(layer))
    else:
        _cppcmds.release_forgotten()
        lent = take_lent_region(layer)
        layer._handle = _cppcmds._bridged_region(layer._source, _key(layer)) if lent is None else lent
        if layer._is_read():
            region_built(layer)
    return layer._handle


def _operand_edge_handle(layer):
    from davinci.cpproute import _key
    from davinci._cppcmds import _edge_rows
    cdef uint32_t key
    if layer._handle is None:
        if _operand_empty(layer._source):
            key = _key(layer)
            layer._handle = Edges.wrap(edge_rows_i64(key, <const int64_t*>NULL, 0, True), key)
        else:
            try:
                layer._handle = Edges.from_rows(_key(layer), _edge_rows(layer._source, owned=True))
            except (OverflowError, TypeError, ValueError) as exc:
                raise NotImplementedError(str(exc)) from exc
    return layer._handle


cdef class _RouteRings:
    cdef object column(self, int i, bint native):
        ref = self.headers[i] if self.headers is not None else None
        header = ref() if ref is not None else None
        if header is not None:
            return header
        return self.pins[i] if native else np.asarray(self.pins[i])

    cdef tuple columns(self, bint native):
        # A live public view retains its header edits. The command cache owns
        # only the native allocations when the last reader drops those views.
        if self.headers is None and native:
            return self.pins
        result = tuple(self.column(i, native) for i in range(3))
        if not native:
            self.headers = tuple(_column_weakref.ref(header) for header in result)
        return tuple(result)


cdef object _route_ring_cache(layer):
    cdef _RouteRings stream
    cdef Region region
    cdef vector[TypedSpan] result
    cached = layer._rings
    if cached is None:
        handle = layer._cpp_rows_handle()
        if type(handle) is Region:
            region = handle
            result = RouteOperand.rings(region._impl.get()[0])
            stream = _RouteRings()
            stream.pins = tuple(_p3_handle(result[i], numpy_dtype=True) for i in range(3))
            cached = stream
        else:
            cached = handle.rings()
        layer._rings = cached
    return cached


def _operand_cached_rings(layer, bint native=False):
    cached = _route_ring_cache(layer)
    return (<_RouteRings>cached).columns(native) if type(cached) is _RouteRings else cached


def _operand_cached_sizes(layer):
    from davinci.cpproute import CppLayer
    rings = layer._cpp_rings
    if getattr(rings, "__func__", None) is not CppLayer._cpp_rings:
        return rings()[2]
    cached = _route_ring_cache(layer)
    if type(cached) is not _RouteRings:
        return cached[2]
    cdef _RouteRings stream = cached
    sizes = stream.column(2, False)
    previous = stream.headers or (None, None, None)
    stream.headers = previous[:2] + (_column_weakref.ref(sizes),)
    return sizes


def _operand_row_stream(layer, bint native):
    from davinci._cppcmds import _bridged_rows
    from davinci._cppops import _kind
    from davinci.cpproute import CppLayer
    if layer._cpp_hollow():
        if native and type(layer)._cpp_rings is CppLayer._cpp_rings:
            return _operand_cached_rings(layer, True)
        return layer._cpp_rings()
    if _kind(layer) == "polygon" and _operand_empty(layer._source):
        empty = p3_projection_buffer_v1(0, True) if native else np.empty(0, dtype=np.int64)
        return empty, empty, empty
    return _bridged_rows(layer._source, _native=native)


def _operand_rows_region(layer):
    from davinci.cpproute import _key
    from davinci._cppcmds import CppCommandsMixin
    if layer._cpp_hollow():
        return layer._cpp_rows_handle()
    stored = _layer_operand_region(layer)
    if stored is not None:
        return stored
    key = _key(layer)
    columns = (_operand_row_stream(layer, True) if type(layer)._cpp_stream is CppCommandsMixin._cpp_stream
               else layer._cpp_stream())
    return Region.from_rings(key, *columns, merge=False)


def _operand_view_owner(layer, rows_handle):
    from davinci._cppops import _kind
    from davinci.cpproute import CppLayer, MergedView, _set_slot
    own = layer._mhandle if _set_slot(layer, "_split") else layer._handle
    if layer._cpp_hollow() and own is rows_handle:
        return layer
    owner = _set_slot(layer, "_mview")
    cached = isinstance(owner, CppLayer)
    cdef bint deferred = isinstance(owner, MergedView)
    cdef RouteViewOwner reuse = RouteOperand.view_owner(deferred, cached, cached and owner._handle is rows_handle)
    if reuse == RouteViewOwner.Delegate:
        return owner._cpp_view_owner(rows_handle)
    if reuse == RouteViewOwner.Cached:
        return owner
    born = CppLayer.born(_kind(layer), layer, rows_handle)
    object.__setattr__(born, "_kept_as_view", True)
    if not deferred:
        object.__setattr__(layer, "_mview", born)
    return born


def _operand_owner_id(layer, rows_handle):
    from davinci._cppops import _kind
    from davinci.cpproute import _set_slot, reserve_owner
    if _kind(layer) == "edge" and RouteOperand.row_origin(True, <void*>layer, _route_layer_probe) == RouteOrigin.StoredEdges:
        base = _set_slot(layer, "_lay_id")
        if base is None:
            raise NotImplementedError("an unregistered edge layer has no rows to reference")
        return base, _set_slot(layer, "_edge_owner_id")
    base = reserve_owner(layer._cpp_view_owner(rows_handle))
    return base, (base if _kind(layer) == "edge" else None)


def _operand_reference(layer, kind, rows_handle, rows, merged):
    from davinci.layer import Layer
    within = _p2_reference_rows(rows)
    cdef RouteOrigin origin = RouteOperand.row_origin(kind == "edge", <void*>layer, _route_layer_probe)
    if layer.is_ref and origin != RouteOrigin.View and rows_handle is layer._handle:
        parent = layer._buffer_index_ref
        base = layer._ref_base_id
        index = _p2_compose_reference(parent, within)
        edge_owner, clean = layer._edge_owner_id, layer._clean
    else:
        (base, edge_owner), index = layer._cpp_owner_id(rows_handle), within
        clean = merged is None
    ref = Layer(kind + "_ref", layer._layer, layer._datatype, layout=layer._layout)
    ref._ref_base_id, ref._index_ref = base, index
    ref._clean, ref._edge_owner_id = clean, edge_owner
    return ref


def _operand_selection(name, whole, picked):
    cdef cppbool reordered = False
    cdef vector[int64_t] positions
    cdef TypedSpan span
    if whole is picked:
        rows = facade_sequence(whole.count(), increment=True, _native=type(whole) in (Edges, Region))
        return rows, whole
    if type(whole) is Region and type(picked) is Region:
        positions = subset_rows((<Region>whole)._impl.get()[0], (<Region>picked)._impl.get()[0])
    elif type(whole) is Edges and type(picked) is Edges:
        positions = subset_edge_rows((<Edges>whole)._impl.get()[0], (<Edges>picked)._impl.get()[0])
    else:
        # External selection providers may repeat a row and expect array arguments.
        raw = whole.rows_of(picked)
        try:
            rows, changed = facade_selection_rows(raw)
        except ValueError as exc:
            raise NotImplementedError(f"{name}: a kept row is not one of the receiver's") from exc
        if changed:
            picked = whole.select(rows)
        return rows, (whole if picked is not whole and len(rows) == whole.count() else picked)
    try:
        with nogil:
            span = RouteOperand.selection(positions, reordered)
    except ValueError as exc:
        raise NotImplementedError(f"{name}: a kept row is not one of the receiver's") from exc
    rows = pinned_column_v1(None, span)
    if reordered:
        picked = whole.select(rows)
    if len(rows) == whole.count():
        picked = whole
    return rows, picked


def _operand_ring_sizes(handle):
    cdef TypedSpan sizes
    if type(handle) is not Region:
        return handle.rings()[2]
    sizes = RouteOperand.ring_sizes((<Region>handle)._impl.get()[0])
    return pinned_column_v1(None, sizes).export()


def _operand_reference_edges(layer):
    index = _route_raw(layer, "_index_ref")
    return _operand_edge_columns(layer, index, layer._handle, True)


cdef object _operand_edge_columns(layer, index, handle, bint reference):
    from davinci.arrays import EdgeArray
    from davinci.cpproute import _checked_width, _width
    from davinci.layer import Layer
    cdef vector[int32_t] packed
    cdef vector[shared_ptr[P8Buffer]] coords
    cdef int width
    if type(handle) is Edges:
        edges_from_edge_set((<Edges>handle)._impl.get()[0], True, packed)
        count = packed.size() // 4
        if reference and count != _p2_reference_size(index):
            return Layer.edge_array.fget(layer)
        width = _P8_TYPES[np.dtype(_width(layer._layout)).name]
        with nogil:
            coords = RouteOperand.endpoints(packed, width)
        fields = _p8_views(coords, True)
    else:
        table = handle.rows()
        count = table.shape[0]
        if reference and count != _p2_reference_size(index):
            return Layer.edge_array.fget(layer)
        dtype = _checked_width(_width(layer._layout), *(table[:, i] for i in range(4)))
        fields = tuple(facade_column(table[:, i], dtype, _native=True) for i in range(4))
    ids = (facade_column(index, "int64", _native=True) if reference
           else facade_sequence(count, increment=True, _native=True))
    return EdgeArray(ids, *fields)


cdef bint _route_i64(value):
    return type(value) is int and -2**63 <= value < 2**63


def _operand_near_partner(rows, minimum):
    if rows is None:
        return False
    if _route_i64(rows) and _route_i64(minimum):
        return RouteOperand.near_partner(rows, minimum)
    return not (rows < minimum)


cdef object _route_unbounded = object()


def _operand_small_beside(rows, partner, share, maximum=_route_unbounded):
    if rows is None:
        return False
    if (_route_i64(rows) and _route_i64(partner) and _route_i64(share)
            and (maximum is _route_unbounded or _route_i64(maximum))):
        return RouteOperand.small_beside(rows, partner, share, 0x7fffffffffffffff if maximum is _route_unbounded else maximum)
    # Foreign settings preserve their own numeric coercion and comparison.
    return not ((maximum is not _route_unbounded and rows > maximum) or rows * share > partner)


def _operand_reached(layer, x, y, sizes, reach, share, clockwise):
    from davinci.cpproute import _key
    n = len(sizes) if isinstance(sizes, _PinnedColumn) else int(sizes.shape[0])
    key = _key(layer)
    limit = (RouteOperand.reach_limit(n, share) if type(n) is int and 0 <= n < 2**64
             and type(share) is int and 0 < share < 2**64 else n // share)
    if type(reach) is not Region or not all(isinstance(c, _PinnedColumn) for c in (x, y, sizes)):
        # External columns are re-admitted after a declined split.
        result = Region.split_spans_by_reach(key, x, y, sizes, reach, limit, clockwise=clockwise, op="near")
        if result is None:
            return Region.from_spans(_key(layer), x, y, sizes, clockwise=clockwise)
        return result
    cdef uint32_t native_key = key
    cdef uint64_t most = limit
    cdef bint oriented = clockwise
    cdef _RingInputs stream = _admit_stream(x, y, sizes, True, True, False, True)
    cdef CRegionColumns columns = _region_columns(stream)
    cdef CFlatBuildCounts counts
    cdef cppbool full = False
    cdef unique_ptr[CPolygonSet] rows
    cdef uint64_t before = c_strip_merge_fallbacks(), fallen = c_strip_merge_fallback_rings()
    with nogil:
        rows = RouteOperand.reached_part(columns, native_key, (<Region>reach)._impl.get()[0],
                                         most, oriented, full, counts)
    _warn_if_strips_fell_back(before, fallen, columns.rings)
    return Region.wrap(move(rows), native_key, &counts if full else NULL)


cdef int _route_read_probe(void* ctx, RouteProbe query) except -1:
    from davinci._cppcmds import _checked_carrier, _kind, _raw
    source = <object>ctx
    if query == RouteProbe.SourceRead:
        return bool(source._is_read())
    if query == RouteProbe.PolygonSource:
        return _kind(source) == "polygon"
    if query == RouteProbe.RawSource:
        return bool(_raw(source))
    try:
        _checked_carrier(source)
    except NotImplementedError:
        return False
    return True


def _operand_pending_read(source):
    return source is not None and RouteOperand.pending_read(<void*>source, _route_read_probe)


def _operand_copy_slots(source, target, names):
    # Identical buffer descriptors can transfer their native owner directly.
    # Counted registry properties still run in copy order, layout first.
    from davinci.cpproute import CppLayer, MergedView, JoinedRows
    builtin = (_layer_base, CppLayer, MergedView, JoinedRows)
    source_type, target_type = type(source), type(target)
    standard = source_type in builtin and target_type in builtin
    for name in names:
        descriptor = None
        if standard and (name == "_raw_rows" or name.startswith("_buffer_")):
            descriptor = getattr(source_type, name, None)
        direct = isinstance(descriptor, _LayerBufferSlot) and descriptor is getattr(target_type, name, None)
        try:
            if direct:
                value = (<_LayerBufferSlot>descriptor).member.__get__(source, type(source))
            else:
                value = object.__getattribute__(source, name)
        except AttributeError:
            continue
        if direct:
            (<_LayerBufferSlot>descriptor).member.__set__(target, value)
        else:
            object.__setattr__(target, name, value)


cdef bint _route_fits(value, dtype) except -1:
    cdef list keep = []
    cdef P8Column first
    cdef int width
    cdef int64_t stride = 0, fields = 1
    if not isinstance(value, _PinnedColumn) and value.ndim == 2:
        if (dtype is not np.int32 or type(value) is not np.ndarray or not value.dtype.isnative
                or value.dtype.name not in _P8_TYPES):
            # Preserve ordered conversion for labelled, swapped and foreign columns.
            return all(facade_fits(value[:, i], dtype) for i in range(value.shape[1]))
        fields = value.shape[1]
        if not fields:
            return True
        stride = value.strides[1]
        value = value[:, 0]
    first = _p8_column(value, keep)
    width = _P8_TYPES[np.dtype(dtype).name]
    with nogil:
        return RouteOperand.fits_table(first, stride, fields, width)


def _operand_checked_width(width, columns):
    if width is not np.int64:
        for value in columns:
            if not _route_fits(value, width):
                raise OverflowError("the route's answer has a coordinate that does not fit the run's int32 width")
    return width


def _operand_materialise(layer, reserved):
    from davinci.cpproute import CppLayer, _edge_layer, _from_record, _polygon_layer
    if reserved is not None:
        return _from_record(layer, layer._layout.store.base(reserved))
    if layer._lay_type == "edge":
        handle = layer._handle
        if type(handle) is not Edges:
            return _edge_layer(layer, handle.rows())
        array = _operand_edge_columns(layer, None, handle, False)
        full = _layer_base("edge", layer._layer, layer._datatype, edge_array=array, layout=layer._layout)
        full._register(layer._layout.store, is_original=False)
        full._edge_owner_id = full.lay_id
        return full
    rings = layer._cpp_rings
    columns = (_operand_cached_rings(layer, True) if getattr(rings, "__func__", None) is CppLayer._cpp_rings
               else rings())
    return _polygon_layer(layer, *columns, clean=layer._cpp_rows_merged())


def _operand_saved_slot(layer, name):
    # Saving an owner's raw stream or net column must not request its public arrays.
    if name in ("_raw_rows", "_buffer_net"):
        from davinci.cpproute import CppLayer, MergedView, JoinedRows
        if type(layer) in (CppLayer, MergedView, JoinedRows):
            slot = getattr(type(layer), name, None)
            if isinstance(slot, _LayerBufferSlot):
                return (<_LayerBufferSlot>slot).member.__get__(layer, type(layer))
    return object.__getattribute__(layer, name)


cdef int _route_release_probe(void* ctx, RouteProbe query) except -1:
    layer = <object>ctx
    if query == RouteProbe.AdoptedRead:
        return layer._source is not None and bool(layer._is_read())
    if query == RouteProbe.Hollow:
        return bool(layer._cpp_hollow())
    try:
        return _route_raw(layer, "_index_ref") is not None
    except AttributeError:
        return False


def _operand_release(layer, read_forgotten, release_forgotten):
    from davinci.layer import Layer
    cdef RouteRelease action = RouteOperand.release(<void*>layer, _route_release_probe)
    if action == RouteRelease.Read:
        read_forgotten(layer)
        return None
    if action == RouteRelease.Product:
        released = Layer.forget(layer)
    else:
        layer._invalidate()
        released = action == RouteRelease.Owner
    release_forgotten()
    return released


def _operand_born(cls, kind, like, handle, merged):
    from davinci.cpproute import CppLayer, JoinedRows, MergedView
    obj = cls.__new__(cls)
    number, datatype, layout = like._layer, like._datatype, like._layout
    cdef _LayerState state
    # Custom facades may observe every individual descriptor assignment.
    if cls is type(obj) and cls in (CppLayer, MergedView, JoinedRows) and _route_i64(number) and _route_i64(datatype):
        state = _LayerState()
        state.native = route_hollow_state(number, datatype)
        object.__setattr__(obj, "_lay_type", kind)
        _layer_state_slot.__set__(obj, state)
        object.__setattr__(obj, "_layout", layout)
        object.__setattr__(obj, "_net", None)
        object.__setattr__(obj, "_net_frame", None)
        object.__setattr__(obj, "_props", None)
        object.__setattr__(obj, "_handle", handle)
        object.__setattr__(obj, "_rings", None)
        object.__setattr__(obj, "_mhandle", merged)
        object.__setattr__(obj, "_source", None)
    else:
        for name, value in (("_lay_type", kind), ("_layer", number), ("_datatype", datatype),
                            ("_layout", layout), ("_valid", True), ("_raw", False), ("_net", None),
                            ("_net_frame", None), ("_props", None), ("_edges_merged", False),
                            ("_handle", handle), ("_rings", None), ("_mhandle", merged),
                            ("_source", None), ("_split", False)):
            object.__setattr__(obj, name, value)
    return obj


def _operand_joined_handle(layer):
    # A join answer's rows: concatenated from its operands on the first read.
    from davinci.cpproute import CppLayer, _HANDLE_SLOT
    got = _HANDLE_SLOT.__get__(layer, CppLayer)
    operands = None if got is not None else layer._joperands
    if RouteOperand.joined_handle(got is not None, operands is not None) == RouteJoin.Concatenate:
        got = _operand_concatenated(operands)
        _HANDLE_SLOT.__set__(layer, got)
    return got


def _operand_joined_built(layer):
    from davinci.cpproute import CppLayer, _HANDLE_SLOT
    return _HANDLE_SLOT.__get__(layer, CppLayer) is not None


def _operand_joined_pending(layer):
    built = _operand_joined_built(layer)
    if RouteOperand.joined_pending(built, bool(object.__getattribute__(layer, "_valid"))):
        return layer._joperands
    return None


def _operand_joined_hollow(layer, base):
    return True if layer._joperands is not None else base(layer)


def _operand_joined_invalidate(layer, base):
    from davinci.cpproute import _set_slot
    releases = _set_slot(layer, "_jholds") or ()
    object.__setattr__(layer, "_joperands", None)
    object.__setattr__(layer, "_jholds", ())
    base(layer)
    for release in releases:  # loop-ok: operands
        release()


def _operand_joined_forget(layer, base):
    from davinci.layer import _kept_view
    kept = _kept_view(layer)
    if RouteOperand.joined_forget(kept, kept or _operand_joined_built(layer)) == RouteJoinForget.Route:
        return base(layer)
    layer._check()
    layer._invalidate()
    return True


def _operand_concatenated(operands):
    # Every operand is admitted in order, then the rows are joined once.
    cdef Region first = None
    cdef Region mine
    cdef vector[CPolygonSet*] rest
    cdef list keep = []
    for operand in operands:  # loop-ok: operands
        if not object.__getattribute__(operand, "_valid"):
            raise RuntimeError("a join's operand was forgotten before its rows were read")
        mine = operand._cpp_rows_region()
        if mine is None:
            raise TypeError("a join's operand has no rows")
        if first is None:
            first = mine
        else:
            rest.push_back(mine._impl.get())
            keep.append(mine)
    if first is None or rest.empty():
        return first
    return Region.wrap(RouteOperand.concatenate(first._impl.get()[0], rest), first.layer_key)


def _operand_from_record(like, record):
    if RouteOperand.owner_shape(record.lay_type == "edge", False) == RouteShape.EdgeColumns:
        out = _layer_base("edge", like._layer, like._datatype, edge_array=record.edge_array, layout=like._layout)
        out._edge_owner_id = record.lay_id
    else:
        out = _layer_base.from_vertices(like._layer, like._datatype, record.x, record.y, record.sizes,
                                        polygon_array=record.polygon_array, layout=like._layout)
        out._offsets = record.offsets
        out._clean = like._cpp_rows_merged()
    out._lay_id = record.lay_id
    return out


def _operand_reserve_owner(layer):
    import functools
    from davinci.cpproute import _set_slot, _width
    held = _set_slot(layer, "_lay_id")
    if RouteOperand.owner_plan(held is not None, False) == RoutePlan.Held:
        return held
    handle, kind = layer._cpp_rows_handle(), layer._lay_type
    key = (layer._layer, layer._datatype, _width(layer._layout))
    # The builder holds the rows' handle and plain values, never a layer.
    # An edge owner is reserved like a polygon one, not registered at once:
    # the store drops a reserved id's builder with its last claim, so the
    # edge set's cache does not outlive the layers that could read it, and
    # a selection naming a few edges never copies every edge of its owner
    # into columns. It is described (layer, datatype, kind, count), so a
    # question about the owner itself is answered without building it.
    build = functools.partial(_operand_build, kind, key, handle)
    store = layer._layout.store
    described = None
    if RouteOperand.owner_plan(False, kind == "edge") == RoutePlan.Edge:
        described = (layer._layer, layer._datatype, "edge", int(handle.count()))
    lay_id = store.reserve(build, described)
    object.__setattr__(layer, "_lay_id", lay_id)
    return lay_id


def _operand_build(kind, key, handle, store, lay_id):
    from davinci import cpproute
    cpproute._register_rows(kind, key, handle, store, lay_id)


def _operand_register_rows(kind, key, handle, store, lay_id):
    layer, datatype, width = key
    data = handle.rows() if kind == "edge" else handle.rings()
    out = _operand_owner_over(kind, layer, datatype, width, None, data)
    out._register(store, is_original=False, lay_id=lay_id)


def _operand_owner_over(kind, layer, datatype, width, layout, data):
    from davinci.arrays import EdgeArray, PolygonArray
    cdef bint edge = kind == "edge"
    cdef RouteShape shape = RouteOperand.owner_shape(edge, edge and type(data) is _P4EdgeRows)
    if shape == RouteShape.EdgeRows:
        return _layer_base("edge", layer, datatype, edge_array=data.edge_array(width, True), layout=layout)
    if shape == RouteShape.EdgeColumns:
        width = _operand_checked_width(width, tuple(data[:, i] for i in range(4)))
        cols = [facade_column(data[:, i], width) for i in range(4)]  # loop-ok: four columns
        ids = facade_sequence(data.shape[0], increment=True)
        return _layer_base("edge", layer, datatype, edge_array=EdgeArray(ids, *cols), layout=layout)
    x, y, sizes = data
    width = _operand_checked_width(width, (x, y))
    native = isinstance(x, _PinnedColumn)
    counts = facade_column(sizes, "uint32", _native=native)
    # These generated columns own their storage; their deferred facts are built
    # before the layout used for identity and registration is attached.
    out = _layer_base.from_vertices(
        layer, datatype,
        facade_column(x, width, _native=native),
        facade_column(y, width, _native=native),
        facade_column(sizes, "int64", _native=native),
        polygon_array=PolygonArray(facade_sequence(len(counts), "uint32", _native=native), counts),
        layout=None)
    out._layout = layout
    return out


def _operand_polygon_layer(like, x, y, sizes, clean=True):
    from davinci.cpproute import _width
    out = _operand_owner_over("polygon", like._layer, like._datatype, _width(like._layout),
                              like._layout, (x, y, sizes))
    out._register(like._layout.store, is_original=False)
    out._clean = clean
    return out


def _operand_edge_layer(like, rows):
    from davinci.cpproute import _width
    out = _operand_owner_over("edge", like._layer, like._datatype, _width(like._layout),
                              like._layout, rows)
    out._register(like._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    return out


def _operand_pair_layer(like, first, second):
    from davinci.arrays import EdgePairArray
    from davinci.cpproute import _answer_width, _width
    if RouteOperand.pair_rows(isinstance(first, _P3Column)) == RoutePairs.Markers:
        from davinci._cppchecks import _pair_layer
        pairs = _p3_marker_pairs(first, second, _width(like._layout) is np.int64)
        return _pair_layer(like, pairs, False)
    width = _answer_width(like._layout, first, second)
    cols = [facade_column(side[:, i], width)
            for side in (first, second)  # loop-ok: two sides
            for i in range(4)]  # loop-ok: four columns
    sym = facade_sequence(int(first.shape[0]), "bool")
    out = _layer_base("edge_pair", like._layer, like._datatype,
                      edge_pair_array=EdgePairArray(*cols, symmetric=sym), layout=like._layout)
    out._register(like._layout.store, is_original=False)
    return out


def _operand_rows_for_nets(layer):
    from davinci._cpphier_cover import HierCoverLayer
    from davinci.cpproute import CppLayer, _set_slot
    cover = isinstance(layer, HierCoverLayer) and layer._ctable is not None
    route = isinstance(layer, CppLayer)
    cdef RouteNets plan = RouteOperand.net_rows(cover, route, route and bool(_set_slot(layer, "_split")))
    if plan == RouteNets.Cover:
        return layer.net_rows()
    if plan == RouteNets.Same:
        return layer
    return CppLayer.born("polygon", layer, layer._handle, merged=False)


def _operand_region_of(layer):
    from davinci._cppmeets import unkept_read_region
    from davinci.cpproute import CppLayer
    region = unkept_read_region(layer)
    return CppLayer.adopt(layer)._cpp_region() if region is None else region


def _operand_generated_layer(receiver, stream):
    from davinci.cpproute import CppLayer, _key
    if not RouteOperand.stream_answers(int(stream[2].shape[0])):
        return None
    x, y, sizes = (facade_column(c, "int64") for c in stream)  # loop-ok: ring columns
    try:
        region = Region.from_rings(_key(receiver), x, y, sizes, merge=True)
    except (ValueError, TypeError, OverflowError, ArithmeticError, RuntimeError, MemoryError):
        return None
    del x, y, sizes
    out = CppLayer.born("polygon", receiver, region)
    # the computed rows, for `raw()`
    object.__setattr__(out, "_raw_rows", stream)
    object.__setattr__(out, "_clean", True)
    return out
