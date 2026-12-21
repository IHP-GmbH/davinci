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
"""Layer ownership and row admission."""


def _layer_host_rows(rows, size, where, *, bint native=False):
    # Public int64 input, including a reversed stride, aliases its source.
    cdef _StreamInput admitted
    cdef vector[int64_t] words
    current = _p2_current_column(rows)
    if isinstance(current, _PinnedColumn):
        raw = current
        dtype = _p3_dtype((<_PinnedColumn>raw).span.kind())
        n = len(raw)
    else:
        raw = np.asarray(current)
        if raw.ndim != 1:
            raise ValueError(f"{where}: a reference array is one-dimensional, got shape {tuple(raw.shape)}")
        dtype, n = raw.dtype, raw.shape[0]
    if n and (not dtype.isnative or dtype.name not in ("uint8", "int8", "int16", "int32", "int64", "uint16", "uint32")):
        raise TypeError(f"{where}: reference indices must use an integer dtype")
    if dtype != np.int64:
        if n:
            admitted = _stream_input("rows", raw)
            with nogil:
                stream_fill64(words, admitted.column)
            raw = _p2_pin64(words)
        elif isinstance(raw, _PinnedColumn):
            raw = facade_sequence(0, _native=True)
        else:
            raw = raw.astype(np.int64, copy=False)
    cdef list held = []
    cdef P8Column column = _p8_column(raw, held)
    cdef RowWindow window
    with nogil:
        window = LayerState.host_window(column)
    if not window.ascending:
        raise ValueError(f"{where}: a reference array must be sorted ascending with no "
                         f"repeats -- it is a SET of the referenced layer's rows")
    if n and (window.first < 0 or window.last >= int(size)):
        raise ValueError(f"{where}: reference names rows {window.first}..{window.last} of a "
                         f"layer with {int(size)} rows")
    return raw if native else _store_export(raw)


def _layer_take_net(column, rows):
    current = _p2_current_column(column)
    if isinstance(current, _P3Column) or (isinstance(rows, _P3Column) and type(current) is np.ndarray):
        from davinci._port_p8_cmds import _selection_gather
        return _selection_gather(current, rows)
    return _layer_take(current, rows)


def _layer_pick(handle, rows):
    cdef Edges edges
    cdef _P2RowInput admitted
    cdef P2RowSpan within
    cdef vector[uint8_t] mask
    if type(handle) is Edges and isinstance(rows, _PinnedColumn):
        edges = handle
        admitted = _p2_row_input(rows)
        within = admitted.span()
        mask.assign(edges._impl.get().size(), 0)
        if within.size():
            mark_rows(within.data(), within.size(), mask)
        return Edges.wrap(edges._impl.get().select_by_mask(mask), edges.layer_key)
    return handle.select(rows)


cdef bint _layer_import_pairs(PairRows out, object array) except -1:
    cdef bint narrow = out.dtype == np.int32
    cdef list keep = []
    cdef P8Column columns[9]
    cdef CP4Coord words
    cdef P8Column bytes_column, empty
    cdef shared_ptr[P8Buffer] normalized
    cdef size_t field
    cdef bint symmetric = False
    # Packed rows have their own import path. For a table, admit its nine
    # handles before copying. Changed public headers use the pair converter.
    for field, name in enumerate((*_PAIR_NAMES, "symmetric")):
        raw = _array_raw(array, name)
        if field == 8 and raw is None:
            break
        if not isinstance(raw, (_RecordColumn, _PinnedColumn)) or _store_header(raw) is not None:
            return False
        columns[field] = _layer_view(raw, keep)
        if field == 8:
            if columns[field].type not in (_P8_TYPES["uint8"], _P8_TYPES["bool"]) or columns[field].stride != 1:
                return False
            symmetric = True
        elif columns[field].type == I32:
            if columns[field].stride != 4 or <uintptr_t>columns[field].data % 4:
                return False
        elif columns[field].type == I64:
            if columns[field].stride != 8 or <uintptr_t>columns[field].data % 8:
                return False
        else:
            return False
    for field in range(8):
        if columns[field].type == I32:
            words = CP4Coord(<const int32_t*>columns[field].data, columns[field].size)
        else:
            words = CP4Coord(<const int64_t*>columns[field].data, columns[field].size)
        out._coords.import_column(field, words, out.size, narrow)
    if symmetric:
        if columns[8].type == _P8_TYPES["bool"]:
            # The pair carrier casts bool to uint8. A writable bool array can
            # hold true bytes other than one if it was edited through a byte view.
            bytes_column = columns[8]
            bytes_column.type = _P8_TYPES["uint8"]
            with nogil:
                normalized = p8_convert(bytes_column, columns[8].type, empty, False)
            columns[8] = buffer_column(normalized.get()[0])
        out._coords.import_symmetry(<const uint8_t*>columns[8].data, columns[8].size, out.size)
    return True


def _layer_operand_region(operand):
    from davinci._core import Layout
    from davinci.cpproute import CppLayer, _key
    from davinci.flatness import _is_flat_already

    if type(operand) is not CppLayer:
        return None
    source = operand._source
    if (type(source) is not _layer_base or source._lay_type != "polygon" or not source._valid or
            type(source._layout) is not Layout or not _is_flat_already(source)):
        return None
    if source._layout.coord_width == "int64":
        source._at_run_width()
    raw = tuple(_p2_current_column(getattr(source, name))
                for name in ("_buffer_x", "_buffer_y", "_buffer_sizes", "_buffer_offsets"))
    for value in raw:
        if isinstance(value, _PinnedColumn):
            if not (<_PinnedColumn>value)._export_view.writable:
                return None
        elif (type(value) is not np.ndarray or value.ndim != 1 or not value.dtype.isnative or
              not value.flags.writeable or value.dtype.name not in _P8_TYPES):
            return None
    cdef list keep = []
    cdef P8Column x = _layer_view(raw[0], keep), y = _layer_view(raw[1], keep)
    cdef P8Column counts = _layer_view(raw[2], keep), offsets = _layer_view(raw[3], keep)
    if (x.type not in (I32, I64) or y.type != x.type or x.size != y.size or
            counts.type != I64 or offsets.type != I64 or not counts.size or offsets.size != counts.size + 1):
        return None
    cdef _P2RowInput ss = _p2_row_input(raw[2]), oo = _p2_row_input(raw[3])
    cdef P2RowSpan sizes = ss.span(), full = oo.span()
    cdef P2RowSpan starts = P2RowSpan(full.data(), sizes.size())
    with nogil:
        p2_check_windows(sizes, starts, x.size)
    return Region.from_rings(_key(operand), raw[0], raw[1], raw[2], merge=False)


def _layer_checked_rows(rows, size, where, *, bint native=False):
    if isinstance(rows, (list, tuple)) and not rows:
        return facade_sequence(0, _native=native)
    raw = _p2_current_column(rows)
    if isinstance(raw, _PinnedColumn):
        dtype, n = _p3_dtype((<_PinnedColumn>raw).span.kind()), len(raw)
    else:
        raw = np.asarray(raw.cpu().numpy() if hasattr(raw, "cpu") else raw)
        if raw.ndim != 1:
            species = "a 1-D index array" if where == "output" else "a one-dimensional index array"
            raise ValueError(f"{where}: rows must be {species}")
        dtype, n = raw.dtype, raw.size
    if not n and where == "select":
        return facade_sequence(0, _native=native)
    if dtype.kind not in "iu" or (where == "select" and dtype.name == "uint64"):
        raise TypeError(f"{where}: rows must use an integer dtype (integer index positions)")
    cdef _P3Input admitted
    cdef list held = []
    cdef P8Column index
    cdef shared_ptr[P8Buffer] checked
    cdef int64_t count
    try:
        count = size
        if native and isinstance(raw, _PinnedColumn) and dtype == np.int64:
            admitted = _p3_input(raw)
            validate_select_index(admitted.data.rows, count)
            return raw
        index = _layer_view(raw, held)
        with nogil:
            checked = p8_rows(index, count)
        return _p8_view(checked, native)
    except (IndexError, OverflowError) as exc:
        raise ValueError("rows must lie inside the layer") from exc


def _layer_flat_columns(sizes):
    cdef list keep = []
    cdef P8Column counts = _layer_view(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = LayerState.flat_columns(counts)
    return _p8_views(out, True)


cdef tuple _layer_tidy_result(HCoordinates& out, bint narrow):
    if narrow:
        return (pinned_column_v1(None, p2_take_column[int32_t](out.x32, False)),
                pinned_column_v1(None, p2_take_column[int32_t](out.y32, False)), _p2_pin64(out.sizes))
    return _p2_pin64(out.x64), _p2_pin64(out.y64), _p2_pin64(out.sizes)


cdef int _layer_match_x(const StorageHandle& handle, uintptr_t address) except -1:
    return _store_record(handle).x.ctypes.data == address


cdef uintptr_t _layer_width_domain(value) except? 0:
    if type(value) is _CoordinateOverride:
        value = (<_CoordinateOverride>value).source
    if isinstance(value, _PinnedColumn) and (<_PinnedColumn>value)._refresh is not None:
        from davinci._core import LayerMemory
        owner = (<_PinnedColumn>value)._owner
        if type(owner) is LayerMemory:
            domain = owner.memory
            return <uintptr_t><PyObject*>domain
        return 1
    return 0


def _layer_read_owner(layer):
    from davinci._core import Layout
    from davinci.store import LayerStore
    raw = _layer_stream(layer, "_x")
    current = _slot_argument(raw)
    cdef uintptr_t address
    if isinstance(current, _PinnedColumn) and (<_PinnedColumn>current)._export_view.length:
        address = <uintptr_t>(<_PinnedColumn>current)._export_view.data
    else:
        address = _store_export(current).ctypes.data
    layout = layer._layout
    store = layout.store
    cdef StorageHandle match
    cdef uintptr_t width_domain = 0
    cdef bint wide = False
    if type(store) is LayerStore and not (<_LayerRegistry>store)._foreign_kinds:
        if type(layout) is Layout:
            domain = layout.memory
            width_domain, wide = <uintptr_t><PyObject*>domain, layout.coord_width == "int64"
        match = (<_LayerRegistry>store)._state.get().original_x(
            address, width_domain, wide, _layer_match_x)
        return _store_record(match) if match else None
    # A foreign registry supplies its ordered records and mutable x accessors.
    for record in store.originals("polygon"):
        if record.x.ctypes.data == address:
            return record


def _layer_export(value):
    return np.asarray(_store_export(value))


cdef P8Column _layer_view(object raw, list held) except *:
    if isinstance(raw, _RecordColumn):
        header = (<_RecordColumn>raw).header()
        if header is None:
            view = stored_view((<_RecordColumn>raw).col[0])
            if view.type >= 0:
                held.append(raw)
                return view
        raw = (<_RecordColumn>raw).export()
    raw = _p2_current_column(raw)
    if isinstance(raw, _PinnedColumn):
        return _p8_column(raw, held)
    return _array_argument(raw, held)


def _layer_wide(value, *, bint native=False):
    cdef list keep = []
    cdef P8Column column = _layer_view(value, keep)
    cdef P8Column empty
    cdef shared_ptr[P8Buffer] wide
    with nogil:
        wide = p8_convert(column, I64, empty, False)
    return _p8_view(wide, native)


def _layer_take(column, rows, *, bint native=True):
    if column is None:
        return None
    cdef list keep = []
    cdef P8Column src = _layer_view(column, keep)
    cdef P8Column idx
    cdef bint gather = rows is not None
    if gather:
        idx = _layer_view(rows, keep)
    cdef shared_ptr[P8Buffer] result
    with nogil:
        result = p8_convert(src, src.type, idx, gather)
    return _p8_view(result, native)


def _layer_polygon_columns(table, rows):
    return tuple(_layer_take(_array_raw(table, name), rows)
                 for name in ("cell_trans_id", "vertex_count", "_ortho", "_ring"))


cdef object _layer_stream(record, str name):
    field = getattr(type(record), name, None)
    if type(field) is ReadColumnSlot:
        return (<ReadColumnSlot>field).current(record)
    return getattr(record, name)


def _layer_net(layer):
    return _layer_stream(layer, "_net")


cdef object _layer_record_type():
    from davinci.store import StoredLayer
    return StoredLayer


def _layer_selected_facts(cols, rows, base):
    if base is None:
        return _layer_take(cols.ortho, rows), _layer_take(cols.ring, rows)
    cdef list keep = []
    xx, yy, ss = _layer_stream(base, "x"), _layer_stream(base, "y"), _layer_stream(base, "sizes")
    cdef P8Column x = _layer_view(xx, keep)
    cdef P8Column y = _layer_view(yy, keep)
    cdef P8Column sizes = _layer_view(ss, keep)
    cdef P8Column index = _layer_view(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = LayerState.selected_facts(x, y, sizes, index)
    return _p8_views(out, True)


def _layer_facts(x, y, sizes, *, bint native=False):
    cdef list keep = []
    cdef P8Column xx = _layer_view(x, keep), yy = _layer_view(y, keep), ss = _layer_view(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] flags
    with nogil:
        flags = p8_facts(xx, yy, ss)
    return _p8_views(flags, native)


def _layer_narrow(value):
    current = _slot_argument(value)
    if isinstance(current, _PinnedColumn):
        return (<_PinnedColumn>current).span.kind() == ColumnKind.Int32
    if isinstance(current, _RecordColumn):
        header = (<_RecordColumn>current).header()
        if header is None:
            return stored_view((<_RecordColumn>current).col[0]).type == I32
        current = header
    return current is not None and str(current.dtype) == "int32"

# The logical names stay visible to hollow-layer materialisation and claim-aware copies.
cdef tuple _layer_scalars = ("_layer", "_datatype", "_raw", "_clean", "_kept_as_view",
                             "_edges_merged", "_deep_rows", "_in_cells", "_edge_resolved", "_valid")
cdef object _layer_base, _layer_state_slot
cdef tuple _layer_logical_slots


cdef class _LayerState:
    pass


cdef class _LayerScalar:
    def __get__(self, instance, cls):
        if instance is None:
            return self
        cdef _LayerState owner
        try:
            owner = _layer_state_slot.__get__(instance, cls)
        except AttributeError:
            raise AttributeError(f"{type(instance).__name__!r} object has no attribute {self.name!r}") from None
        if owner.foreign is not None and self.field in owner.foreign:
            return owner.foreign[self.field]
        if not owner.native.has(self.field):
            raise AttributeError(f"{type(instance).__name__!r} object has no attribute {self.name!r}")
        value = owner.native.get(self.field)
        return value if self.field < 2 else bool(value)

    def __set__(self, instance, value):
        cdef _LayerState owner
        try:
            owner = _layer_state_slot.__get__(instance, type(instance))
        except AttributeError:
            owner = _LayerState()
            _layer_state_slot.__set__(instance, owner)
        if (type(value) is bool if self.field >= 2 else
                type(value) is int and -0x8000000000000000 <= value <= 0x7fffffffffffffff):
            owner.native.set(self.field, value)
            if owner.foreign is not None:
                owner.foreign.pop(self.field, None)
        else:
            if owner.foreign is None:
                owner.foreign = {}
            owner.foreign[self.field] = value
            owner.native.clear(self.field)

    def __delete__(self, instance):
        try:
            self.__get__(instance, type(instance))
        except AttributeError:
            raise AttributeError(self.name) from None
        cdef _LayerState owner = _layer_state_slot.__get__(instance, type(instance))
        if owner.foreign is not None:
            owner.foreign.pop(self.field, None)
        owner.native.clear(self.field)


cdef class _LayerAlias(_FormattedColumn):
    # The caller may still have a writable header over this numeric allocation.

    def export(self):
        return self.record.export()


cdef object _layer_buffer_argument(raw):
    if type(raw) is _LayerAlias:
        header = (<_LayerAlias>raw).record.header()
        if header is not None:
            return header
    if isinstance(raw, _RecordColumn):
        return (<_RecordColumn>raw).export()
    return raw


cdef object _layer_assigned_buffer(value):
    cdef _LayerAlias alias
    cdef _RecordColumn slot
    if type(value) is not np.ndarray:
        return value
    raw = _array_assigned(value)
    if isinstance(raw, _RecordColumn):
        slot = raw
        if (value.ndim == 1 and value.dtype.isnative and value.flags.aligned
                and value.dtype.name in _P8_TYPES and stored_view(slot.col[0]).type >= 0
                and slot.col.stride and slot.col.stride % slot.col.width == 0):
            alias = _LayerAlias.__new__(_LayerAlias)
            alias.record = slot
            alias.fmt = value.dtype.char.encode("ascii")
            alias._owner = slot.owner
            alias.span = LayerState.borrow(slot.handle)
            _admit_export(alias)
            return alias
    return raw


cdef class _LayerBufferSlot:
    def __get__(self, instance, cls):
        if instance is None:
            return self
        return _layer_buffer_argument(self.member.__get__(instance, cls))

    def __set__(self, instance, value):
        self.member.__set__(instance, _layer_assigned_buffer(value))

    def __delete__(self, instance):
        self.member.__delete__(instance)


cdef class _LayerRawRows:
    cdef tuple arguments(self):
        return tuple(_layer_buffer_argument(col) for col in self.columns)


cdef class _LayerRawSlot(_LayerBufferSlot):
    def __get__(self, instance, cls):
        cdef _LayerRawRows rows
        if instance is None:
            return self
        value = self.member.__get__(instance, cls)
        if type(value) is _LayerRawRows:
            rows = <_LayerRawRows>value
            if rows.public is None:
                rows.public = tuple(_store_export(col) for col in rows.arguments())
            return rows.public
        return value

    def __set__(self, instance, value):
        cdef _LayerRawRows rows
        if type(value) is tuple and len(value) == 3 and all(
                isinstance(col, _PinnedColumn) or type(col) is np.ndarray and _array_engine_owned(col) for col in value):
            rows = _LayerRawRows()
            rows.columns = tuple(_layer_assigned_buffer(col) for col in value)
            value = rows
        self.member.__set__(instance, value)


def _layer_raw_rows(layer, *, bint probe=False):
    field = getattr(type(layer), "_raw_rows", None)
    if type(field) is _LayerRawSlot:
        try:
            raw = (<_LayerRawSlot>field).member.__get__(layer, type(layer))
        except AttributeError:
            return layer._raw_rows
        if not probe and type(raw) is _LayerRawRows:
            return (<_LayerRawRows>raw).arguments()
        return raw
    return layer._raw_rows


def _layer_fields(cls):
    global _layer_base, _layer_state_slot, _layer_logical_slots
    _layer_base = cls
    _layer_state_slot = cls.__dict__["_owner_state"]
    names = []
    for name in cls.__slots__:
        if name == "_owner_state":
            names.extend(_layer_scalars[:2])
        else:
            names.append(name)
            if name == "_raw_rows":
                names.extend(("_raw", "_deep_rows", "_in_cells", "_clean"))
            elif name == "_mview":
                names.extend(("_kept_as_view", "_edges_merged"))
            elif name == "_edge_variants":
                names.append("_edge_resolved")
            elif name == "_layout":
                names.append("_valid")
    _layer_logical_slots = tuple(names)
    cdef _LayerScalar scalar
    cdef _LayerBufferSlot slot
    for index, name in enumerate(_layer_scalars):
        scalar = _LayerScalar()
        scalar.field, scalar.name = index, name
        setattr(cls, name, scalar)
    for name in ("_buffer_x", "_buffer_y", "_buffer_sizes", "_buffer_offsets", "_buffer_index_ref", "_buffer_net"):
        slot = _LayerBufferSlot()
        slot.member = cls.__dict__[name]
        setattr(cls, name, slot)
    slot = _LayerRawSlot()
    slot.member = cls.__dict__["_raw_rows"]
    setattr(cls, "_raw_rows", slot)
    return cls


def _layer_slot_names(cls):
    if cls is _layer_base:
        return _layer_logical_slots
    return cls.__dict__.get("__slots__", ())


def _layer_getstate(layer):
    namespace = getattr(layer, "__dict__", None)
    slots = {}
    for name in (*_layer_scalars, *_slotnames(type(layer))):
        if name == "_owner_state":
            continue
        try:
            value = getattr(layer, name)
        except AttributeError:
            continue
        slots[name] = _store_export(value)
    return (namespace, slots) if slots else namespace


def _layer_initialize(layer, kind, number, datatype, polygons, edges, pairs, texts, layout):
    layer._lay_type = kind
    layer._x = layer._y = layer._sizes = None
    layer._offsets = layer._multiplicity = None
    layer._plan = layer._flat_ratio = layer._cell_frames = layer._flat_view = None
    layer._local_bbox = layer._deep_bbox = None
    layer._interactions = layer._lattice = layer._pair_frame_map = layer._halo_map = None
    layer._groups = layer._merged = None
    layer._lay_id = layer._ref_base_id = layer._index_ref = None
    layer._props = layer._edge_owner_id = None
    layer._net = layer._net_frame = layer._raw_rows = None
    cdef _LayerState owner
    if type(layer) is _layer_base:
        try:
            owner = _layer_state_slot.__get__(layer, _layer_base)
        except AttributeError:
            owner = _LayerState()
            _layer_state_slot.__set__(layer, owner)
        owner.native.default_flags()
        if owner.foreign is not None:
            for field in range(2, 9):
                owner.foreign.pop(field, None)
        layer._mview = layer._edge_variants = None
    else:
        layer._raw = layer._clean = False
        layer._mview = None
        layer._kept_as_view = layer._edges_merged = layer._deep_rows = layer._in_cells = False
        layer._edge_variants = None
        layer._edge_resolved = False
    layer._layer = int(number)
    layer._datatype = int(datatype)
    layer._polygon_array, layer._edge_array = polygons, edges
    layer._edge_pair_array, layer._text_array = pairs, texts
    layer._layout, layer._valid = layout, True


def _layer_copy(source, names):
    cls = type(source)
    target = cls.__new__(cls)
    try:
        store = object.__getattribute__(source, "_claim_store")
    except AttributeError:
        store = None
    if store is not None:
        object.__setattr__(target, "_claim_store", store)
    cdef _LayerState previous, copied
    direct = all(getattr(cls, name, None) is _layer_base.__dict__[name] for name in _layer_scalars)
    if direct:
        try:
            previous = _layer_state_slot.__get__(source, cls)
        except AttributeError:
            pass
        else:
            copied = _LayerState()
            copied.native = previous.native
            if previous.foreign is not None:
                copied.foreign = previous.foreign.copy()
            _layer_state_slot.__set__(target, copied)
    # The copy names the same allocations, but can change its flags independently.
    # Id descriptors still acquire fresh claims in the source store.
    for name in names:
        if direct and name in _layer_scalars:
            continue
        try:
            if name == "_raw_rows" and type(getattr(cls, name, None)) is _LayerRawSlot:
                value = (<_LayerRawSlot>getattr(cls, name)).member.__get__(source, cls)
            else:
                value = object.__getattribute__(source, name)
        except AttributeError:
            continue
        object.__setattr__(target, name, value)
    return target


def _layer_widen_record(record):
    if not isinstance(record, _layer_record_type()):
        return
    cdef list held
    cdef P8Column view, empty
    cdef shared_ptr[P8Buffer] wide
    for name in ("x", "y"):
        raw = _layer_stream(record, name)
        if _layer_narrow(raw):
            held = []
            if type(record) is not _layer_record_type():
                raw = getattr(record, name)
            view = _layer_view(raw, held)
            # Publish before another command can start a second promotion.
            wide = p8_convert(view, I64, empty, False)
            value = _p8_view(wide, True)
            setattr(record, name, value if type(record) is _layer_record_type() else value.export())


cdef object _layer_input(value):
    if isinstance(value, _PinnedColumn):
        return _facade_pin(value)
    if value is None or _array_engine_owned(value):
        return value
    return _p8_view(_array_copy(value), True)


cdef bint _layer_integer_input(value):
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span.kind() not in (ColumnKind.Float64, ColumnKind.UInt64)
    return (type(value) is np.ndarray and value.ndim == 1 and value.dtype.isnative and
            value.dtype.kind in "biu" and value.dtype.name != "uint64")


cdef tuple _layer_copied_vertices(x, y, sizes):
    from davinci._port_p1_cmds import _column_width
    cdef int width
    x = _p2_current_column(x)
    if isinstance(x, _PinnedColumn):
        dtype = _p3_dtype((<_PinnedColumn>x).span.kind())
        if dtype not in (np.int32, np.int64):
            raise TypeError("coordinates must hold int32 or int64 values")
        width = 8 * dtype.itemsize
    else:
        width = _column_width(x)
    y, sizes = _p2_current_column(y), _p2_current_column(sizes)
    cdef list held = []
    cdef P8Column xx, yy, ss
    cdef vector[shared_ptr[P8Buffer]] copied
    if _layer_integer_input(x) and _layer_integer_input(y) and _layer_integer_input(sizes):
        xx, yy, ss = _layer_view(x, held), _layer_view(y, held), _layer_view(sizes, held)
        with nogil:
            copied = LayerState.copy_vertices(xx, yy, ss, width)
        return _p8_views(copied, True)
    # Foreign sequences retain the P1 integer admission protocol, including None
    # columns, empty species and wrapping unsigned words before checking offsets.
    return port_p1_rings((_store_export(x), _store_export(y), _store_export(sizes)), width=width)


cdef tuple _layer_metadata(value):
    cdef list held = []
    cdef P8Column counts
    cdef vector[shared_ptr[P8Buffer]] out
    value = _p2_current_column(value)
    if not _layer_integer_input(value):
        return port_p1_metadata(_store_export(value))
    counts = _layer_view(value, held)
    with nogil:
        out = LayerState.metadata(counts)
    return _p8_views(out, True)


def _layer_vertices(obj, x, y, sizes, borrowed, missing_table, layout):
    from davinci.arrays import PolygonArray
    if not borrowed:
        x, y, sizes = _layer_copied_vertices(x, y, sizes)
    obj._x, obj._y = _layer_input(x), _layer_input(y)
    obj._sizes = _layer_input(sizes)
    generated = missing_table and layout is not None and hasattr(layout, "store")
    if generated:
        offsets, frames, counts = _layer_metadata(_layer_stream(obj, "_sizes"))
        obj._polygon_array = PolygonArray(frames, counts)
    if generated and type(obj) is _layer_base:
        obj._build_polygon_facts(offsets)
    else:
        obj._build_polygon_facts()
    if generated:
        obj._register(layout.store, is_original=False)

def _layer_store_polygon(table):
    from davinci._port_p1_cmds import STORED, store_polygon
    if type(table) is _storage_table_types[<int>TableKind.Polygon]:
        for name, kind in (("cell_trans_id", ColumnKind.UInt32), ("vertex_count", ColumnKind.UInt32),
                           ("_ortho", ColumnKind.Bool), ("_ring", ColumnKind.Bool)):
            raw = _array_raw(table, name)
            if raw is None:
                continue
            if (not isinstance(raw, _PinnedColumn) or (<_PinnedColumn>raw)._exported is not None or
                    <int>(<_PinnedColumn>raw).span.kind() != kind or (<_PinnedColumn>raw)._export_view.stride != 1):
                break
        else:
            STORED["held"] += 1
            return table
    return store_polygon(table)


def _layer_projection_rows(idx):
    if isinstance(idx, _PinnedColumn) or type(idx) is np.ndarray:
        return idx
    array = np.asarray(idx)
    if array.ndim == 1 and array.dtype.isnative and array.dtype.name in _P8_TYPES:
        return _p8_view(_array_copy(array), True)
    return array


cdef bint _layer_held_table(table, names, bint pairs):
    cdef list held = []
    cdef P8Column columns[9]
    cdef size_t index
    for index, name in enumerate(names):
        raw = _array_raw(table, name)
        if pairs and index == 8 and raw is None:
            break
        if not isinstance(raw, (_PinnedColumn, _RecordColumn)):
            return False
        columns[index] = _array_view(raw, held)
    else:
        index += 1
    return LayerState.held_table(columns, index, pairs)


def _layer_generated_table(table, bint pairs):
    from davinci._port_p1_cmds import STORED, store_edges, store_pairs
    if pairs:
        if (type(table) is _storage_table_types[<int>TableKind.Pair] and table._native_pairs is None
                and _layer_held_table(table, _PAIR_NAMES + ("symmetric",), True)):
            STORED["held"] += 1
            return table
        return store_pairs(table)
    if (type(table) is _storage_table_types[<int>TableKind.Edge] and table._native_edges is None
            and _layer_held_table(table, _edge_names, False)):
        STORED["held"] += 1
        return table
    return store_edges(table)


def _layer_index_handle(layer):
    if type(type(layer)._index_ref) is ReadColumnSlot:
        return layer._buffer_index_ref
    return layer._index_ref


def _layer_offsets(layer):
    raw = _placement_slot(layer, "_sizes")
    value = facade_offsets(raw, _native=True)
    layer._offsets = value if type(type(layer)._offsets) is ReadColumnSlot else _store_export(value)


def _layer_checked_index(layer):
    layer._check()
    rows = _layer_index_handle(layer)
    if rows is None:
        raise TypeError(f"layer {layer._layer}/{layer._datatype} is a {layer._lay_type!r} layer and owns "
                        "its rows -- only a reference has an index_ref")
    if isinstance(rows, _PinnedColumn):
        native = _facade_pin(rows)
        if native is not rows:
            layer._index_ref = native
        return native
    if type(type(layer)._index_ref) is not ReadColumnSlot:
        layer._index_ref = _array_public_column(layer._index_ref)
        return layer._index_ref
    layer._index_ref = _layer_input(rows)
    return _layer_index_handle(layer)


def _layer_identity(layer):
    if _layer_index_handle(layer) is not None:
        return ("store", layer._ref_base_id), layer._index_ref
    if layer._lay_id is not None:
        return ("store", layer._lay_id), None
    return ("object", id(layer)), None


def _layer_public_net(layer):
    layer._check()
    raw = _layer_stream(layer, "_net")
    if isinstance(raw, _PinnedColumn):
        native = _facade_pin(raw)
        if native is not raw:
            layer._net = native
        out = native.export()
        # The base answered a facade column here, not the internal element-count view.
        return out.view(np.ndarray) if isinstance(out, np.ndarray) and type(out) is not np.ndarray else out
    if isinstance(raw, (_P4Raw, _P4Words)):
        values = np.asarray(raw)
        if type(raw) is _P4Words:
            values = values.view(_p8_formats[_P8_TYPES[values.dtype.name]])
        layer._net = values
        raw = _layer_stream(layer, "_net")
    value = _layer_input(raw)
    layer._net = value if type(getattr(type(layer), "_net", None)) is ReadColumnSlot else _store_export(value)
    return layer._net


cdef object _layer_width_slot(layer, name):
    field = getattr(type(layer), name, None)
    if type(field) is ReadColumnSlot:
        return (<ReadColumnSlot>field).current(layer)
    return object.__getattribute__(layer, name)


cdef bint _layer_promotion_input(value, header):
    if header is None and isinstance(value, (_PinnedColumn, _ArrayBufferColumn)):
        return True
    if header is None:
        header = value
    return (type(header) is np.ndarray and header.ndim == 1 and header.dtype.isnative
            and header.dtype.name in _P8_TYPES)


cdef object _layer_promoted_column(record, str name, mine):
    theirs = None if record is None else _layer_stream(record, name)
    mine_header, theirs_header = _store_header(mine), _store_header(theirs)
    cdef bint shared = (theirs is mine or (mine_header is not None and (mine_header is theirs or mine_header is theirs_header))
                        or (theirs_header is not None and theirs_header is mine))
    cdef P8Column source, stored
    cdef const P8Column* other = NULL
    cdef list held
    cdef shared_ptr[P8Buffer] wide
    if _layer_promotion_input(mine, mine_header) and (theirs is None or _layer_promotion_input(theirs, theirs_header)):
        held = []
        source = _layer_view(mine, held)
        if not shared and theirs is not None:
            stored = _layer_view(theirs, held)
            other = &stored
        # Publication of the record and facade must precede a competing promotion.
        wide = LayerState.promote(source, other, shared)
        if wide.get() == NULL:
            return theirs
        value = _p8_view(wide, True)
    else:
        if not shared and theirs is not None and not _layer_narrow(theirs) and len(_frame_arg(theirs)) == len(_frame_arg(mine)):
            return theirs
        value = _layer_wide(mine, native=True)
    if shared:
        setattr(record, name, value if type(record) is _layer_record_type() else _store_export(value))
    return value


def _layer_at_width(layer):
    from davinci.layer import _run_promoted
    if read_coordinates_current(layer):
        return
    try:
        x = _layer_width_slot(layer, "_x")
        y = _layer_width_slot(layer, "_y")
    except AttributeError:
        return
    if not (_layer_narrow(x) or _layer_narrow(y)) or not _run_promoted(layer._layout):
        return
    record = None
    if layer._lay_id is not None:
        try:
            record = layer._layout.store.base(layer._lay_id)
        except KeyError:
            pass
    if not isinstance(record, _layer_record_type()):
        record = None
    for name, mine in (("x", x), ("y", y)):
        if _layer_narrow(mine):
            value = _layer_promoted_column(record, name, mine)
            if type(getattr(type(layer), "_" + name, None)) is not ReadColumnSlot:
                value = _store_export(value)
            object.__setattr__(layer, "_" + name, value)
    layer._plan = layer._flat_ratio = layer._cell_frames = None
    layer._local_bbox = layer._deep_bbox = None
    layer._merged = None
    raw = _layer_raw_rows(layer, probe=True)
    if raw is not None:
        native = type(raw) is _LayerRawRows
        x, y, *rest = (<_LayerRawRows>raw).arguments() if native else raw
        layer._raw_rows = (_layer_wide(x, native=native) if _layer_narrow(x) else x,
                           _layer_wide(y, native=native) if _layer_narrow(y) else y, *rest)


def _layer_row_vertices(layer, base):
    if base is not None:
        return facade_gather_rings(_placement_slot(base, "x"), _placement_slot(base, "y"),
                                   _placement_slot(base, "sizes"), _placement_slot(layer, "_index_ref"))
    return (layer._x, layer._y, facade_column(_placement_slot(layer, "_sizes"), "int64"), layer._offsets)


def _layer_row_count(layer):
    indices = _layer_index_handle(layer)
    if indices is not None:
        if type(type(layer)._index_ref) is not ReadColumnSlot:
            return int(layer._index_ref.shape[0])
        return _p2_reference_size(indices)
    if layer._lay_type == "polygon":
        return _p2_reference_size(_layer_stream(layer, "_sizes"))
    if layer._lay_type == "edge":
        return layer._edge_array.size
    if layer._lay_type == "edge_pair":
        return layer._edge_pair_array.size
    if layer._lay_type == "text":
        return layer._text_array.size
    raise NotImplementedError(f"no row carrier for {layer._lay_type!r}")


def _layer_edge_projection(layer, base):
    from davinci.arrays import EdgeArray
    cdef list held
    cdef P8Column xx, yy, offsets, rows
    cdef vector[shared_ptr[P8Buffer]] implicit
    if base.edge_array is None:
        x, y = _placement_slot(base, "x"), _placement_slot(base, "y")
        off, index = _placement_slot(base, "offsets"), _placement_slot(layer, "_index_ref")
        held = []
        xx, yy = _p8_column(x, held), _p8_column(y, held)
        offsets, rows = _p8_column(off, held), _p8_column(index, held)
        with nogil:
            implicit = p8_implicit(xx, yy, offsets, rows)
        return EdgeArray(*_p8_views(implicit, True))
    array = base.edge_array
    if type(array) is EdgeArray and type(layer) is _layer_base:
        return EdgeArray(*_edge_columns(array, _placement_slot(layer, "_index_ref")))
    return EdgeArray(*(facade_column(_placement_slot(array, name), rows=_placement_slot(layer, "_index_ref"),
                                     _native=True) for name in _edge_names))


def _layer_pair_projection(layer, array):
    from davinci.arrays import EdgePairArray
    cdef PairRows owner = None
    if type(array) is PairRows:
        owner = array
    elif type(array) is EdgePairArray and type(array._native_pairs) is PairRows:
        owner = array._native_pairs
    cdef list held = []
    cdef P8Column rows
    cdef int width
    cdef vector[shared_ptr[P8Buffer]] result
    if (owner is not None and owner.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            and type(layer)._index_ref is _layer_base._index_ref):
        rows = _p8_column(_placement_slot(layer, "_index_ref"), held)
        width = _P8_TYPES[owner.dtype.name]
        with nogil:
            result = LayerState.projected_pairs(owner._coords, rows, width)
        return EdgePairArray(*_p8_views(result, True))
    fields = tuple(facade_column(_placement_slot(array, name), rows=_placement_slot(layer, "_index_ref"),
                                 _native=True) for name in _PAIR_NAMES)
    flags = None if _placement_slot(array, "symmetric") is None else facade_column(
        _placement_slot(array, "symmetric"), rows=_placement_slot(layer, "_index_ref"), _native=True)
    return EdgePairArray(*fields, symmetric=flags)


def _layer_selected_text(array, rows):
    rows = _layer_buffer_argument(rows)
    cdef _PinnedLabels source = None
    if (type(array) is _storage_table_types[<int>TableKind.Text] and array._text_cache is None
            and type(array._strings) is _PinnedLabels):
        source = array._strings
    if source is None or source.labels == NULL:
        return facade_strings(array.text, _p2_current_column(rows))
    cdef list keep = []
    cdef P8Column selected = _p8_column(_p2_current_column(rows), keep)
    cdef vector[string] answer
    with nogil:
        answer = p8_strings(source.labels[0], selected)
    return export_read_strings(answer)


def _layer_text_reference(layer, array):
    from functools import partial
    from davinci.arrays import TextArray
    rows = _placement_slot(layer, "_index_ref")
    fields = tuple(facade_column(_placement_slot(array, name), rows=_p2_current_column(rows), _native=True)
                   for name in ("cell_trans_id", "x", "y"))
    return TextArray(*fields, partial(_layer_selected_text, array, rows))


cdef object _layer_sizes(layer):
    layer._require_kind("polygon")
    base = layer._refbase()
    if base is not None and _placement_slot(layer, "_sizes") is None:
        raw = _placement_slot(base, "sizes")
        rows = _placement_slot(layer, "_index_ref")
        value = _layer_take(raw, rows)
        layer._sizes = value if type(type(layer)._sizes) is ReadColumnSlot else _store_export(value)
    return _layer_stream(layer, "_sizes")


def _layer_public_sizes(layer):
    return _store_export(_layer_sizes(layer))


def _layer_starts(layer, base):
    if base is None:
        return layer._offsets[:-1]
    return facade_column(_placement_slot(base, "offsets"), "int64", _placement_slot(layer, "_index_ref"))


cdef object _layer_count_argument(layer):
    if type(layer).sizes is _layer_base.sizes:
        return _p2_current_column(_frame_arg(_layer_sizes(layer)))
    return layer.sizes


def _layer_vertex_rows(layer, value, bint bounded):
    import operator
    counts = _layer_count_argument(layer)
    lo = operator.index(value)
    hi = operator.index(value) if bounded else None
    counts = _p2_current_column(counts)
    cdef list pending = []
    cdef _HierColumn admitted = _p7_word(counts, pending)
    cdef int64_t low = lo, high = 0 if hi is None else hi
    if pending:
        _p7_finish(pending)
    cdef vector[int64_t] result
    with nogil:
        result = LayerState.vertex_rows(admitted.native.words(), admitted.count, low, bounded, high)
    if len(counts) != admitted.count:
        raise ValueError("hier selection: mask count differs from rows")
    return _p7_view(result)


cdef object _layer_int_at(raw, index, bint trim=False):
    cdef _PinnedColumn pin
    cdef CheckedView view
    cdef P8Column column
    if isinstance(raw, _PinnedColumn) and type(index) is int and 0 <= index < len(raw) - trim:
        pin = raw
        view = pin.span.view(pin.span.kind(), pin.span.width(), index, 1)
        column = admitted_column(view)
        if view.kind == ColumnKind.Bool:
            return int(column.integer(0) != 0)
        if column.type not in (U64, F64):
            return column.integer(0)
    public = _store_export(raw)
    return int((public[:-1] if trim else public)[index])


cdef object _layer_start_at(layer, index):
    layer._require_kind("polygon")
    base = layer._refbase()
    if base is None:
        return _layer_int_at(_p2_current_column(_layer_stream(layer, "_offsets")), index, True)
    starts = facade_column(_placement_slot(base, "offsets"), "int64", _placement_slot(layer, "_index_ref"),
                           _native=True)
    return _layer_int_at(starts, index)


cdef P8Column _layer_slice(value, key, list held) except *:
    cdef _PinnedColumn pin
    cdef _P8Admission lease
    if isinstance(value, _PinnedColumn):
        pin = value
        start, stop, step = key.indices(pin.span.length())
        lease = _P8Admission()
        lease.token = pin
        lease.pin = pin.span.view(pin.span.kind(), pin.span.width(), start, max(0, stop - start))
        held.append(lease)
        return admitted_column(lease.pin)
    return _p8_column(value, held)


def _layer_vertices_of(layer, base, index):
    if (type(index) is not int or type(layer).starts is not _layer_base.starts
            or type(layer).sizes is not _layer_base.sizes):
        x, y = (layer._x, layer._y) if base is None else (base.x, base.y)
        first = int(layer.starts[index])
        last = first + int(layer.sizes[index])
        return facade_points(x[first:last], y[first:last])
    x, y = ((_placement_slot(layer, "_x"), _placement_slot(layer, "_y")) if base is None else
            (_placement_slot(base, "x"), _placement_slot(base, "y")))
    start = _layer_start_at(layer, index)
    count = _layer_int_at(_layer_count_argument(layer), index)
    key = slice(start, start + count)
    # External slicing precedes numeric admission of either result.
    x = _p2_current_column(x)
    y = _p2_current_column(y)
    if not isinstance(x, _PinnedColumn):
        x = x[key]
    if not isinstance(y, _PinnedColumn):
        y = y[key]
    cdef list held = []
    cdef P8Column xx = _layer_slice(x, key, held), yy = _layer_slice(y, key, held)
    cdef shared_ptr[P8Buffer] result
    with nogil:
        result = p8_zip(xx, yy)
    return _p8_view(result).reshape((xx.size, 2))


def _layer_coordinate_dtype(instance, name):
    if type(instance) is _storage_table_types[<int>TableKind.Text]:
        return _array_dtype(instance, name)
    raw = _layer_stream(instance, name)
    if isinstance(raw, _PinnedColumn):
        return _placement_dtype(_p2_current_column(raw))
    if isinstance(raw, _RecordColumn) and _store_header(raw) is None:
        kind = stored_view((<_RecordColumn>raw).col[0]).type
        if kind >= 0:
            return _array_dtypes[kind]
    return _store_export(raw).dtype


def _layer_variant_count(layout):
    from davinci._core import Layout
    from types import MethodType
    if type(layout) is Layout:
        return layout._variant_count()
    reader = layout.cell_trans_columns
    if type(reader) is MethodType and type(reader.__self__) is Layout and reader.__func__ is Layout.cell_trans_columns:
        return reader.__self__._variant_count()
    return len(reader()["cell"])


cdef int _layer_has_rows(void* context) except -1:
    return _layer_index_handle(<object>context) is not None


cdef int _layer_is_original(void* context) except -1:
    return bool((<object>context)._is_read())


def _layer_forget(layer, bint kept):
    cdef LayerRelease action = LayerState.forget(kept, <void*>layer, _layer_has_rows, _layer_is_original)
    if action == LayerRelease.Defer:
        from davinci._cpphier import defer_forget
        defer_forget(layer)
    elif action != LayerRelease.Keep:
        layer._invalidate()
        return action == LayerRelease.DropOwner


def _layer_rectangle(coords, bint wide):
    cdef vector[int64_t] corners = [] if coords is None else coords
    cdef int width = I64 if wide else I32
    cdef vector[shared_ptr[P8Buffer]] result
    with nogil:
        result = LayerState.rectangle(corners, width)
    return _p8_views(result, True)


def _layer_invalidate(layer):
    # Drop claims through their descriptors before retiring the facade's valid flag.
    layer._x = layer._y = layer._sizes = None
    layer._offsets = None
    layer._multiplicity = None
    layer._plan = layer._flat_ratio = layer._flat_view = layer._cell_frames = None
    layer._local_bbox = layer._deep_bbox = None
    layer._interactions = layer._lattice = None
    layer._pair_frame_map = None
    layer._halo_map = None
    layer._groups = layer._merged = None
    layer._mview = None
    layer._lay_id = layer._ref_base_id = layer._index_ref = None
    layer._edge_owner_id = None
    layer._net = layer._net_frame = None
    layer._props = None
    layer._valid = False
    layer._polygon_array = None
    layer._edge_array = None
    layer._edge_pair_array = None
    layer._text_array = None
    layer._layout = None
