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

cimport cython

from copyreg import __newobj__ as _new_slot_object, _slotnames
import weakref as _storage_weakref

from cpython.buffer cimport (PyBUF_ANY_CONTIGUOUS, PyBUF_C_CONTIGUOUS, PyBUF_F_CONTIGUOUS,
                            PyBUF_FORMAT, PyBUF_ND, PyBUF_STRIDES)
from cpython.version cimport PY_VERSION_HEX
from libcpp.string_view cimport string_view
from libcpp.memory cimport make_shared


cdef class _RecordBuffer:
    """A writable export pins its allocation independently of the table slot."""

    def __dealloc__(self):
        self.handle.reset()

    def __getbuffer__(self, Py_buffer* buf, int flags):
        if (flags & PyBUF_WRITABLE) and not self.col.writable:
            raise BufferError("column is read-only")
        if self.col.count > 1 and self.col.stride != self.col.width:
            if ((flags & PyBUF_STRIDES) != PyBUF_STRIDES
                    or (flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS
                    or (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS
                    or (flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS):
                raise BufferError("column is not contiguous")
        buf.buf = <void*>self.col.data if self.col.count else <void*>&self.empty
        buf.obj = self
        buf.len = self.col.count * self.col.width
        buf.readonly = not self.col.writable
        buf.itemsize = self.col.width
        buf.format = self.fmt
        if not flags & PyBUF_FORMAT:
            buf.format = NULL
        buf.ndim = 1
        self.length = self.col.count
        self.step = self.col.stride
        buf.shape = &self.length if flags & PyBUF_ND else NULL
        buf.strides = &self.step if (flags & PyBUF_STRIDES) == PyBUF_STRIDES else NULL
        buf.suboffsets = NULL
        buf.internal = NULL

    def __releasebuffer__(self, Py_buffer* buf):
        pass


cdef class _RecordColumn:
    """A generated column with its original stride and one mutable public view."""

    def __cinit__(self):
        self.handle = make_shared[StoreColumn]()
        self.col = self.handle.get()

    def __dealloc__(self):
        self.handle.reset()

    cdef object header(self):
        return self.exported if self.exported is not None else self.original()

    cdef object read_array(self):
        """Borrow the current header or build a temporary view over the stored stride."""
        cdef _RecordBuffer buffer
        header = self.header()
        if header is not None:
            if type(header) is np.ndarray:
                return header
            # An opaque table view retains its exact dtype beside the array interface.
            view = np.asarray(header)
            return view if view.dtype is header.dtype else view.view(header.dtype)
        buffer = _RecordBuffer.__new__(_RecordBuffer)
        buffer.handle = self.handle
        buffer.col = self.col
        buffer.fmt = self.col.format
        buffer.owner = self.owner
        buffer.column_ref = _storage_weakref.ref(self)
        return np.asarray(buffer)

    cdef object export(self):
        if self.exported is None:
            self.exported = self.read_array()
        return self.exported


cdef object _store_views = _storage_weakref.WeakValueDictionary()


cdef void _pin_store_base(_RecordColumn result, object base) except *:
    if isinstance(base, _P8Owner):
        result.col.own_p8((<_P8Owner>base)._buffer)
    elif isinstance(base, _RecordBuffer):
        result.col.inherit((<_RecordBuffer>base).col[0])
        result.owner = (<_RecordBuffer>base).owner
    elif isinstance(base, _ArrayViewHeader):
        result.col.inherit((<_ArrayViewHeader>base).pin.get()[0])
        result.owner = (<_ArrayViewHeader>base).owner
    elif isinstance(base, _PinnedBuffer):
        result.col.bind((<_PinnedBuffer>base).admitted)
        result.owner = (<_PinnedBuffer>base).owner
    else:
        # Legacy producers own their allocation through a buffer exporter.
        # Pin the exporter, without keeping the intervening ndarray view.
        result.col.own(store_exporter_pin(base))


cdef object _store_column(object value, object source=None):
    """Bind a native allocation, preserving opaque inputs for the legacy API."""
    cdef _RecordColumn result
    cdef Py_buffer buf
    if type(value) is np.ndarray and isinstance(value.base, memoryview):
        base = value.base.obj
        if isinstance(base, _RecordBuffer):
            result = (<_RecordBuffer>base).column_ref()
            if result is not None and result.exported is value:
                return result
    if type(value) is not np.ndarray or value.ndim != 1:
        return value
    # A direct registry caller can supply its own ndarray, resize it or
    # use it as an opaque argument. Preserve that boundary object's identity.
    base = source
    if base is None:
        base = value
        while type(base) is np.ndarray and base.base is not None:
            base = base.base
        if isinstance(base, memoryview):
            base = base.obj
    if type(base).__module__ not in _engine_modules:
        return value
    key = id(value)
    result = _store_views.get(key)
    if result is not None and result.original() is value:
        return result
    result = _RecordColumn.__new__(_RecordColumn)
    _pin_store_base(result, base)
    result.original = _storage_weakref.ref(value)
    PyObject_GetBuffer(value, &buf, PyBUF_STRIDES | PyBUF_FORMAT)
    try:
        result.col.data = buf.buf
        result.col.count = buf.shape[0]
        result.col.width = buf.itemsize
        result.col.stride = buf.strides[0]
        result.col.writable = not buf.readonly
        result.col.format = <bytes>buf.format
    finally:
        PyBuffer_Release(&buf)
    _store_views[key] = result
    return result


cdef object _store_export(object value):
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).export()
    if isinstance(value, _RecordColumn):
        return (<_RecordColumn>value).export()
    return value


cdef object _store_header(object value):
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value)._exported
    if isinstance(value, _RecordColumn):
        return (<_RecordColumn>value).header()
    return None


cdef shared_ptr[StoreColumn] _storage_handle(object column):
    cdef shared_ptr[StoreColumn] handle
    if isinstance(column, _RecordColumn):
        return (<_RecordColumn>column).handle
    cdef _PinnedColumn pin
    if isinstance(column, _PinnedColumn):
        pin = column
        _admit_export(pin)
        handle = make_shared[StoreColumn]()
        handle.get().bind(pin._export_view)
        handle.get().format = _column_format(pin)
    return handle


cdef tuple _slot_reduction(object instance, tuple native_fields=(), dict public_slots=None):
    """Export the Python slot state for copy and pickle, including subclass slots."""
    cls = type(instance)
    try:
        namespace = object.__getattribute__(instance, "__dict__")
    except AttributeError:
        namespace = None
    slots = {}
    for name in (*native_fields, *_slotnames(cls)):
        if public_slots is not None:
            name = public_slots.get(name, name)
        try:
            slots[name] = getattr(instance, name)
        except AttributeError:
            pass
    return _new_slot_object, (cls,), (namespace, slots)


cdef class _StorageTable:
    """One native table shared by its public facade and any stored records."""

    cdef void prepare(self, size_t count) except *:
        if self.native.get() == NULL:
            self.native = make_shared[StoredTable](count)

    def __reduce_ex__(self, protocol):
        return _slot_reduction(self, (), type(self)._storage_public_slots)


cdef list _storage_table_types = _storage_table_registry()


cdef class _TableColumnSlot(ReadColumnSlot):
    """Publish assignments to the shared native table through the same read slot."""

    cdef object raw(self, object instance):
        return self.member.__get__(instance, type(instance))

    cdef void replace(self, object instance, object value) except *:
        cdef _StorageTable table = instance
        if self.array_facade and type(value) is np.ndarray:
            value = _array_assigned(value)
        else:
            value = _store_column(value)
        table.prepare(self.count)
        table.native.get().set(self.index, _storage_handle(value))
        if self.primary:
            table.primary = value
        self.member.__set__(table, value)

    def __delete__(self, _StorageTable table not None):
        self.member.__delete__(table)
        table.native.get().set(self.index, shared_ptr[StoreColumn]())
        if self.primary:
            table.primary = None


def _storage_columns(kind, *names):
    """Bind a facade's fixed numeric fields to its native table."""
    def bind(cls):
        cdef _TableColumnSlot field
        if kind is not None:
            _storage_table_types[("polygon", "edge", "edge_pair", "text").index(kind)] = cls
        public_slots = {}
        for index, name in enumerate(names):
            existing = cls.__dict__[name]
            field = _TableColumnSlot.__new__(_TableColumnSlot)
            if isinstance(existing, ReadColumnSlot):
                field.slot = (<ReadColumnSlot>existing).slot
                field.follow_width = (<ReadColumnSlot>existing).follow_width
                field.member = cls.__dict__[field.slot]
                public_slots[field.slot] = name
            else:
                field.member = existing
            field.index, field.count = index, len(names)
            field.array_facade = kind in (None, "edge", "edge_pair")
            field.primary = index == (1 if kind == "polygon" else 0)
            setattr(cls, name, field)
        cls._storage_public_slots = public_slots
        cls._storage_column_count = len(names)
        return cls
    return bind


def _storage_length(table, name):
    """Read the primary column's current first dimension without forcing an export."""
    field = getattr(type(table), name)
    if (not isinstance(field, _TableColumnSlot) or
            ((<_TableColumnSlot>field).array_facade and "_storage_column_count" not in type(table).__dict__)):
        return int(getattr(table, name).shape[0])
    value = (<_TableColumnSlot>field).raw(table)
    header = _store_header(value)
    if header is not None:
        return int(header.shape[0])
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value)._export_view.length
    if isinstance(value, _RecordColumn):
        return (<_RecordColumn>value).col.count
    return int(value.shape[0])


@cython.auto_pickle(False)
cdef class _StorageIdentity:
    """The interface scalars that name one record."""

    def __cinit__(self):
        self.identity = &self.local_identity

    cdef void exceptional(self, str name, object value, bint required) except *:
        if required:
            if self.exceptions is None:
                self.exceptions = {}
            self.exceptions[name] = value
        elif self.exceptions is not None:
            self.exceptions.pop(name, None)

    cdef void set_number(self, size_t slot, str name, object value) except *:
        cdef bint normal = type(value) is int and -0x8000000000000000 <= value <= 0x7fffffffffffffff
        if normal:
            self.identity.set_number(slot, value)
        self.exceptional(name, value, not normal)

    cdef object number(self, size_t slot, str name):
        if self.exceptions is not None and name in self.exceptions:
            return self.exceptions[name]
        return self.identity.get_number(slot)

    @property
    def lay_id(self):
        return self.number(0, "lay_id")

    @lay_id.setter
    def lay_id(self, value):
        self.set_number(0, "lay_id", value)

    @property
    def layer(self):
        return self.number(1, "layer")

    @layer.setter
    def layer(self, value):
        self.set_number(1, "layer", value)

    @property
    def datatype(self):
        return self.number(2, "datatype")

    @datatype.setter
    def datatype(self, value):
        self.set_number(2, "datatype", value)

    @property
    def lay_type(self):
        return self._kind

    @lay_type.setter
    def lay_type(self, value):
        cdef bytes spelling
        self._kind = value
        self.identity.set_source(RowSource.Unknown)
        if type(value) is str:
            spelling = value.encode("utf8", "surrogatepass")
            self.identity.set_source(row_source(string_view(<const char*>spelling, len(spelling))))

    cdef void identify(self, object ident, object layer, object datatype, object kind) except *:
        self.lay_id = int(ident)
        self.layer, self.datatype = int(layer), int(datatype)
        self.lay_type = kind


cdef class _StoredLayerPayload(_StorageIdentity):
    """Native polygon streams, with interface handles for the typed table facades."""

    def __cinit__(self):
        self.handle = make_shared[StoredPayload]()
        self.payload = self.handle.get()
        self.identity = &self.payload.identity

    cdef object bind_stream(self, Stream field, object value):
        if field == Stream.X:
            self.payload.x_width_domain = _layer_width_domain(value)
        if type(value) is _CoordinateOverride:
            override = <_CoordinateOverride>value
            override.value = _store_column(override.value)
            self.payload.set_stream(field, _storage_handle(override.value))
        else:
            value = _store_column(value)
            self.payload.set_stream(field, _storage_handle(value))
        return value

    cdef object bind_table(self, TableKind kind, object value):
        cdef shared_ptr[StoredTable] table
        if type(value) is _storage_table_types[<int>kind]:
            (<_StorageTable>value).prepare(type(value)._storage_column_count)
            table = (<_StorageTable>value).native
        self.payload.set_table(kind, table)
        return value

    def __reduce_ex__(self, protocol):
        return _slot_reduction(self, ("lay_id", "layer", "datatype", "lay_type", "x", "y",
                                      "sizes", "offsets", "polygon_array", "edge_array",
                                      "edge_pair_array", "text_array", "is_original", "deep_rows",
                                      "edge_variants", "edge_resolved", "in_cells"))

    def __init__(self, lay_id, layer, datatype, lay_type, x, y, sizes,
                 offsets, polygon_array, edge_array, is_original,
                 edge_pair_array=None, text_array=None, deep_rows=False,
                 edge_variants=None, edge_resolved=False, in_cells=False):
        self.identify(lay_id, layer, datatype, lay_type)
        self.x, self.y, self.sizes, self.offsets = x, y, sizes, offsets
        self.polygon_array, self.edge_array = polygon_array, edge_array
        self.edge_pair_array, self.text_array = edge_pair_array, text_array
        self.is_original = bool(is_original)
        self.deep_rows = bool(deep_rows)
        self.edge_variants = edge_variants
        self.edge_resolved = bool(edge_resolved)
        self.in_cells = bool(in_cells)

    @property
    def text_array(self):
        return self._text_table

    @text_array.setter
    def text_array(self, value):
        self._text_table = self.bind_table(TableKind.Text, value)

    @property
    def edge_pair_array(self):
        return self._pair_table

    @edge_pair_array.setter
    def edge_pair_array(self, value):
        self._pair_table = self.bind_table(TableKind.Pair, value)

    @property
    def edge_array(self):
        return self._edge_table

    @edge_array.setter
    def edge_array(self, value):
        self._edge_table = self.bind_table(TableKind.Edge, value)

    @property
    def polygon_array(self):
        return self._polygon_table

    @polygon_array.setter
    def polygon_array(self, value):
        self._polygon_table = self.bind_table(TableKind.Polygon, value)

    @property
    def is_original(self):
        if self.payload.original.dynamic:
            return self.exceptions["is_original"]
        return bool(self.payload.original.value)

    @is_original.setter
    def is_original(self, value):
        cdef bint dynamic = type(value) is not bool
        self.payload.original.value = value is True
        self.payload.original.dynamic = dynamic
        self.exceptional("is_original", value, dynamic)

    @property
    def deep_rows(self):
        if self.exceptions is not None and "deep_rows" in self.exceptions:
            return self.exceptions["deep_rows"]
        return bool(self.payload.deep_rows)

    @deep_rows.setter
    def deep_rows(self, value):
        self.payload.deep_rows = value is True
        self.exceptional("deep_rows", value, type(value) is not bool)

    @property
    def edge_resolved(self):
        if self.exceptions is not None and "edge_resolved" in self.exceptions:
            return self.exceptions["edge_resolved"]
        return bool(self.payload.edge_resolved)

    @edge_resolved.setter
    def edge_resolved(self, value):
        self.payload.edge_resolved = value is True
        self.exceptional("edge_resolved", value, type(value) is not bool)

    @property
    def in_cells(self):
        if self.exceptions is not None and "in_cells" in self.exceptions:
            return self.exceptions["in_cells"]
        return bool(self.payload.in_cells)

    @in_cells.setter
    def in_cells(self, value):
        self.payload.in_cells = value is True
        self.exceptional("in_cells", value, type(value) is not bool)

    @property
    def _buffer_x(self):
        return self._x

    @_buffer_x.setter
    def _buffer_x(self, value):
        self._x = self.bind_stream(Stream.X, value)

    @property
    def _buffer_y(self):
        return self._y

    @_buffer_y.setter
    def _buffer_y(self, value):
        self._y = self.bind_stream(Stream.Y, value)

    @property
    def _buffer_sizes(self):
        return self._sizes

    @_buffer_sizes.setter
    def _buffer_sizes(self, value):
        self._sizes = self.bind_stream(Stream.Sizes, value)

    @property
    def _buffer_offsets(self):
        return self._offsets

    @_buffer_offsets.setter
    def _buffer_offsets(self, value):
        self._offsets = self.bind_stream(Stream.Offsets, value)

    @property
    def edge_variants(self):
        return _store_export(self._variants)

    @edge_variants.setter
    def edge_variants(self, value):
        self._variants = self.bind_stream(Stream.Variants, value)

    @property
    def size(self):
        cdef RowSource source = self.identity.get_source()
        cdef object primary = None
        if source == RowSource.Polygon:
            primary = self._sizes
        elif source == RowSource.Edge and type(self._edge_table) is _storage_table_types[<int>TableKind.Edge]:
            primary = (<_StorageTable>self._edge_table).primary
        elif source == RowSource.Pair and type(self._pair_table) is _storage_table_types[<int>TableKind.Pair]:
            primary = (<_StorageTable>self._pair_table).primary
        elif source == RowSource.Text and type(self._text_table) is _storage_table_types[<int>TableKind.Text]:
            primary = (<_StorageTable>self._text_table).primary
        header = _store_header(primary)
        if header is not None:
            return int(header.shape[0])
        cdef ptrdiff_t count = self.payload.row_count()
        if count >= 0:
            return count
        if type(self._kind) is not str:
            # Foreign names retain their comparison protocol and its error order.
            if self._kind == "polygon": source = RowSource.Polygon
            elif self._kind == "edge": source = RowSource.Edge
            elif self._kind == "edge_pair": source = RowSource.Pair
            elif self._kind == "text": source = RowSource.Text
        if source == RowSource.Polygon:
            return int(self.sizes.shape[0])
        if source == RowSource.Edge:
            return self.edge_array.size
        if source == RowSource.Pair:
            return self.edge_pair_array.size
        if source == RowSource.Text:
            return self.text_array.size
        raise NotImplementedError(f"stored size for {self._kind!r} is not implemented")


cdef shared_ptr[StoredPayload] _storage_payload(_StoredLayerPayload record) except *:
    if record is None:
        raise TypeError("expected a stored layer")
    return record.handle


cdef class _ReservedLayerPayload(_StorageIdentity):
    @property
    def _size(self):
        if self.reservation.needs_build():
            return None
        if self.exceptions is not None and "_size" in self.exceptions:
            return self.exceptions["_size"]
        return self.reservation.count

    @_size.setter
    def _size(self, value):
        cdef bint ordinary = type(value) is int and -0x8000000000000000 <= value <= 0x7fffffffffffffff
        self.reservation.described = value is not None
        if ordinary:
            self.reservation.count = value
        self.exceptional("_size", value, value is not None and not ordinary)

    def __reduce_ex__(self, protocol):
        return _slot_reduction(self, ("_store", "lay_id", "layer", "datatype", "lay_type", "_size"))

    def __init__(self, store, lay_id, layer, datatype, lay_type, size=None):
        self._store = store
        self.identify(lay_id, layer, datatype, lay_type)
        self._size = size

    @property
    def size(self):
        if self.reservation.needs_build():
            return self._store.base(self.lay_id, build=True).size
        return self._size

    def _built_attribute(self, name):
        cdef bytes encoded
        if type(name) is str:
            encoded = name[:2].encode("utf8", "surrogatepass")
            if not Reservation.forwards(string_view(<const char*>encoded, len(encoded))):
                raise AttributeError(name)
        elif name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._store.base(self.lay_id, build=True), name)


cdef class _StorePins:
    """Expose callback and interface references to the cyclic collector."""


cdef class _StoreLink:
    pass


cdef void _release_store_link(void* pointer) noexcept:
    cdef _StoreLink link = <_StoreLink><object><PyObject*>pointer
    cdef _StorePins pool = link.pool_ref()
    try:
        if pool is not None and pool.objects is not None:
            pool.objects.pop(link, None)
    finally:
        Py_XDECREF(<PyObject*>pointer)


cdef object _store_exported(const StorageHandle& handle):
    cdef _StoreLink link = <_StoreLink><object><PyObject*>handle.get()
    cdef _StorePins pool = link.pool_ref()
    if pool is None or pool.objects is None:
        raise RuntimeError("layer registry is being released")
    return pool.objects[link]


cdef object _store_record(const StorageHandle& handle):
    value = _store_exported(handle)
    return value[0] if type(value) is tuple else value


cdef int _store_truth(const StorageHandle& handle) except -1:
    return bool(_store_record(handle).is_original)


cdef string _store_coordinates(object layer, object datatype):
    # A pair at design widths fits in the string's inline storage. Larger
    # Python integers use hexadecimal, whose spelling is longer than this pair.
    cdef int32_t key[2]
    if -2147483648 <= layer <= 2147483647 and -2147483648 <= datatype <= 2147483647:
        key[0], key[1] = layer, datatype
        return string(<const char*>&key[0], sizeof(key))
    return (hex(layer) + "," + hex(datatype)).encode("ascii")


cdef object _store_key_probe = {}.get


cdef inline Py_ssize_t _store_key_hash(tuple key) except? -1:
    # From 3.14 a dict supplies error context and the tuple caches a successful
    # hash. A foreign kind's callback runs exactly once on each interpreter.
    if PY_VERSION_HEX >= 0x030e0000 and type(key[2]) is not str:
        _store_key_probe(key)
    return hash(key)


cdef class _RegistrySymbol:
    """An interned interface scalar retained while a matching key is stored."""


cdef int64_t _issued_index(object value) except? -1:
    return <int64_t>value if 0 <= value <= 0x7fffffffffffffff else -1


cdef tuple _reservation_kinds = ("polygon", "edge", "edge_pair", "text")


cdef inline bint _store_machine_int(object value):
    return type(value) is int and -0x8000000000000000 <= value <= 0x7fffffffffffffff


cdef class _LayerRegistry:
    """Command interface over one native layout registry."""

    def __cinit__(self):
        self._pins = _StorePins()
        self._pins.objects = {}
        self._pool_ref = _storage_weakref.ref(self._pins)
        self.initialize()

    cdef void initialize(self) except *:
        # Keep the previous state alive until a reentrant reset has finished.
        cdef shared_ptr[NativeLayerStore] previous = self._state
        self._state.reset(new NativeLayerStore())
        self._state.get().set_wait_hooks(storage_leave_gil, storage_enter_gil)
        self._state.get().set_keep_alive(<void*><PyObject*>self, storage_keep_alive)
        self._state.get().set_truth(_store_truth)
        self._extra_ids = None
        self._foreign_kinds = False
        self._serial = 0

    def _start(self):
        if self._initialized:
            self.initialize()
        self._initialized = True

    cdef StorageHandle keep(self, object exported) except *:
        cdef _StoreLink link = _StoreLink.__new__(_StoreLink)
        link.pool_ref = self._pool_ref
        self._pins.objects[link] = exported
        return storage_handle(link, _release_store_link)

    cdef _RegistrySymbol extra_id(self, object name, bint create):
        if self._extra_ids is None:
            if not create:
                return None
            self._extra_ids = _storage_weakref.WeakValueDictionary()
        cdef _RegistrySymbol symbol = self._extra_ids.get(name)
        if symbol is None and create:
            symbol = _RegistrySymbol.__new__(_RegistrySymbol)
            self._serial += 1
            symbol.index = -1 - <int64_t>self._serial
            symbol.name = name
            self._extra_ids[name] = symbol
        return symbol

    cdef object spelling(self, const string& coords, object kind, int64_t key_hash,
                         bint create):
        cdef vector[StorageHandle] candidates
        cdef uint64_t revision
        cdef StorageHandle still_present
        cdef size_t i
        if self._foreign_kinds or type(kind) is not str:
            # Only a colliding key on this layer can invoke user equality.
            while True:
                revision = self._state.get().key_revision()
                candidates = self._state.get().candidates(coords, key_hash)
                for i in range(candidates.size()):
                    saved = _store_exported(candidates[i])
                    equal = saved[1] is kind or bool(saved[1] == kind)
                    if revision != self._state.get().key_revision():
                        still_present = self._state.get().key_metadata(coords, saved[0])
                        if not still_present or _store_exported(still_present)[1] is not saved[1]:
                            break
                    if equal:
                        return saved[0]
                else:
                    break
        if type(kind) is str:
            return b"s" + kind.encode("utf8", "surrogatepass")
        if create:
            self._foreign_kinds = True
            self._serial += 1
            return b"k" + str(self._serial).encode("ascii")
        return None

    def _register_record(self, cls, layer, datatype, lay_type, x, y, sizes, offsets,
                         polygon_array, edge_array, is_original, edge_pair_array,
                         text_array, deep_rows, edge_variants, edge_resolved, in_cells,
                         lay_id):
        cdef int64_t index
        cdef string coords
        cdef _RegistrySymbol alias = None
        cdef StorageHandle prior
        cdef int64_t key_hash
        if lay_id is None:
            index = self._state.get().issue()
            lay_id = index
        elif type(lay_id) is int:
            index = _issued_index(lay_id)
            if not self._state.get().admit(index, False):
                raise ValueError(f"lay_id {lay_id} was not reserved here")
        else:
            # Dictionary membership precedes range checks and payload coercion.
            candidate = hash(lay_id)
            index = _issued_index(candidate)
            if self._state.get().is_live(index) and candidate == lay_id:
                raise ValueError(f"lay_id {lay_id} was not reserved here")
            alias = self.extra_id(lay_id, False)
            if alias is not None and self._state.get().is_live(alias.index):
                raise ValueError(f"lay_id {lay_id} was not reserved here")
            if not 0 <= lay_id < self._state.get().next_id():
                raise ValueError(f"lay_id {lay_id} was not reserved here")
            if index == -1 or candidate != lay_id:
                alias = self.extra_id(lay_id, True)
                index = alias.index
            if not self._state.get().admit(index, alias is not None):
                raise ValueError(f"lay_id {lay_id} was not reserved here")
        record = cls(lay_id, layer, datatype, lay_type, x, y, sizes, offsets,
                     polygon_array, edge_array, is_original, edge_pair_array, text_array,
                     deep_rows, edge_variants, edge_resolved, in_cells)
        exported = record if alias is None else (record, alias)
        self._state.get().publish(index, self.keep(exported), _storage_payload(record))
        if is_original:
            key = (int(layer), int(datatype), lay_type)
            coords = _store_coordinates(key[0], key[1])
            key_hash = _store_key_hash(key)
            spelling = self.spelling(coords, lay_type, key_hash, True)
            saved_kind = lay_type
            if self._foreign_kinds:
                prior = self._state.get().key_metadata(coords, spelling)
                if prior:
                    saved_kind = _store_exported(prior)[1]
            metadata = self.keep((spelling, saved_kind, lay_id, alias))
            self._state.get().key(index, coords, spelling, metadata, key_hash)
        return lay_id

    cdef shared_ptr[Description] describe(self, tuple values) except *:
        cdef shared_ptr[Description] result = make_shared[Description]()
        cdef Description* info = result.get()
        # Examine only plain machine integers and the engine's canonical names.
        # Conversion hooks and malformed tuples run at the first unbuilt lookup.
        if (len(values) in (3, 4) and _store_machine_int(values[0])
                and _store_machine_int(values[1]) and type(values[2]) is str
                and (len(values) == 3 or values[3] is None or _store_machine_int(values[3]))):
            for k in range(4):
                if values[2] is _reservation_kinds[k]:
                    info.layer, info.datatype = values[0], values[1]
                    info.kind = k
                    if len(values) == 4 and values[3] is not None:
                        info.has_count = True
                        info.count = values[3]
                    return result
        info.arguments = self.keep(values)
        return result

    def _reserve(self, build, described):
        cdef int64_t index = self._state.get().reserve(self.keep(build))
        if described is not None:
            self._state.get().describe(index, self.describe(tuple(described)))
        return index

    def _base(self, cls, lay_id, build):
        lay_id = int(lay_id)
        cdef int64_t index = _issued_index(lay_id)
        cdef shared_ptr[Description] desc = self._state.get().description(index)
        cdef Description* info = desc.get()
        if info != NULL and not build and self._state.get().is_reserved(index):
            if info.arguments:
                return cls(self, lay_id, *_store_exported(info.arguments))
            return cls(self, lay_id, info.layer, info.datatype, _reservation_kinds[info.kind],
                       info.count if info.has_count else None)
        cdef StorageHandle pending = self._state.get().take_builder(index)
        if pending:
            builder = _store_exported(pending)
            if builder is not None:
                builder(self, lay_id)
        cdef StorageHandle record = self._state.get().record(index)
        if record:
            return _store_record(record)
        raise KeyError(
            f"lay_id {lay_id} is not live in this layout -- either it "
            f"was never registered here, or the layer it named has been "
            f"released and every reference into it died with it") from None

    def _id_of(self, layer, datatype, kind):
        key = (int(layer), int(datatype), kind)
        cdef string coords = _store_coordinates(key[0], key[1])
        spelling = self.spelling(coords, kind, _store_key_hash(key), False)
        cdef StorageHandle metadata
        if spelling is not None:
            metadata = self._state.get().key_metadata(coords, spelling)
            if metadata:
                return _store_exported(metadata)[2]

    def _originals(self, kind):
        cdef vector[StorageHandle] records
        cdef size_t i
        cdef int64_t index = 0
        cdef StorageHandle current, record
        cdef shared_ptr[NativeLayerStore] keys = self._state
        cdef ReadCursor cursor
        if type(kind) is str and not self._foreign_kinds:
            records = keys.get().originals(b"s" + kind.encode("utf8", "surrogatepass"))
            return [_store_record(records[i]) for i in range(records.size())]
        # A foreign comparison can mutate the original-key dictionary. Its
        # iterator stays on those keys; the record lookup reads the current store.
        cursor = keys.get().cursor()
        result = []
        while True:
            current = keys.get().next_key(cursor, index)
            if not current:
                return result
            saved = _store_exported(current)[1]
            if saved == kind:
                record = self._state.get().record(index)
                if record:
                    result.append(_store_record(record))

    def _drop(self, layer, datatype, kind):
        key = (int(layer), int(datatype), kind)
        if self._state.get().keys_empty():
            return
        cdef string coords = _store_coordinates(key[0], key[1])
        spelling = self.spelling(coords, kind, _store_key_hash(key), False)
        if spelling is not None:
            self._state.get().drop(coords, spelling)

    def _drop_generated(self, lay_id):
        cdef int64_t index = _issued_index(int(lay_id))
        cdef StorageHandle record
        if type(lay_id) is int:
            self._state.get().drop_generated(index)
        else:
            record = self._state.get().record(index)
            if record.get() != NULL and not _store_record(record).is_original:
                self._state.get().drop_id(_issued_index(int(lay_id)))

    cdef void change(self, object integer, int64_t step) except *:
        cdef int64_t index = _issued_index(integer)
        if index != -1:
            self._state.get().count(index, step)
        else:
            self._state.get().count_external(hex(integer).encode("ascii"), step)

    def _count(self, lay_id, step):
        self.change(lay_id, step)

    def _transfer(self, layer, slot, value, old):
        if value is not None:
            self.change(value, 1)
        object.__setattr__(layer, slot, value)
        if old is not None:
            self.change(old, -1)

    cdef void release_slot(self, object layer, str slot) except *:
        try:
            value = object.__getattribute__(layer, slot)
        except AttributeError:
            return
        if value is not None:
            self.change(int(value), -1)

    def _release_ids(self, layer):
        self.release_slot(layer, "_lay_id_held")
        self.release_slot(layer, "_ref_base_id_held")
        self.release_slot(layer, "_edge_owner_id_held")

    def _count_backlog(self):
        return self._state.get().backlog()

    def _is_reserved(self, lay_id):
        return bool(self._state.get().is_reserved(_issued_index(int(lay_id))))

    def _is_read(self, lay_id):
        cdef int64_t index = _issued_index(int(lay_id))
        cdef shared_ptr[StoredPayload] payload = self._state.get().payload(index)
        if payload.get() == NULL:
            return False
        if payload.get().original.dynamic:
            return _store_record(self._state.get().record(index)).is_original
        return bool(payload.get().original.value)

    def _is_live(self, lay_id):
        return bool(self._state.get().is_live(_issued_index(int(lay_id))))

    def _claims_for(self, lay_id):
        lay_id = int(lay_id)
        cdef int64_t index = _issued_index(lay_id)
        if index == -1:
            return self._state.get().claims_external(hex(lay_id).encode("ascii"))
        return self._state.get().claims(index)

    def _clear(self):
        self._state.get().clear()

    def _length(self):
        return self._state.get().size()

    def _summary(self):
        return f"<LayerStore layers={self._state.get().built_size()} next_id={self._state.get().next_id()}>"


cdef list _storage_table_registry():
    """The one table-type registry every part of davinci._kernel reads (made on first use)."""
    global _storage_table_types
    if _storage_table_types is None:
        _storage_table_types = [None, None, None, None]
    return _storage_table_types
