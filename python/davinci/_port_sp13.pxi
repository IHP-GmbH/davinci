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

from functools import wraps as _session_wraps
from threading import RLock as _SessionLock

from libcpp.set cimport set as cpp_set
from libcpp.unordered_map cimport unordered_map as cpp_umap
from libcpp.unordered_set cimport unordered_set as cpp_uset


cdef shared_ptr[DefaultSessions] _session_defaults = make_shared[DefaultSessions]()


cdef object connectivity_session_v1(const OwnerToken& layout, object netter):
    """Cross-extension session handoff for a live core layout."""
    cdef shared_ptr[void] ref
    cdef _ConnectivitySession receiver
    if netter is not None:
        receiver = netter
        receiver.session.publish(_session_defaults, layout, store_exporter_pin(_storage_weakref.ref(receiver)))
        return
    ref = _session_defaults.get().default_for_layout(layout)
    return (<object>ref.get())() if ref.get() != NULL else None


def _default_connectivity(layout):
    from davinci._core import Layout
    if isinstance(layout, Layout):
        return Layout._connectivity_session(layout)
    cdef shared_ptr[void] ref = _session_defaults.get().default_for_layout(<uintptr_t>id(layout))
    return (<object>ref.get())() if ref.get() != NULL else None


def _connectivity_has_nets(layer, bint public=False):
    # The reference body reads the public descriptor (possibly overridden).
    # The routed command historically reads the stored handle directly.
    column = layer.net_ids if public else layer._net
    return ConnectivitySession.has_nets(NULL if column is None else <void*>column)


cdef TypedSpan _session_label_span(object value):
    cdef const int64_t[::1] data
    cdef vector[int64_t] copy
    cdef TypedSpan span
    cdef _P5Buffer geometry
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span
    array = np.asarray(value)
    base = array
    while type(base) is np.ndarray:
        base = base.base
    if (array.ndim == 1 and array.size and array.dtype == np.int64 and array.flags.c_contiguous
            and isinstance(base, memoryview)):
        data = array
        if isinstance(base.obj, _PinnedBuffer):
            return label_slice((<_PinnedBuffer>base.obj).admitted, &data[0], data.shape[0])
        if isinstance(base.obj, _P8Owner):
            span = buffer_span((<_P8Owner>base.obj)._buffer)
            return label_slice(span.view(span.kind(), span.width(), 0, span.length()), &data[0], data.shape[0])
        if isinstance(base.obj, _P5Buffer):
            geometry = base.obj
            if isinstance(geometry._owner, PortP5Geometry):
                span = geometry_column(store_exporter_pin(geometry._owner), <int64_t*>geometry._data, geometry._shape)
                return label_slice(span.view(span.kind(), span.width(), 0, span.length()), &data[0], data.shape[0])
    # External stack providers can supply a host column with no native owner.
    copy = _p5_copy(array)
    return take_column(copy)


cdef class _SessionColumns(PortP5Columns):
    """Pin label or totals spans independently of later declarations."""

    def __cinit__(self):
        self.table = make_shared[vector[TypedSpan]]()
        self.spans = self.table.get()
        self.exports = _storage_weakref.WeakValueDictionary()

    def __init__(self, columns):
        self.spans.reserve(len(columns))
        for column in columns:  # One handle per registered layer.
            self.spans.push_back(_session_label_span(column))

    def __len__(self):
        return self.spans.size()

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[k] for k in range(*key.indices(len(self))))
        cdef Py_ssize_t k = key
        if k < 0:
            k += <Py_ssize_t>self.spans.size()
        if k < 0 or <size_t>k >= self.spans.size():
            raise IndexError("list index out of range")
        array = self.exports.get(k)
        if array is None:
            array = pinned_column_v1(None, self.spans[0][k]).export()
            self.exports[k] = array
        return array

    def __iter__(self):
        return (self[k] for k in range(len(self)))

    def column(self, key):
        return PortP5Column(self[key])


cdef class _ExtractionCache:
    # The stack owns its records. Their wrapper pins remain visible to cyclic GC.

    def __cinit__(self):
        self.allocation = make_shared[Extraction]()
        self.state = self.allocation.get()
        self._extraction = object()

    def get(self, key):
        kind, layer, perimeter = key
        cdef shared_ptr[void] value = self.state.cached(layer, 2 * (kind == "totals") + bool(perimeter))
        return <object>value.get() if value.get() != NULL else None

    def __setitem__(self, key, value):
        kind, layer, perimeter = key
        if kind == "totals":
            value = _SessionColumns(value)
        self.state.remember(layer, 2 * (kind == "totals") + bool(perimeter), store_exporter_pin(value))

    def values(self):
        cdef vector[shared_ptr[void]] entries = self.state.values()
        return [<object>entries[i].get() for i in range(entries.size())]


cdef class _StackPairs:
    def __iter__(self):
        return (self.links[i] for i in range(self.links.size()))

    def __le__(self, _StackPairs other):
        return includes_pairs(other.links, self.links)


cdef class _GlobalMembers:
    def __iter__(self):
        return iter([layer for layer in self.layers])


cdef class _ConnectivitySession:
    """Interface pins for layer wrappers and the stack's compiled extraction handles."""

    def __cinit__(self):
        self.lock = _SessionLock()
        self.reset_extraction()

    def _publish(self, core):
        from davinci._core import Layout
        if isinstance(core, Layout):
            Layout._connectivity_session(core, self)
            self.core = None
            return
        # Foreign layout wrappers have interface identity only.
        self.session.publish(_session_defaults, <uintptr_t>id(core), store_exporter_pin(_storage_weakref.ref(self)))
        self.core = core

    def _clear_layers(self):
        self.session.clear()
        self._layers = []

    cdef void reset_extraction(self) except *:
        cdef _ExtractionCache fresh = _ExtractionCache()
        self.session.invalidate(fresh.allocation)
        self._merged = fresh

    def _reset_extraction(self):
        self.reset_extraction()

    def _find_layer(self, layer):
        cdef int64_t k = self.session.find(<uintptr_t>id(layer))
        return None if k < 0 else k

    def _append_layer(self, layer, source):
        cdef Py_ssize_t k = len(self._layers)
        self._layers.append(layer)
        try:
            self.session.register_layer(<uintptr_t>id(layer), <uintptr_t>id(source), k)
        except BaseException:
            self._layers.pop()
            raise
        return k

    def _connect_pair(self, int64_t a, int64_t b, bint soft=False):
        self.session.connect(a, b, soft)

    def _add_global(self, name, int64_t layer):
        cdef _GlobalMembers members = self._globals.setdefault(name, _GlobalMembers())
        members.layers.insert(layer)

    def _pair_count(self):
        return self.session.pairs(False).size()

    @property
    def _index(self):
        return self.session.index()

    @property
    def _pairs(self):
        return self.session.pairs(False)

    @property
    def _soft_pairs(self):
        return self.session.pairs(True)

    @property
    def _torn(self):
        return self._merged.state.torn

    @_torn.setter
    def _torn(self, layers):
        self._merged.state.torn = layers

    def _is_torn(self, int64_t layer):
        return self._merged.state.torn.count(layer) != 0

    @property
    def _labels(self):
        return self._merged.label_view

    @_labels.setter
    def _labels(self, value):
        cdef _SessionColumns view
        if value is self._merged.label_view:
            return
        if value is None:
            self._merged.state.labels.reset()
        else:
            view = value if isinstance(value, _SessionColumns) else _SessionColumns(value)
            self._merged.state.labels = view.table
            value = view
        self._merged.label_view = value

    @property
    def _n_nets(self):
        return self._merged.state.count

    @_n_nets.setter
    def _n_nets(self, int64_t value):
        self._merged.state.count = value


def _stack_declarations(netter):
    cdef _StackPairs snapshot = _StackPairs()
    cdef int64_t count = len(netter._layers)
    if isinstance(netter, _ConnectivitySession):
        snapshot.links = stack_pairs((<_ConnectivitySession>netter).session.pairs(False), count)
        return snapshot
    cdef cpp_set[pair[int64_t, int64_t]] pairs = netter._pairs
    snapshot.links = stack_pairs(pairs, count)
    return set(snapshot)


cdef class _ExtractionField:
    """Forward a stack interface handle to the currently admitted extraction."""

    def __init__(self, str field):
        self.field = field

    def __get__(self, _ConnectivitySession receiver, owner):
        if receiver is None:
            return self
        return getattr(receiver._merged, self.field)

    def __set__(self, _ConnectivitySession receiver, value):
        setattr(receiver._merged, self.field, value)


def _session_command(method):
    """Serialize declaration changes with complete reads of the same extraction."""
    @_session_wraps(method)
    def call(self, *args, **kwargs):
        if not isinstance(self, _ConnectivitySession):
            return method(self, *args, **kwargs)
        lock = (<_ConnectivitySession>self).lock
        with lock:
            return method(self, *args, **kwargs)
    return call
