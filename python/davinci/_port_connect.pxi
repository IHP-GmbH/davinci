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

from cpython.sequence cimport PySequence_Fast_ITEMS
from cpython.method cimport PyMethod_Check


def _connect_clear(_ConnectivitySession receiver not None):
    receiver._clear_layers()
    receiver._globals = {}
    receiver._texts = {}
    receiver._implicit = _ConnectRules(receiver, True)
    receiver._explicit = _ConnectRules(receiver, False)
    receiver._reset()


def _connect_index(_ConnectivitySession receiver not None, layer):
    cdef int64_t index = receiver.session.find(<uintptr_t>id(layer))
    if index >= 0 and receiver._layers[index] is layer:
        return index
    return None


def _connect_base(_ConnectivitySession receiver not None):
    cdef _ExtractionCache cache = receiver._merged
    cdef ConnectBase base = ConnectState.extension_base(
        bool(receiver._globals or receiver._implicit or receiver._explicit),
        cache._cpp == "deep", cache._extracted is not None)
    if base == ConnectBase.Current:
        layers, pairs = cache._extracted
        return (layers, pairs, cache.label_view, cache.state.count, cache._copies)
    return cache._previous if base == ConnectBase.Previous else None


def _connect_link(_ConnectivitySession receiver not None, int64_t first, int64_t second, bint soft=False, name=None):
    previous = receiver._extension_base() if not soft and name is None else None
    receiver.session.connect(first, second, soft and name is None)
    if name is not None:
        receiver._add_global(name, first)
        if soft:
            receiver.session.connect(first, -1, True)
    receiver._reset()
    receiver._merged._previous = previous


cdef class _ConnectRules:
    """Compiled name rules, with deferred coercion for caller-defined strings and cell patterns."""

    def __cinit__(self, _ConnectivitySession receiver not None, bint implicit):
        self.implicit = implicit
        self.allocation = receiver.session.rules(implicit)
        self.rules = self.allocation.get()
        if self.rules == NULL:
            raise ValueError("uninitialized connectivity declarations")

    def __len__(self):
        return self.rules.size()

    def append(self, declaration):
        cell, names = declaration
        words = (names,) if self.implicit else names
        cdef P5NameRule rule
        ordinary = ((cell is None or type(cell) is str) and
                    all(type(word) is str for word in words))
        if ordinary:
            try:
                rule.has_cell = cell is not None
                rule.cell = b"" if cell is None else (<str>cell).encode("utf8")
                rule.names = _p5_names(words)
            except UnicodeEncodeError:
                # The public command accepts a surrogate until a label join consumes it.
                ordinary = False
        cdef size_t slot = self.rules.size()
        self.rules.push_back(move(rule))
        if not ordinary:
            try:
                if self.deferred is None:
                    self.deferred = {}
                self.deferred[slot] = declaration
            except BaseException:
                self.rules.pop_back()
                raise

    cdef vector[P5NameRule] snapshot(self) except *:
        if self.deferred is None:
            return self.rules[0]
        cdef vector[P5NameRule] out
        cdef size_t slot = 0
        cdef P5NameRule rule
        while slot < self.rules.size():
            external = self.deferred.get(slot)
            if external is None:
                out.push_back(self.rules[0][slot])
            else:
                cell, names = external
                rule.has_cell = cell is not None
                rule.cell = b"" if cell is None else str(cell).encode("utf-8")
                rule.names = _p5_names([names] if self.implicit else names)
                out.push_back(move(rule))
            slot += 1
        return out


def _connect_pending(_ConnectivitySession receiver not None):
    return receiver._merged.state.labels.get() == NULL


def _connect_any_deep(layers):
    from davinci import cppnets, flatness
    cdef uint8_t preferences[128]
    cdef size_t used = 0
    cdef bint deep = False
    # Admit all operands in declaration order, including those after a deep
    # operand. Their layout or preference accessor can still raise.
    for layer in layers:
        if layer._layout is None:
            continue
        hollow = getattr(type(layer), "_cpp_hollow", None)
        if hollow is not None and hollow(layer):
            preferences[used] = bool(cppnets._is_cover(layer))
        else:
            preferences[used] = bool(flatness.prefers_deep(layer))
        used += 1
        if used == sizeof(preferences):
            deep |= ConnectState.any_deep(preferences, used)
            used = 0
    return bool(deep | ConnectState.any_deep(preferences, used))


def _connect_extends(_ConnectivitySession receiver not None, previous, pairs):
    layers, old_pairs = previous[0], previous[1]
    if receiver._globals or receiver._implicit or receiver._explicit:
        return False
    if len(layers) > len(receiver._layers) or not old_pairs <= pairs:
        return False
    before = layers if type(layers) in (list, tuple) else tuple(layers)
    current = receiver._layers
    if type(current) not in (list, tuple):
        current = tuple(current)
    return ConnectState.same_prefix(PySequence_Fast_ITEMS(before), len(before),
                                    PySequence_Fast_ITEMS(current), len(current))


def _connect_take_previous(_ConnectivitySession receiver not None, pairs):
    cdef _ExtractionCache cache = receiver._merged
    previous, cache._previous = cache._previous, None
    return previous if previous is not None and receiver._extends(previous, pairs) else None


def _connect_spare(layer, flat):
    if flat is layer:
        from copy import copy
        return copy(layer)
    return None


def _connect_keep_flat(_ConnectivitySession receiver not None, flats):
    receiver._merged._flat = flats
    # Each public wrapper owns its registry claim. Only same-object flats need a spare.
    receiver._merged._spare = [_connect_spare(layer, flat) for layer, flat in zip(receiver._layers, flats)]


cdef object _connect_live(flat, spare):
    from davinci.connectivity import _alive
    return flat if spare is None or _alive(flat) else spare


def _connect_live_flat(_ConnectivitySession receiver not None, k):
    cdef _ExtractionCache cache = receiver._merged
    return _connect_live(cache._flat[k], None if cache._spare is None else cache._spare[k])


cdef object _connect_vertices(flat):
    from davinci.layer import Layer
    read = flat._host_row_vertices
    if PyMethod_Check(read) and read.__func__ is Layer._host_row_vertices:
        return frame_vertices(flat)
    return read()


def _connect_flat_inputs(layers):
    from davinci.cpproute import rows_for_nets
    # Materialize every flat operand before asking any of them for its row stream.
    flats = [rows_for_nets(layer).as_flat() for layer in layers]
    return flats, [_connect_vertices(flat)[:3] for flat in flats]


def _connect_flat_labels(streams, _StackPairs pairs not None, threads):
    from davinci import _cppgpu
    cdef vector[int64_t] lengths
    lengths.reserve(len(streams))
    # Foreign accessors supply array-like columns. Their conversions precede
    # the lane request and the native stack's coordinate checks.
    inputs = streams
    cdef bint public_sizes = False
    for k, stream in enumerate(streams):
        if any(not isinstance(v, _PinnedColumn) and type(v) is not np.ndarray for v in stream):
            if inputs is streams:
                inputs = list(streams)
            inputs[k] = tuple(v if isinstance(v, _PinnedColumn) else np.asarray(v) for v in stream)
    for stream in inputs:
        sizes = stream[2]
        public_sizes |= not isinstance(sizes, _PinnedColumn)
        lengths.push_back(len(sizes) if isinstance(sizes, _PinnedColumn) else sizes.shape[0])
    cdef pair[uint64_t, uint64_t] count = p5_ring_count(lengths)
    budget, minimum = _cppgpu.nets_request((int(count.first) << 64) + int(count.second))
    dense, stats = net_components(inputs, pairs, threads, lane_min_rings=minimum, lane_budget=budget, _native=True)
    _cppgpu.note_nets(stats)
    if public_sizes:
        # Public size headers can change inside a lane or buffer callback. The
        # original partition reads their shape after the component call.
        for k, (_, _, sizes) in enumerate(streams):
            if not isinstance(sizes, _PinnedColumn):
                lengths[k] = int(sizes.shape[0])
    cdef _SessionColumns table = _SessionColumns.__new__(_SessionColumns)
    table.spans[0] = ConnectState.partition((<_PinnedColumn>dense).span, lengths)
    return table, stats["nets"]


cdef class _ConnectNetColumn(_PinnedColumn):
    """Export the shared public net column only when an answer's attribute is read."""

    def export(self):
        from davinci._port_p5_cmds import interface_view
        if self._exported is None:
            base = self.headers.get(self.index)
            if base is None:
                base = _PinnedColumn.export(self)
                self.headers[self.index] = base
            self._exported = interface_view(base)
        return self._exported


def _connect_net_column(_SessionColumns table not None, Py_ssize_t k):
    cdef _ConnectNetColumn result = _ConnectNetColumn.__new__(_ConnectNetColumn)
    result.span = table.spans[0].at(k)
    result.headers, result.index = table.exports, k
    if table.exports.get(k) is not None:
        # Capture the existing public header (possibly reshaped by its reader).
        result.export()
    return result


def _connect_select(layer, bint empty=False):
    from davinci.layer import Layer
    from davinci._port_p3_cmds import Mixin as P3Mixin
    from davinci._port_p8_cmds import Mixin as P8Mixin
    from davinci._cpphier import HierCppLayer
    select = layer.select
    cdef int64_t count = 0 if empty else layer.size
    cdef TypedSpan rows
    with nogil:
        rows = ConnectState.row_indices(count)
    method = select.__func__ if PyMethod_Check(select) else None
    if method is Layer.select or method is P3Mixin.select or method is P8Mixin.select or method is HierCppLayer.select:
        return select(_p3_handle(rows))
    return select(pinned_column_v1(None, rows).export().copy())


cdef class _ConnectRingReader:
    """The handles for one answer survive a forget or a new generation of the stack."""

    def __call__(self):
        if self.stream is None:
            flat = _connect_live(self.flat, self.spare)
            x, y, sizes, offsets = _connect_vertices(flat)
            return (*(_connect_buffer(value) for value in (x, y, sizes)), self.labels)
        nets = self.labels if self.remap is None else port_p5_gather(self.remap, self.labels, _retain=True)
        stream = self.stream()
        if type(stream) is PortP5Columns:
            return (*stream.column(slice(None)), _connect_buffer(nets))
        return (*(_connect_buffer(v) for v in stream), _connect_buffer(nets))


cdef object _connect_buffer(value):
    return PortP5Column(value) if isinstance(value, _PinnedColumn) else value


def _connect_answer(_ConnectivitySession receiver not None, Py_ssize_t k):
    from davinci.cppnets import CopyStreams
    cdef _ConnectRingReader reader = _ConnectRingReader()
    cdef _ExtractionCache cache = receiver._merged
    cdef _PinnedColumn pin
    if cache._cpp == "flat":
        reader.flat, reader.spare = cache._flat[k], cache._spare[k]
        base = cache.label_view.exports.get(k)
        reader.labels = PortP5Column(base if base is not None else
                                     pinned_column_v1(None, cache.label_view.spans[0].at(k)))
    else:
        copies = cache._copies
        lo, hi = copies["cbounds"][k], copies["cbounds"][k+1]
        streams = copies["streams"]
        reader.stream = streams.reader(k, _native=True) if type(streams) is CopyStreams else streams.reader(k)
        comp = copies["comp"]
        value = _p5_column_argument(comp)
        if (isinstance(value, _PinnedColumn) and (<_PinnedColumn>value).span.kind() == ColumnKind.Int64
                and placement_admit((<_PinnedColumn>value).span).stride == 1):
            pin = value
            first, stop, _ = slice(lo, hi).indices(len(pin))
            reader.labels = PortP5Column(pinned_column_v1(pin._owner, ConnectState.copy_labels(
                pin.span, first, max(0, stop-first))))
        else:
            reader.labels = PortP5Column(comp[lo:hi])
        reader.remap = cache._net_remap
    return reader


cdef object _connect_project(tree, tuple raw, int threads, budget, bint with_source):
    from davinci._core import PlacementTree, _report_projection
    if type(tree) is PlacementTree:
        if _foreign_dimensions(raw):
            _refuse_schema(tree, raw, "expand", None)
        x, y, first, sizes, owner = raw
        pins = _projection_pins(x, y, first, sizes, owner)
        return _report_projection(tree, pins, False, with_source, threads, budget)
    options = {"with_source": True} if with_source else {}
    return tree.expand(*(_store_export(v) for v in raw), threads=threads, host=True, budget=budget, **options)


def _connect_text_markers(layer, labels, sizes=None):
    from davinci.placement import layout_tree, _memory_box_bytes
    count = len(_placement_slot(labels, "x"))
    first = pinned_column_v1(None, ConnectState.row_indices(count))
    tree = layout_tree(layer._layout)
    x, y = _placement_slot(labels, "x"), _placement_slot(labels, "y")
    if sizes is None:
        sizes = facade_sequence(count, value=1, _native=True)
    owner = _placement_slot(labels, "cell_trans_id")
    _, x, y, source = _connect_project(tree, (x, y, first, sizes, owner), 1, _memory_box_bytes(), True)
    return port_p5_text_markers(x, y, _retain=True), source


def _connect_stream_columns(stream):
    if type(stream) is PortP5Columns:
        return tuple(_p5_column_argument(v) for v in stream.column(slice(None)))
    return tuple(stream)


def _connect_place_copies(tree, read, threads, budget):
    raw = _connect_stream_columns(read)
    sizes, x, y = _connect_project(tree, raw, threads, budget, False)
    return x, y, sizes if isinstance(sizes, _PinnedColumn) else np.asarray(sizes).astype(np.int64, copy=False)


def _connect_extract_deep(receiver):
    # The deep route: per-copy and stored-row labels, then the global and name joins.
    from davinci.connectivity import _columns
    pairs = _stack_declarations(receiver)
    got = receiver._deep_cpp(pairs)
    receiver._labels, receiver._n_nets, receiver._copies = got
    receiver._cpp = "deep"
    bounds, torn = receiver._copies["bounds"], receiver._copies["torn"]
    receiver._torn = port_p5_torn_layers(torn, bounds, len(receiver._layers))
    receiver._flat = list(receiver._layers)
    receiver._deep = True
    receiver._net_frame = receiver._copies["net_frame"]
    receiver._join_globals()
    receiver._join_names()
    receiver._labels = _columns(receiver._labels)


def _connect_join_globals(receiver):
    from davinci._port_p5_cmds import host
    declared = bool(receiver._globals)
    if not ConnectState.joins(declared, declared and bool(receiver._labels)):
        return
    groups = [[host(receiver._labels[k]) for k in sorted(members)]  # loop-ok: layers
              for _name, members in sorted(receiver._globals.items())]  # loop-ok: declarations
    receiver._native_remap(port_p5_join_columns(receiver._n_nets, groups))


def _connect_join_names(receiver):
    from davinci._port_p5_cmds import host
    rules = bool(receiver._implicit or receiver._explicit)
    if not ConnectState.joins(rules, rules and bool(receiver._texts)):
        return
    columns = [(strings, host(receiver._labels[k]))  # loop-ok: text layers
               for k, strings in sorted(receiver._texts.items())]
    receiver._native_remap(port_p5_name_remap(
        receiver._n_nets, columns, receiver._implicit, receiver._explicit,
        str(getattr(receiver._layout, "top_cell", "") or "")))


def _connect_remap(receiver, remap):
    from davinci._port_p5_cmds import column, host
    prior = receiver._net_remap
    receiver._net_remap = column(remap if ConnectState.compose(prior is not None) == ConnectCompose.Keep
                                 else port_p5_gather(remap, host(prior)))
    receiver._labels = [port_p5_gather(remap, host(lab)) for lab in receiver._labels]  # loop-ok: layers
    if receiver._copies is not None:
        receiver._copies["_native_remap"] = receiver._net_remap
