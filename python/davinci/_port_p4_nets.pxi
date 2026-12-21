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


cdef class _P4Words:
    """A column owned by the distance command, with an explicit array export."""

    cdef CP4Coord view(self) noexcept:
        if self.is_narrow:
            return CP4Coord(self.narrow.data(), self.narrow.size())
        return CP4Coord(self.words.data(), self.words.size())

    @property
    def dtype(self):
        return np.dtype(np.int32 if self.is_narrow else np.int64)

    @property
    def size(self):
        return len(self)

    @property
    def shape(self):
        return (len(self),)

    def __len__(self):
        return self.view().size()

    def __array__(self, dtype=None, copy=None):
        self.exported = True
        if self.is_narrow and not self.narrow.empty():
            out = _p5_buffer_view(self, self.narrow.data(), self.narrow.size(), 4, b"i")
        elif not self.words.empty():
            out = _p5_buffer_view(self, self.words.data(), self.words.size(), 8, _numpy_formats[<int>ColumnKind.Int64])
        else:
            out = np.empty(0, dtype=self.dtype)
        return np.asarray(out, dtype=dtype).copy() if copy else np.asarray(out, dtype=dtype)

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __setitem__(self, key, value):
        np.asarray(self)[key] = value

    def tolist(self):
        return np.asarray(self).tolist()


cdef _P4Words _p4_input(values, bint compact=False):
    """Snapshot at admission, before a later argument can mutate this column."""
    if type(values) is _P4Words and not (<_P4Words>values).exported:
        if compact or not (<_P4Words>values).is_narrow:
            return <_P4Words>values
    cdef _P4Words out = _P4Words.__new__(_P4Words)
    cdef const int32_t[::1] narrow
    cdef int64_t[::1] wide
    if compact and type(values) is np.ndarray and values.dtype == np.int32:
        narrow = np.ascontiguousarray(values)
        out.is_narrow = True
        p4_snapshot(out.narrow, &narrow[0] if narrow.shape[0] else <const int32_t*>NULL, narrow.shape[0])
    else:
        wide = np.ascontiguousarray(values, dtype=np.int64)
        p4_snapshot(out.words, &wide[0] if wide.shape[0] else <int64_t*>NULL, wide.shape[0])
    return out


cdef object _p4_export_words(const vector[int64_t]& words):
    """Give explicit callers an independent, writable NumPy allocation."""
    out = np.empty(words.size(), dtype=np.int64)
    cdef int64_t[::1] view = out
    if words.size():
        memcpy(&view[0], words.data(), words.size() * sizeof(int64_t))
    return out


cdef object _p4_output(vector[int64_t]& words, bint owned):
    if not owned:
        return _p4_export_words(words)
    cdef _P4Words out = _P4Words.__new__(_P4Words)
    out.words.swap(words)
    return out


cdef void _p4_bind_field(P4ProjectionFields& fields, size_t i, object values, list pins) except *:
    a = np.ascontiguousarray(values, dtype=np.int64)
    cdef int64_t[::1] field = a
    if not a.flags.aligned:
        field = a.copy()
    pins.append(field)
    fields.bind(i, &field[0] if field.shape[0] else NULL, field.shape[0])


cdef P4ProjectionPlan _p4_projection_plan(dict plan, list pins) except *:
    cdef P4ProjectionFields fields
    cdef int64_t cells = int(plan["n_cells"]), top = int(plan["top"])
    cdef int64_t singles = len(plan["s_parent"]), arrays
    cdef size_t i = 0
    for key in ("s_parent", "s_ref_cell", "s_ref_ct", "s_dx", "s_dy"):
        _p4_bind_field(fields, i, plan[key], pins)
        i += 1
    arrays = len(plan["a_parent"])
    for key in ("a_parent", "a_ref_cell", "a_ref_ct", "a_x", "a_y", "a_cols", "a_rows",
                "a_csx", "a_csy", "a_rsx", "a_rsy"):
        _p4_bind_field(fields, i, plan[key], pins)
        i += 1
    return fields.plan(cells, top, singles, arrays)


cdef class _P4Placement:
    cdef void load(self, dict plan) except *:
        self.cells = _p4_input(plan["cell_of"])
        self.copies = _p4_input(plan["_flat_multiplicity"])
        self.mirrors = _p4_input(plan["ct_mirror"])
        cdef const double[::1] av = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
        cdef const double[::1] mv = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
        p4_snapshot(self.angles, &av[0] if av.shape[0] else <const double*>NULL, av.shape[0])
        p4_snapshot(self.magnifications, &mv[0] if mv.shape[0] else <const double*>NULL, mv.shape[0])
        self.pins = []
        self.plan = _p4_projection_plan(plan, self.pins)


cdef class _P4EdgeColumns:
    """Native property and endpoint columns for an edge expression layer."""

    def columns(self):
        return _p8_views(self.buffers)


cdef class _P4EdgeRows:
    """Own the projected row matrix until its destination takes the edges."""

    def edge_array(self, dtype, bint self_owned):
        """Place expression coordinates and report row identities in their destination buffers."""
        from davinci.arrays import EdgeArray

        cdef _P4EdgeColumns out = _P4EdgeColumns.__new__(_P4EdgeColumns)
        out.size = self.words.size() // 4
        out.dtype = np.dtype(dtype)
        cdef int width = _P8_TYPES[out.dtype.name]
        with nogil:
            out.buffers = p4_expression_columns(self.words, width, self_owned)
        return EdgeArray._from_native(out)

    def edges(self, uint32_t key):
        return Edges.wrap(edge_set_from_rows(key, self.words.data(), self.words.size() // 4, True), key)


cdef object _p4_edge_output(vector[int64_t]& rows, bint owned):
    if not owned:
        return _p4_export_words(rows).reshape(-1, 4)
    cdef _P4EdgeRows out = _P4EdgeRows.__new__(_P4EdgeRows)
    out.words.swap(rows)
    return out


def port_p4_project_edges(dict plan, array, variants, selected, uint64_t budget, *, bint owned=False):
    """Project directed edges. Keep projected rows native when requested."""
    cdef _P4Words x1 = _p4_input(np.asarray(array.x1), True), y1 = _p4_input(np.asarray(array.y1), True)
    cdef _P4Words x2 = _p4_input(np.asarray(array.x2), True), y2 = _p4_input(np.asarray(array.y2), True)
    column = np.asarray(variants)
    cdef _P4Words ids
    if selected is not None:
        ids = _p4_input(np.asarray(selected))
        column = _p4_gather_net(column, ids.words, True)
    cdef _P4Words owners = _p4_input(column)
    cdef _P4Placement p = _P4Placement.__new__(_P4Placement)
    p.load(plan)
    cdef CP4Coord ax = x1.view(), ay = y1.view(), bx = x2.view(), by = y2.view()
    cdef vector[int64_t] rows
    with nogil:
        rows = p4_deep_edge_rows(p.plan, ax, ay, bx, by, owners.words, p.cells.words,
                                 p.angles, p.magnifications, p.mirrors.words, p.copies.words, budget)
    return _p4_edge_output(rows, owned)


def port_p4_local_scope(dict plan, columns, nets, other_columns=None, other_nets=None):
    """Prove shared label ownership over both admitted operands."""
    cdef _P4Words owners = _p4_owners(columns)
    cdef _P4Words cells = _p4_input(plan["cell_of"])
    cdef _P4Words labels = _p4_net_input(nets)
    cdef _P4Words other_owners = _P4Words(), other_labels = _P4Words()
    if other_columns is not None:
        other_owners = _p4_owners(other_columns)
        other_labels = _p4_net_input(other_nets)
    cdef vector[int64_t] scope
    with nogil:
        scope = p4_local_net_scope(P4Both(owners.words, other_owners.words), cells.words,
                                   P4Both(labels.words, other_labels.words))
    return None if scope.size() != 2 else (scope[0], scope[1])


cdef _P4Words _p4_net_input(object values):
    return _p4_input(values if type(values) is _P4Words else np.asarray(values))


cdef _P4Words _p4_owners(object columns):
    if type(columns) is _P4RingInputs:
        return (<_P4RingInputs>columns).owners
    return _p4_net_input(columns[3])


def port_p4_row_net_frames(dict plan, columns, nets, frames, other_columns=None, other_nets=None, *, bint owned=False):
    """Resolve the frame table shared by the subject and partner."""
    cdef _P4Words owners = _p4_owners(columns), labels = _p4_net_input(nets)
    cdef _P4Words other_owners = _P4Words(), other_labels = _P4Words()
    if other_columns is not None:
        other_owners = _p4_owners(other_columns)
        other_labels = _p4_net_input(other_nets)
    cdef _P4Words cells = _p4_input(plan["cell_of"]), copies = _p4_input(plan["_flat_multiplicity"])
    cdef _P4Words resolved = _p4_net_input(frames)
    cdef list pins = []
    cdef P4ProjectionPlan p = _p4_projection_plan(plan, pins)
    cdef vector[int64_t] result
    cdef cppbool valid
    with nogil:
        valid = p4_row_net_frames(p, P4Both(owners.words, other_owners.words), cells.words,
                                  P4Both(labels.words, other_labels.words),
                                  resolved.words, copies.words, result)
    return _p4_output(result, owned) if valid else None


def port_p4_local_net_rings(dict plan, columns, nets, frames, uint64_t budget, bint narrow=False,
                            int64_t scope_cell=-1, int64_t label_stride=0, *, bint owned=False):
    """Project ring columns and their frame-local identities in one native call."""
    cdef _P4RingInputs rings = _p4_ring_inputs(columns)
    cdef _P4Words labels = _p4_net_input(nets), resolved = _P4Words() if frames is None else _p4_net_input(frames)
    cdef _P4Placement p = _P4Placement.__new__(_P4Placement)
    p.load(plan)
    cdef CP4Coord px = rings.x.view(), py = rings.y.view()
    cdef CP4NetRings result
    with nogil:
        result = p4_local_net_rings(p.plan, px, py, rings.sizes.words, rings.owners.words, p.cells.words, p.angles,
            p.magnifications, p.mirrors.words, p.copies.words, labels.words, resolved.words, budget,
            narrow, scope_cell, label_stride, owned)
    cdef _P4Words x32, y32
    if owned and narrow:
        x32, y32 = _P4Words(), _P4Words()
        x32.is_narrow = y32.is_narrow = True
        x32.narrow.swap(result.x32)
        y32.narrow.swap(result.y32)
        return x32, y32, _p4_output(result.sizes, True), _p4_output(result.labels, True)
    return (_p4_output(result.x, owned), _p4_output(result.y, owned),
            _p4_output(result.sizes, owned), _p4_output(result.labels, owned))


include "_port_p4_net_inputs.pxi"


cdef class _P4Raw:
    """Gathered fixed-width labels with their original scalar representation."""

    def __len__(self):
        return self.size

    @property
    def shape(self):
        return (self.size,)

    def __array__(self, dtype=None, copy=None):
        if self.data.empty():
            out = np.empty(self.size, dtype=self.dtype)
        else:
            out = _p5_buffer_view(self, self.data.data(), self.data.size(), 1, b"B").view(self.dtype)
        converted = np.asarray(out, dtype=dtype)
        return converted.copy() if copy else converted

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __setitem__(self, key, value):
        np.asarray(self)[key] = value

    def tolist(self):
        return np.asarray(self).tolist()


cdef object _p4_gather_net(object values, const vector[int64_t]& rows, bint owned):
    """Retain the source dtype and gather once into the final native allocation."""
    if not owned:
        return _p4_take_buffer(values, rows)
    cdef const uint8_t[::1] raw
    cdef uint8_t dummy = 0
    cdef const uint8_t* source = &dummy
    cdef uint8_t* target = &dummy
    cdef int64_t count, itemsize
    cdef _P4Words words
    cdef _P4Raw other
    if type(values) is _P4Words:
        words = values
        count = len(words)
        dtype = words.dtype
        if count:
            source = <const uint8_t*>words.narrow.data() if words.is_narrow else <const uint8_t*>words.words.data()
    elif type(values) is _P4Raw:
        other = values
        count, dtype = other.size, other.dtype
        if not other.data.empty():
            source = other.data.data()
    else:
        arr = np.ascontiguousarray(values)
        raw = arr.view(np.uint8)
        count, dtype = arr.shape[0], arr.dtype
        if raw.shape[0]:
            source = &raw[0]
    itemsize = dtype.itemsize
    if dtype == np.int64 or dtype == np.int32:
        words = _P4Words.__new__(_P4Words)
        words.is_narrow = dtype == np.int32
        if words.is_narrow:
            words.narrow.resize(rows.size())
            if rows.size():
                target = <uint8_t*>words.narrow.data()
        else:
            words.words.resize(rows.size())
            if rows.size():
                target = <uint8_t*>words.words.data()
        result = words
    else:
        other = _P4Raw.__new__(_P4Raw)
        other.dtype, other.size = dtype, rows.size()
        if itemsize and rows.size() > <size_t>np.iinfo(np.intp).max // <size_t>itemsize:
            raise MemoryError("net label column is too large")
        other.data.resize(rows.size() * itemsize)
        if not other.data.empty():
            target = other.data.data()
        result = other
    with nogil:
        p4_gather_bytes(source, count, itemsize, rows, target)
    return result
