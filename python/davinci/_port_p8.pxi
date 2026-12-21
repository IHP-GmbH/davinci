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
"""Native columns used by the public facade."""


def facade_write_probe(int fd, int64_t byte_count, int64_t block_size):
    """Write a bounded deterministic calibration pattern without the interpreter lock."""
    cdef P8ProbeWrite answer
    with nogil:
        answer = p8_write_probe(fd, byte_count, block_size)
    if answer.error:
        import os
        raise OSError(answer.error, os.strerror(answer.error))
    return answer.nanoseconds

cdef class _P8Admission:
    def __dealloc__(self):
        self.pin = CheckedView()
        if self.acquired:
            PyBuffer_Release(&self.external)


cdef P8Column _p8_column(object value, list keep) except *:
    cdef _P8Admission source = _P8Admission.__new__(_P8Admission)
    cdef _PinnedColumn token
    cdef P8Column out
    keep.append(source)
    if isinstance(value, _PinnedColumn):
        token = value
        source.token = token
        source.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        return admitted_column(source.pin)
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.dtype.name not in _P8_TYPES:
        raise TypeError("expected a one-dimensional numeric column")
    PyObject_GetBuffer(arr, &source.external, PyBUF_STRIDES)
    source.acquired = True
    out.data = source.external.buf
    out.size = source.external.shape[0]
    out.stride = source.external.strides[0]
    out.type = _P8_TYPES[arr.dtype.name]
    if not arr.dtype.isnative:
        with nogil:
            source.normalized = native_byte_order(out)
        PyBuffer_Release(&source.external)
        source.acquired = False
        return buffer_column(source.normalized.get()[0])
    return out


cdef class _P8Owner:
    def __getbuffer__(self, Py_buffer* buffer, int flags):
        buffer.buf = self._buffer.get().data()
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

from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from cpython.ref cimport Py_INCREF


cdef object _p8_view(const shared_ptr[P8Buffer]& value, bint native=False, bytes fmt=None):
    if native:
        return pinned_column_v1(None, buffer_span(value))
    cdef _P8Owner owner = _P8Owner.__new__(_P8Owner)
    cdef P8Column column = buffer_column(value.get()[0])
    owner._buffer = value
    owner._shape = column.size
    owner._stride = column.stride
    owner._format = _p8_formats[column.type] if fmt is None else fmt
    return np.asarray(owner)


cdef tuple _p8_views(const vector[shared_ptr[P8Buffer]]& values, bint native=False):
    # Each entry is a result field, independent of the number of rows.
    cdef tuple fields = PyTuple_New(values.size())
    cdef size_t i
    for i in range(values.size()):
        field = _p8_view(values[i], native)
        Py_INCREF(field)
        PyTuple_SET_ITEM(fields, i, field)
    return fields


def port_p8_convert_teams():
    """Return the column copies since load long enough for a thread team (131,072 rows on) -- tests."""
    return p8_convert_team_count()


def facade_column(value, dtype=None, rows=None, *, bint _native=False):
    """Convert or gather a column into C++-owned storage."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef P8Column idx
    cdef bint gather = rows is not None
    if gather:
        idx = _p8_column(rows, keep)
    cdef int t = col.type if dtype is None else _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_convert(col, t, idx, gather)
    return _p8_view(answer, _native)


def facade_cell_box_seed(boxes, variants, *, bint _native=False):
    """Prepare transient cell-box variants without changing the layout registry."""
    cdef list keep = []
    cdef vector[P8Column] bb, vv
    for value in boxes:
        bb.push_back(_p8_column(value, keep))
    for name in ("cell", "angle", "mag", "mirror"):
        vv.push_back(_p8_column(variants[name], keep))
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_cell_seed(bb, vv)
    return _p8_views(answer, _native)


def facade_sequence(int64_t size, dtype="int64", int64_t value=0, bint increment=False, *, bint _native=False):
    """Build a constant or consecutive C++ column."""
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_sequence(size, t, value, increment)
    return _p8_view(answer, _native)


def facade_offsets(sizes, *, bint _native=False):
    """Exclusive scan with the total appended, owned by C++."""
    cdef list keep = []
    cdef P8Column col = _p8_column(sizes, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_offsets(col)
    return _p8_view(answer, _native)


def facade_reduce(value, bint unique=False):
    """Sum an integer column or count its distinct values."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef int64_t answer
    with nogil:
        answer = p8_reduce(col, unique)
    return answer


def facade_fits(value, dtype):
    """Check coordinate width without a NumPy reduction."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef bint answer
    with nogil:
        answer = p8_fits(col, t)
    return answer


def facade_polygon_facts(x, y, sizes, *, bint _native=False):
    """Return orthogonal and repeated-vertex flags as native views."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_facts(xx, yy, ss)
    return _p8_views(answer, _native)


def facade_gather_rings(x, y, sizes, rows, *, bint _native=False):
    """Gather selected ragged rows in one native call."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep), rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_gather(xx, yy, ss, rr)
    return _p8_views(answer, _native)


def facade_local_boxes(x, y, sizes, variant, int64_t count, *, bint _native=False):
    """Reduce polygons into per-variant native bounding boxes."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep), vv = _p8_column(variant, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_boxes(xx, yy, ss, vv, count)
    return _p8_views(answer, _native)


def facade_graph_columns(cell, child, parent, *, bint _native=False):
    """Map variant graph endpoints into cell ids."""
    cdef list keep = []
    cdef P8Column cc = _p8_column(cell, keep), ch = _p8_column(child, keep), pp = _p8_column(parent, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_graph_cols(cc, ch, pp)
    return _p8_views(answer, _native)


def facade_graph_info(child, parent, int64_t count, tops=(), *, bint _native=False):
    """Native tops, cycle members, BFS depths, reach and heights."""
    cdef list keep = []
    cdef P8Column ch = _p8_column(child, keep), pp = _p8_column(parent, keep), tt
    if isinstance(tops, _PinnedColumn):
        tt = _p8_column(tops, keep)
    else:
        tt = _p8_column(np.asarray(tops, dtype=np.int64), keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_graph(ch, pp, count, tt)
    return _p8_views(answer, _native)


def facade_scoped_rows(reachable, cell, variant, *, bint _native=False):
    """Select stored rows in the chosen top's reachable subtree."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(reachable, keep), cc = _p8_column(cell, keep), vv = _p8_column(variant, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_scope(rr, cc, vv)
    return _p8_view(answer, _native)


def facade_matrix_info(angle, mag, mirror, cell, int64_t count, *, bint _native=False):
    """Build orthogonal codes, nonorthogonal indices and cell identities."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(angle, keep), gg = _p8_column(mag, keep), mm = _p8_column(mirror, keep), cc = _p8_column(cell, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_matrix(aa, gg, mm, cc, count)
    return _p8_views(answer, _native)


def facade_checked_rows(rows, int64_t size, *, bint _native=False):
    """Validate an ascending unique row index in C++."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(rows, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_rows(rr, size)
    return _p8_view(answer, _native)


def facade_tops(child, int64_t count, *, bint _native=False):
    """Find unreferenced cells in C++."""
    cdef list keep = []
    cdef P8Column cc = _p8_column(child, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_tops(cc, count)
    return _p8_view(answer, _native)


def facade_name_rows(names, str wanted, *, bint _native=False):
    """Match cell names in C++."""
    cdef vector[string] imported
    cdef const vector[string]* nn = _retained_text(names)
    if nn == NULL:
        imported = encoded_names(names)
        nn = &imported
    cdef string ww = wanted.encode("utf-8")
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_names(nn[0], ww)
    return _p8_view(answer, _native)


def facade_max(value):
    """Maximum integer in a compiled column; -1 for an empty column."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef int64_t answer
    with nogil:
        answer = p8_max(col)
    return answer


def _p8_packed_pair_owner(array):
    """Borrow whole packed rows while the facade still holds them."""
    from davinci.arrays import EdgePairArray

    cdef PairRows owner = None
    if type(array) is PairRows:
        owner = array
    elif type(array) is EdgePairArray and type(array._native_pairs) is PairRows:
        owner = array._native_pairs
    if owner is None or (owner.size and owner._coords.packed_data() == NULL):
        return None
    return owner


def _p8_packed_pair_edges(PairRows owner not None, rows, int side, *, bint gather=False):
    """Split the packed owner before its facade has published mutable columns."""
    from davinci.arrays import EdgeArray

    cdef int dtype = _P8_TYPES[owner.dtype.name]
    cdef list keep = []
    cdef vector[int64_t] positions
    cdef P8Column labels
    cdef const P8Column* index = NULL
    if rows is not None:
        if gather:
            # Keep the reference positions stable through validation and the parallel gather.
            _p1_load(positions, rows)
            labels = _p8_indices(positions.data(), positions.size())
        else:
            labels = _p8_column(rows, keep)
        index = &labels
    cdef _P4EdgeColumns edges = _P4EdgeColumns.__new__(_P4EdgeColumns)
    with nogil:
        edges.buffers = split_packed_pairs(owner._coords, owner.size, dtype, index, side, gather)
    edges.size = edges.buffers[0].get().size
    edges.dtype = owner.dtype
    return EdgeArray._from_native(edges)


def _p8_pair_edge_array(array, rows, int side):
    """Split the facade's aligned columns with their original row labels."""
    from davinci.arrays import EdgeArray

    owner = _p8_packed_pair_owner(array)
    if owner is not None:
        return _p8_packed_pair_edges(owner, rows, side)
    columns = (array.a_x1, array.a_y1, array.a_x2, array.a_y2,
               array.b_x1, array.b_y1, array.b_x2, array.b_y2)
    return EdgeArray(*facade_split_pairs(columns, array.symmetric, rows, side))


def facade_split_pairs(columns, symmetric, rows, int side, *, bint _native=False):
    """Canonical first, second or interleaved pair edges."""
    cdef list keep = []
    cdef vector[P8Column] cols
    for col in columns:
        cols.push_back(_p8_column(col, keep))
    cdef P8Column ss
    if symmetric is None:
        ss = false_column(len(columns[0]))
    else:
        ss = _p8_column(symmetric, keep)
    cdef P8Column rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_split(cols, ss, rr, side)
    return _p8_views(answer, _native)


def facade_transform(x, y, double degrees=0, double mag=1, bint mirror=False, int64_t dx=0, int64_t dy=0, *, bint _native=False):
    """Transform whole coordinate columns, checking the run width."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_transform(xx, yy, degrees, mag, mirror, dx, dy)
    return _p8_views(answer, _native)


def facade_round(value, dtype, bint up, has=None, *, bint _native=False):
    """Round a bound outward and check its coordinate width."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef P8Column valid
    cdef bint masked = has is not None
    if masked:
        valid = _p8_column(has, keep)
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_round(col, t, up, valid, masked)
    return _p8_view(answer, _native)


def facade_box_ring(coords, dtype, *, bint _native=False):
    """Build one clockwise rectangle or an empty native ring stream."""
    cdef vector[int64_t] cc = [] if coords is None else coords
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_box_ring(cc, t)
    return _p8_views(answer, _native)


def facade_equal(first, second):
    """Compare integer columns in C++."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(first, keep), bb = _p8_column(second, keep)
    cdef bint answer
    with nogil:
        answer = p8_equal(aa, bb)
    return answer


cdef bint _p8_string_keys(NumericProps store):
    return store._foreign is None


cdef bint _p8_direct_notes(object props, object rows):
    # Custom accessors and array conversions can run user code. Retain their
    # original ordering and snapshot the columns before invoking them.
    return ((type(props) is NumericProps or type(props) is P2Props)
            and (rows is None or type(rows) is np.ndarray) and _p8_string_keys(props))


def facade_store_notes(props, names, rows=None):
    """Format owned columns in name order, borrowing their UTF-8 and validity vectors."""
    cdef NumericProps store
    cdef vector[size_t] slots
    cdef vector[string] tags
    cdef vector[int] kinds
    cdef P8Column rr
    cdef Py_ssize_t k
    cdef bint subset = rows is not None
    cdef list keep = []
    if type(names) is list and _p8_direct_notes(props, rows) and all(type(name) is str for name in names):
        store = props
        for name in names:
            k = store._slot(name)
            if k < 0:
                break
            slots.push_back(k)
            kinds.push_back(store._store.textual(k))
            if kinds.back():
                if store._store.text[k].size() != <size_t>store.size or not valid_text(store._store.text[k]):
                    break
        else:
            tags = [name.encode("utf-8") for name in names]
            if subset:
                rr = _p8_column(rows, keep)
            # Keep the lock while the formatter reads the mutable store.
            return _p8_views(tagged_store(tags, slots, kinds, store._store.numbers, store._store.text,
                                          store._store.present, store.size, rr, subset))
    columns = [props.column(name) for name in names]
    types = [props.kind(name) for name in names]
    return facade_tagged_notes(names, columns, types, rows)


def facade_tagged_notes(names, columns, kinds, rows=None):
    """Format property values and pack them in native code."""
    cdef list keep = []
    cdef vector[string] nn = [n.encode("utf-8") for n in names]
    cdef vector[P8Column] nums
    cdef vector[vector[string]] strs
    cdef vector[vector[uint8_t]] present
    cdef vector[int] types
    cdef vector[string] text
    cdef vector[uint8_t] valid
    cdef P8Column empty, rr
    cdef Py_ssize_t k, i
    cdef int64_t count = len(columns[0]) if len(columns) else 0
    for k in range(len(names)):
        text.clear()
        valid.clear()
        types.push_back(kinds[k] == "string")
        if types.back():
            nums.push_back(empty)
            for i in range(count):
                value = columns[k][i]
                valid.push_back(value is not None)
                text.push_back(b"" if value is None else value.encode("utf-8"))
        else:
            nums.push_back(_p8_column(columns[k], keep))
        strs.push_back(text)
        present.push_back(valid)
    cdef bint subset = rows is not None
    if subset:
        rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_tagged(nn, nums, strs, present, types, count, rr, subset)
    return _p8_views(answer)


cdef vector[vector[string]] _p8_note_rows(object per_item) except *:
    cdef vector[vector[string]] items
    cdef vector[string] text
    for item in per_item:
        if isinstance(item, str):
            raise TypeError("notes take one SEQUENCE of str per item")
        text.clear()
        for line in item:
            if not isinstance(line, str):
                raise TypeError("every note is a str")
            text.push_back(line.encode("utf-8"))
        items.push_back(text)
    return items


cdef tuple _p8_pack_rows(vector[vector[string]] items, object rows):
    cdef list keep = []
    cdef P8Column rr
    cdef bint subset = rows is not None
    if subset:
        rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_pack_rows(items, rr, subset)
    return _p8_views(answer)


def facade_pack_lists(per_item, rows=None):
    """Marshal external strings, then pack the complete rows in C++."""
    return _p8_pack_rows(_p8_note_rows(per_item), rows)


def facade_sequence_notes(notes, int64_t size, rows, int64_t n_written):
    """Resolve one-row versus per-item note sequences at the compiled boundary."""
    return _facade_admitted_notes(list(notes), size, rows, n_written)


def _facade_admitted_notes(list seq, int64_t size, rows, int64_t n_written):
    """Pack an eagerly admitted, privately owned list of note rows."""
    cdef bint strings = bool(seq)
    for item in seq:
        if not isinstance(item, str):
            strings = False
            break
    if strings:
        if n_written != 1:
            raise ValueError(f"notes give one row's lines, but {n_written} rows are written -- pass one sequence per row")
        return facade_pack_lists([seq])
    if len(seq) == size:
        return facade_pack_lists(seq, rows)
    if rows is not None and len(seq) == n_written:
        return facade_pack_lists(seq)
    raise ValueError(f"notes name {len(seq)} rows, but the layer has {size} and {n_written} are written")


def facade_escape_note(value):
    """Escape a UTF-8 note body with the native tagged-note formatter."""
    cdef string text = value.encode("utf-8"), answer
    with nogil:
        answer = p8_escape_note(text)
    return <bytes>answer


def facade_note_buffer(value, dtype):
    """Normalize an external numeric note column into native unsigned storage."""
    # Already-native matching views keep their owner and avoid a numeric copy.
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 1 and arr.dtype == np.dtype(dtype) and arr.flags.c_contiguous:
        from davinci.arrays.edge import native_column
        return native_column(arr)
    cdef dict types = dict(_P8_TYPES, float16=11, float32=10)
    types[np.dtype(np.longdouble).name] = 12
    if arr.dtype.name not in types:
        raise TypeError("note buffers require real numeric arrays")
    cdef P8Column column
    column.data = <const void*><size_t>arr.ctypes.data
    column.size = arr.size
    column.type = types[arr.dtype.name]
    cdef vector[int64_t] shape = arr.shape, strides = arr.strides
    cdef int64_t width = arr.itemsize
    cdef bint swapped = not arr.dtype.isnative
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_note_buffer(column, t, shape, strides, width, swapped)
    return _p8_view(answer).reshape(arr.shape)


def facade_union_boxes(boxes):
    """Reduce optional integer boxes in one native call."""
    cdef vector[vector[int64_t]] values
    cdef vector[int64_t] empty, answer
    for box in boxes:
        if box is None:
            values.push_back(empty)
        else:
            values.push_back(box)
    with nogil:
        answer = p8_union_boxes(values)
    return tuple(answer) if answer.size() else None


def facade_numpy_take(value, rows, dtype=None):
    """Gather public array indices with their original negative-index semantics."""
    indices = np.asarray(rows, dtype=np.int64)
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep), selected = _p8_column(indices.reshape(-1), keep)
    cdef int kind = col.type if dtype is None else _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_numpy_take(col, selected, kind)
    return _p8_view(answer).reshape(indices.shape)


def facade_invariant(angle, mag, bint ortho=False, bint norot=False, bint unit=False):
    """Reduce placement invariance in native columns."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(angle, keep), mm = _p8_column(mag, keep)
    cdef bint answer
    with nogil:
        answer = p8_invariant(aa, mm, ortho, norot, unit)
    return answer


cdef vector[shared_ptr[P8Buffer]] _point_box_stream(x, y, int64_t left, int64_t bottom, int64_t right, int64_t top):
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_point_boxes(xx, yy, left, bottom, right, top)
    return answer


def facade_point_boxes(x, y, int64_t left, int64_t bottom, int64_t right, int64_t top):
    """Build untidied rectangle columns around whole point columns."""
    return _p8_views(_point_box_stream(x, y, left, bottom, right, top))


def _checked_label_boxes(x, y, int64_t left, int64_t bottom, int64_t right, int64_t top):
    """Validate the grown native stream before the layer supplies its output width."""
    cdef vector[shared_ptr[P8Buffer]] answer = _point_box_stream(x, y, left, bottom, right, top)
    from davinci._hostforms import COORD_BOUND
    from davinci._command_bodies.labels import _label_window_error, _require_window
    cdef int side
    if type(COORD_BOUND) is int and 0 <= COORD_BOUND <= 0x7fffffffffffffff:
        side = first_box_outside(answer, COORD_BOUND)
        if side >= 0:
            _label_window_error(("x0", "x1", "y0", "y1")[side])
        return _p8_views(answer)
    xx, yy, sizes = _p8_views(answer)
    _require_window(x0=xx[::4], x1=xx[1::4], y0=yy[::4], y1=yy[2::4])
    return xx, yy, sizes


def _label_i64(value, bint coordinate=True):
    """Snapshot each placement column before admitting the next one."""
    arr = _coordinate_words(value) if coordinate else np.asarray(value)
    if arr.ndim == 1 and arr.dtype in (np.int32, np.uint32):
        return facade_column(arr, np.int64)
    return arr.astype(np.int64)


def _label_outside(col, bound):
    """Read signed native coordinates in place, including strided box sides."""
    cdef list keep = []
    if (type(col) is np.ndarray and col.ndim == 1 and col.dtype in (np.int32, np.int64)
            and type(bound) is int and 0 <= bound <= 0x7fffffffffffffff):
        return not inside_label_window(_p8_column(col, keep), bound)
    if col.shape[0] and (int(col.max()) > bound or int(col.min()) < -bound):
        return True
    return False


def facade_implicit_edges(x, y, offsets, rows):
    """Resolve implicit boundary rows without tensor computation."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), oo = _p8_column(offsets, keep), rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_implicit(xx, yy, oo, rr)
    return _p8_views(answer)


def facade_points(x, y):
    """Interleave coordinates into a native-backed (n, 2) array."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_zip(xx, yy)
    return _p8_view(answer).reshape((xx.size, 2))


def facade_dense_entries(entries, quarter, mirror, ortho, *, bint _native=False):
    """Restore exact integer quarter-turn entries around skewed coefficients."""
    cdef list keep = []
    cdef vector[P8Column] ee
    for col in entries:
        ee.push_back(_p8_column(col, keep))
    cdef P8Column qq = _p8_column(quarter, keep), mm = _p8_column(mirror, keep), oo = _p8_column(ortho, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_dense(ee, qq, mm, oo)
    return _p8_views(answer, _native)


def facade_store_note_column(props, name, rows=None):
    """Pack a named native column, retaining the public decoder for foreign bytes."""
    cdef NumericProps store
    cdef Py_ssize_t pos
    cdef list keep = []
    cdef P8Column rr
    cdef bint subset = rows is not None
    if _p8_direct_notes(props, rows) and type(name) is str:
        store = props
        pos = store._slot(name)
        if pos >= 0 and store._store.text[pos].size() == <size_t>store.size and valid_text(store._store.text[pos]):
            if subset:
                rr = _p8_column(rows, keep)
            return _p8_views(p8_plain_notes(store._store.text.at(pos), store._store.present.at(pos), rr, subset))
    return facade_note_column(props.column(name), rows)


def facade_note_column(column, rows=None):
    """Pack a user string column after native row selection."""
    cdef vector[string] values
    cdef vector[uint8_t] valid
    for value in column:
        valid.push_back(value is not None)
        values.push_back(b"" if value is None else value.encode("utf-8"))
    cdef list keep = []
    cdef P8Column rr
    cdef bint subset = rows is not None
    if subset:
        rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_plain_notes(values, valid, rr, subset)
    return _p8_views(answer)


cdef extern from "port/report/note_format.hpp" namespace "davinci::port::report":
    void report_note_fields "davinci::port::report::note_format_fields"(
        const string&, vector[string]&, vector[string]&) except +
    vector[vector[double]] report_note_measures "davinci::port::report::note_measures"(
        int, const vector[int]&, const vector[P8Column]&, int64_t, P8Column, bint, int64_t) except +
    vector[shared_ptr[P8Buffer]] report_format_notes "davinci::port::report::format_notes"(
        const string&, const vector[int]&, const vector[size_t]&, const vector[vector[double]]&,
        const vector[vector[string]]&, const vector[vector[uint8_t]]&, int64_t, const vector[vector[double]]&,
        P8Column, bint) except +


# What a notes format may name besides the layer's properties: the written row's
# position, and its geometry measured in microns (shape: the measure's kind code).
_NOTE_MEASURES = {"left": 0, "bottom": 1, "right": 2, "top": 3, "area": 4, "length": 5, "distance": 6}
_NOTE_GEOMETRY = {"polygon": ("left", "bottom", "right", "top", "area"),
                  "edge": ("left", "bottom", "right", "top", "length"),
                  "edge_pair": ("left", "bottom", "right", "top", "distance")}
_NOTE_SHAPES = {"polygon": 0, "edge": 1, "edge_pair": 2}
_NOTE_PAIR_COLUMNS = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


def facade_note_format_fields(str spec):
    """Parse a notes format in C++: each placeholder's name and text, in order."""
    cdef string text = spec.encode("utf-8")
    cdef vector[string] names, texts
    report_note_fields(text, names, texts)
    return ([name.decode("utf-8") for name in names], [part.decode("utf-8") for part in texts])


def _note_geometry(layer, str kind):
    """The layer's row geometry columns for the note measures (one export each)."""
    if kind == "polygon":
        return (layer.x, layer.y, layer.starts, layer.sizes)
    if kind == "edge":
        edges = layer.edge_array
        return (edges.x1, edges.y1, edges.x2, edges.y2)
    pairs = layer.edge_pair_array
    return tuple(getattr(pairs, name) for name in _NOTE_PAIR_COLUMNS)


def facade_format_notes(layer, str spec, rows, int64_t dbu):
    """Fill a notes format per written row in C++.

    Each placeholder's name is resolved in order: a property of the layer, else
    ``row``, else a measure of the layer's kind; an unknown name raises ValueError and
    a conversion that does not fit the value's kind raises TypeError, both naming the
    placeholder, before any row is read.
    """
    names, texts = facade_note_format_fields(spec)
    lay_type = layer.lay_type
    cdef str kind = lay_type[:-4] if lay_type.endswith("_ref") else lay_type
    props = getattr(layer, "_props", None)
    cdef NumericProps store = None
    if props is not None:
        store = props if isinstance(props, NumericProps) else facade_props(props)
    cdef tuple measurable = _NOTE_GEOMETRY.get(kind, ())
    cdef vector[int] sources, measures
    cdef vector[size_t] slots
    cdef dict measured_at = {}
    cdef Py_ssize_t slot
    cdef int source
    for name, text in zip(names, texts):
        slot = store._slot(name) if store is not None else -1
        if slot >= 0:
            source, at = (1 if store._store.textual(slot) else 0), slot
        elif name == "row":
            source, at = 3, 0
        elif name in measurable:
            if name not in measured_at:
                measured_at[name] = measures.size()
                measures.push_back(_NOTE_MEASURES[name])
            source, at = 2, measured_at[name]
        else:
            raise ValueError(f"notes_format: {text} names {name!r}, which is neither a property of the layer "
                             f"nor one of {', '.join(('row',) + measurable)}")
        if (source == 1) != (text[-1] == "s"):
            raise TypeError(f"notes_format: {text}: {name!r} is "
                            + ("text; write it with s" if source == 1
                               else "a number; write it with d, i, f, F, e, E, g or G"))
        sources.push_back(source)
        slots.push_back(at)
    cdef list keep = []
    cdef P8Column rr
    cdef bint subset = rows is not None
    if subset:
        rr = _p8_column(rows, keep)
    cdef int64_t size = layer.size
    cdef vector[P8Column] geometry
    cdef vector[vector[double]] measured
    if measures.size():
        for column in _note_geometry(layer, kind):
            geometry.push_back(_p8_column(column, keep))
        measured = report_note_measures(_NOTE_SHAPES[kind], measures, geometry, size, rr, subset, dbu)
    cdef string encoded = spec.encode("utf-8")
    cdef vector[vector[double]] no_numbers
    cdef vector[vector[string]] no_text
    cdef vector[vector[uint8_t]] no_present
    # The store stays locked while the formatter reads it, as the tagged notes do.
    if store is None:
        return _p8_views(report_format_notes(encoded, sources, slots, no_numbers, no_text, no_present, size,
                                             measured, rr, subset))
    return _p8_views(report_format_notes(encoded, sources, slots, store._store.numbers, store._store.text,
                                         store._store.present, size, measured, rr, subset))


def facade_check_labels(strings, want, glob):
    """Evaluate observable label checks before the unsupported-command refusal."""
    import fnmatch
    import operator

    if want is None:
        len(strings)
    elif glob:
        for value in strings:
            bool(fnmatch.fnmatchcase(value, want))
    else:
        for value in strings:
            if type(want) is not str or type(value) is not str:
                bool(operator.eq(value, want))


def facade_strings(values, rows):
    """Select UTF-8 strings in C++ and decode the interface result."""
    cdef vector[string] text = [v.encode("utf-8") for v in values]
    cdef list keep = []
    cdef P8Column rr = _p8_column(rows, keep)
    cdef vector[string] answer
    with nogil:
        answer = p8_strings(text, rr)
    return [answer[i].decode("utf-8") for i in range(answer.size())]


def facade_reverse_rings(x, y, sizes):
    """Reverse each ragged row exactly, including zero-area transformed rows."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_reverse(xx, yy, ss)
    return _p8_views(answer)


def facade_area_weights(plan):
    """Fold symbolic placement magnifications into native per-cell weights."""
    cdef list keep = []
    cdef vector[P8Column] cols
    for name in ("level", "ct_mag", "s_parent", "s_ref_cell", "s_ref_ct",
                 "a_parent", "a_ref_cell", "a_ref_ct", "a_cols", "a_rows"):
        cols.push_back(_p8_column(plan[name], keep))
    cdef int64_t n = plan["n_cells"], top = plan["top"]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_area_weights(cols, n, top)
    return _p8_view(answer)


def facade_props(props, rows=None):
    """Copy or gather numeric and nullable string properties in C++."""
    if props is None:
        return None
    cdef NumericProps source
    cdef Py_ssize_t previous
    cdef size_t slot
    cdef bint textual
    if isinstance(props, NumericProps):
        source = props
    else:
        # Import the external carrier once. Numeric values enter as read-only
        # columns; string encoding is argument marshaling, with no row algebra.
        source = NumericProps(props.size)
        for name in props.names():
            previous = source._slot(name)
            textual = props.kind(name) == "string"
            # A repeated name keeps its string tag after a numeric declaration.
            slot = source._allocate_slot(name, textual or (previous >= 0 and source._store.textual(previous)))
            if textual:
                import_property_words(props.column(name), source.size,
                                      source._store.text[slot], source._store.present[slot])
            else:
                source._store.numbers[slot].resize(source.size)
                column = props.column(name)
                _p8_copy_numbers(column, source._store.numbers[slot])
        if rows is None:
            return source
    if rows is None:
        return source.copy()
    cdef list keep = []
    cdef P8Column idx = _p8_column(rows, keep)
    return _p8_gather_properties(source, idx, True)


cdef P8Column _p8_indices(const int64_t* data, size_t count) noexcept:
    cdef P8Column col
    col.data = data
    col.size = count
    col.stride = sizeof(int64_t)
    col.type = 4
    return col


cdef NumericProps _p8_gather_properties(NumericProps source, P8Column idx, bint exact):
    return source._gather(idx, exact)


cdef void _p8_copy_numbers(object values, vector[double]& out) except *:
    cdef list keep = []
    cdef P8Column column = _p8_column(values, keep)
    with nogil:
        import_numbers(column, out)


cdef string _p8_integer(object value) except *:
    # Hex encoding has no decimal digit limit and accepts integer subclasses.
    return format(int(value), "x").encode("ascii")


cdef vector[string] _p8_integers(object values) except *:
    cdef list keep
    cdef P8Column column
    cdef vector[string] result
    if (isinstance(values, _PinnedColumn) or
            (type(values) is np.ndarray and values.ndim == 1 and values.dtype.name in _P8_TYPES)):
        keep = []
        column = _p8_column(values, keep)
        with nogil:
            result = calibration_integers(column)
    else:
        for value in values:
            result.push_back(_p8_integer(value))
    return move(result)


cdef class _P8FormatRecord:
    def export(self):
        """Return independently mutable diagnostics from the native timing record."""
        samples = {}
        medians = {}
        cdef size_t at
        for at in range(self.measured.widths.size()):
            width = self.measured.widths[at]
            samples[width] = self.measured.samples[at]
            medians[width] = self.measured.medians[at]
        return {"items": self.items, "bytes": self.measured.bytes,
                "median_ns": medians, "samples_ns": samples}


def facade_calibration_widths(cap):
    """Build the complete candidate-width column in native storage."""
    cdef string limit = _p8_integer(cap)
    cdef vector[string] answer
    with nogil:
        answer = p8_calibration_widths(limit)
    return tuple(int(value, 16) for value in answer)


def facade_calibration_orders(widths):
    """Wrap the native balanced schedule using the caller's argument objects."""
    cdef size_t count = len(widths)
    cdef vector[vector[size_t]] orders
    with nogil:
        orders = p8_calibration_orders(count)
    reverse = tuple(widths[at] for at in orders[1])
    return widths, reverse, reverse, widths


def facade_calibration_median(values):
    """Reduce one integer sample column without narrowing Python integers."""
    cdef vector[string] column = _p8_integers(values)
    cdef string answer
    with nogil:
        answer = p8_calibration_median(column)
    return int(answer, 16)


def facade_calibration_select(formatted, storage, tolerance):
    """Select the smallest qualifying width using exact native integer policy."""
    cdef _P8FormatRecord record = None
    cdef vector[string] widths, times
    if isinstance(formatted, _P8FormatRecord):
        record = formatted
    else:
        medians = formatted["median_ns"]
        widths = _p8_integers(medians)
        times = _p8_integers(medians.values())
    cdef bint durable = bool(storage.get("ok"))
    cdef string byte_count
    if record is None:
        byte_count = _p8_integer(formatted["bytes"] if durable else 0)
    cdef string rate = _p8_integer(storage["durable_bytes_s"] if durable else 1)
    cdef string percent = _p8_integer(tolerance)
    cdef string answer
    if record is not None:
        with nogil:
            answer = select_measurements(record.measured, durable, rate, percent)
    else:
        with nogil:
            answer = p8_calibration_select(widths, times, byte_count, durable, rate, percent)
    if answer.empty():
        return min(())
    return int(answer, 16)


cdef int _p8_format_probe(void* context, int64_t width, int64_t items,
                         int64_t* elapsed, uint64_t* byte_count) noexcept with gil:
    try:
        probe, errors = <object>context
        result = probe(width, items)
        elapsed[0] = int(result[0])
        byte_count[0] = int(result[1])
        return 0
    except BaseException as error:
        (<object>context)[1].append(error)
        return -1


def facade_calibration_measure(widths, int64_t items, probe, *, bint _native=False):
    """Run balanced measurements and retain native diagnostics until export."""
    cdef vector[int64_t] candidates
    cdef P8Column column
    cdef list keep
    if isinstance(widths, _PinnedColumn):
        keep = []
        column = _p8_column(widths, keep)
        with nogil:
            candidates = calibration_candidates(column)
    else:
        candidates = widths
    cdef _P8FormatRecord record = _P8FormatRecord.__new__(_P8FormatRecord)
    record.items = items
    cdef object context = (probe, [])
    cdef void* address = <void*>context
    with nogil:
        record.measured = p8_calibration_measure(candidates, items, _p8_format_probe, address)
    if not record.measured.ok:
        raise context[1][0]
    return record if _native else record.export()


def facade_calibration_availability(counts):
    """Reduce the CPU metadata supplied by the filesystem interface."""
    cdef vector[string] values = _p8_integers(counts)
    cdef string answer
    with nogil:
        answer = p8_calibration_availability(values)
    return int(answer, 16)


def facade_calibration_cap(available, threads, runtime):
    """Bound the requested formatter width by process and runtime availability."""
    cdef string a = _p8_integer(available)
    cdef string t = _p8_integer(threads)
    cdef string r = _p8_integer(runtime)
    cdef string answer
    with nogil:
        answer = p8_calibration_cap(a, t, r)
    return int(answer, 16)


def facade_calibration_required(byte_count, reserve):
    """Compute the exact free-space requirement without narrowing integers."""
    cdef string b = _p8_integer(byte_count)
    cdef string r = _p8_integer(reserve)
    cdef string answer
    with nogil:
        answer = p8_calibration_required(b, r)
    return int(answer, 16)


def facade_calibration_rate(byte_count, write_ns, sync_ns):
    """Compute the durable byte rate with exact integer division."""
    cdef string b = _p8_integer(byte_count)
    cdef string w = _p8_integer(write_ns)
    cdef string s = _p8_integer(sync_ns)
    cdef string answer
    with nogil:
        answer = p8_calibration_rate(b, w, s)
    return int(answer, 16)


def facade_length_dbu(str value, str dbu):
    """Parse decimal/fraction distances and round exactly in compiled code."""
    cdef string text = value.encode("utf-8"), scale = dbu.encode("utf-8"), answer
    try:
        with nogil:
            answer = p8_length_dbu(text, scale)
    except ValueError as exc:
        if str(exc).startswith("Fraction("):
            raise ZeroDivisionError(str(exc)) from exc
        raise ValueError(f"Invalid literal for Fraction: {value!r}") from exc
    return answer.decode("ascii")


def facade_attributed_rows(sizes, variants, int64_t top, *, bint _native=False):
    """Build host row counts and attribution in one compiled call."""
    cdef list keep = []
    cdef P8Column ss = _p8_column(sizes, keep), vv
    cdef bint generated = variants is None
    if not generated:
        vv = _p8_column(variants, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_attributed_rows(ss, vv, top, generated)
    return _p8_views(answer, _native)


def facade_generated_rows(x, y, sizes, ident, frames, int threads, *, bint _native=False):
    """Tidy and attribute a generated ring stream in one compiled call."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef P8Column ss = _p8_column(sizes, keep), ii = _p8_column(ident, keep)
    cdef P8Column ff = _p8_column(frames, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_generated_rows(xx, yy, ss, ii, ff, threads)
    return _p8_views(answer, _native)


from cython.operator cimport preincrement


def facade_expression_truth(value, int64_t size, *, bint _native=False):
    """Evaluate a truth column and retain its native storage across commands."""
    cdef CP4Column column = _p8_expression_value(value)
    cdef TypedSpan result
    with nogil:
        result = expression_truth_span(column, size)
    cdef _PinnedColumn token = pinned_column_v1(None, result)
    return token if _native else token.export()


cdef void _p8_numeric_argument(object values, CP4Column& out) except *:
    cdef list keep = []
    cdef P8Column source = _p8_column(values, keep)
    with nogil:
        out = expression_numbers(source)


cdef void _p8_vm_argument(object value, CP4Column& out) except *:
    # The VM admits scalars directly. Foreign arrays are consulted here after
    # their first conversion has selected expression kind and mixed-object mode.
    if value is None or isinstance(value, (str, int, float, np.number)):
        out = _p4_vm_value(value)
        return
    data = np.asarray(value)
    if data.ndim == 0:
        _p8_vm_argument(data.item(), out)
        return
    if data.dtype.kind not in "biuf":
        out = import_expression_objects(data, len(data), False, data.ndim == 1 and data.dtype == object)
        return
    if data.ndim == 1 and data.dtype.name in _P8_TYPES:
        _p8_numeric_argument(data, out)
        return
    # NumPy owns conversion of external floating widths and the typed-buffer
    # diagnostic for a multidimensional argument.
    cdef const double[::1] converted = np.require(data, dtype=np.float64, requirements=["C", "A"])
    if converted.shape[0]:
        out.numbers.assign(&converted[0], &converted[0] + converted.shape[0])


cdef CP4Column _p8_expression_value(object value):
    cdef CP4Column out
    if isinstance(value, _PinnedColumn):
        _p8_numeric_argument(value, out)
    else:
        values = np.asarray(value)
        if values.ndim == 1 and values.dtype == object:
            out = import_expression_objects(values, len(values), True, True)
        else:
            _p8_vm_argument(value, out)
        p8_expression_kind(out, values.ndim == 0, isinstance(value, str), values.dtype.kind == "b")
    return move(out)


cdef object _p8_expression_output(const CP4Column& value):
    cdef size_t count = value.size()
    cdef bint scalar = count == 1 and p8_expression_scalar(value)
    cdef bint boolean = p8_expression_boolean(value)
    cdef object out
    cdef uint8_t[::1] bytes_view
    if scalar:
        out = expression_text_item(value, 0) if value.text else value.numbers[0]
        return np.asarray(out, dtype=np.bool_) if boolean else out
    if value.text:
        out = np.empty(count, dtype=object)
        export_expression_text(value, out)
        return np.asarray(out, dtype=np.bool_) if boolean else out
    if boolean:
        out = np.empty(count, dtype=np.bool_)
        if count:
            bytes_view = out.view(np.uint8)
            with nogil:
                export_expression_bools(value, &bytes_view[0])
        return out
    return _copy_double(value.numbers)


cdef int _p8_expression_input(CP4Program& program, object name, object value) except -1:
    cdef CP4Column column = _p8_expression_value(value)
    cdef string key = name.encode("utf-8")
    with nogil:
        return bind_expression_input(program, key, column)


cdef extern from "port/p8/expression_inputs.hpp" namespace "davinci::port::p8":
    cdef cppclass P8ExpressionInputs "davinci::port::p8::ExpressionInputs":
        map[string, CP4Column] variables, scalars, shape
        map[string, map[string, CP4Column]] keyed
    cppbool p8_bind_name "davinci::port::p8::bind_name"(
        CP4Program&, const P8ExpressionInputs&, const string&) except +
    cppbool p8_bind_keyed "davinci::port::p8::bind_keyed"(
        CP4Program&, const P8ExpressionInputs&, const string&, const string&, const string&, int&) except +
    cppbool p8_bind_shape "davinci::port::p8::bind_shape"(
        CP4Program&, const P8ExpressionInputs&, const string&, const string&, int&) except +


cdef class _P8Inputs:
    """A context's values as native columns, admitted once before its program binds."""
    cdef P8ExpressionInputs native
    # Names only, for the refusals' "have [...]" lists: secondary names per function, measure names.
    cdef dict keyed_names
    cdef tuple shape_names
    # The engine's own stores: the row properties and the layer's measures (each measured when named).
    cdef object props, measures


cdef string _p8_secondary_key(object key):
    # The secondary names a call can spell: text, or None for any other argument.
    return b"n" if key is None else b"s" + (<str>key).encode("utf-8", "surrogatepass")


cdef void _p8_admit_table(object table, map[string, CP4Column]* out, str where, bint secondary) except *:
    # Each entry a node can name is converted once, in the table's order; text names only (and
    # None for a secondary, the one other key a call spells).
    from davinci.expressions import Deferred
    cdef CP4Column column
    cdef string key_bytes
    for key, value in table.items():
        if not isinstance(key, str) and not (secondary and key is None):
            continue
        if isinstance(value, Deferred):
            raise TypeError(f"an expression context holds values, not computations: {where}[{key!r}]")
        column = _p8_expression_value(value)
        key_bytes = _p8_secondary_key(key) if secondary else (<str>key).encode("utf-8", "surrogatepass")
        out[0][key_bytes] = column


cdef _P8Inputs _p8_admit(object context):
    # Every value a program may name becomes a native column here, before binding starts.
    from davinci.evaluate import _Shape
    cdef _P8Inputs inputs = _P8Inputs.__new__(_P8Inputs)
    cdef string function
    props, shape = context.props, context.shape
    if props is not None and type(props) is not NumericProps and type(props) is not P2Props:
        raise TypeError(f"an expression reads a layer's own properties, got {type(props).__name__}")
    if type(shape) is not _Shape and type(shape) is not dict:
        raise TypeError(f"an expression measures a layer's own shapes, got {type(shape).__name__}")
    _p8_admit_table(context.variables, &inputs.native.variables, "variables", False)
    _p8_admit_table(context.scalars, &inputs.native.scalars, "scalars", False)
    inputs.keyed_names = {}
    for name, table in context.keyed.items():
        if isinstance(name, str):
            function = (<str>name).encode("utf-8", "surrogatepass")
            _p8_admit_table(table, &inputs.native.keyed[function], f"keyed[{name!r}]", True)
            inputs.keyed_names[name] = tuple(table)
    inputs.props = props
    if type(shape) is _Shape:
        inputs.measures = shape._columns
        inputs.shape_names = _Shape.KEYS
    else:
        _p8_admit_table(shape, &inputs.native.shape, "shape", False)
        inputs.shape_names = tuple(shape)
    return inputs


cdef int _p8_shape_input(CP4Program& program, object node, _P8Inputs inputs) except -1:
    # A dotted access names one of the layer's measures: shape.<measure>.
    from davinci import expressions as ex
    cdef string name = ("@shape:" + ex._spell(node)).encode("utf-8")
    cdef int added = -1
    path = ex._path(node)
    if path is None or path[0] != "shape":
        raise ex.ExpressionError(f"{ex._spell(node)} is not something this expression language provides")
    key = ".".join(path[1:])
    if key in inputs.shape_names:
        if inputs.measures is not None:
            return _p8_expression_input(program, "@shape:" + ex._spell(node), inputs.measures.column(key))
        if p8_bind_shape(program, inputs.native, key.encode("utf-8", "surrogatepass"), name, added):
            return added
    have = ["shape." + k for k in sorted(inputs.shape_names)]
    raise ex.ExpressionError(f"shape.{key} is not a measurement this engine provides -- have {have}")


cdef int _p8_keyed_input(CP4Program& program, object node, _P8Inputs inputs) except -1:
    # area(m) / perimeter(m): one admitted measure of the named secondary layer.
    from davinci import expressions as ex
    cdef string name = ("@keyed:" + repr(node)).encode("utf-8")
    cdef int added = -1
    argument = node[2][0]
    key = argument[1] if argument[0] in ("name", "str") else None
    names = inputs.keyed_names[node[1]]
    if key in names and p8_bind_keyed(program, inputs.native, (<str>node[1]).encode("utf-8", "surrogatepass"),
                                      _p8_secondary_key(key), name, added):
        return added
    raise ex.ExpressionError(f"{node[1]}({key!r}): no secondary layer was given that name -- have {sorted(names)}")


cdef int _p8_expression_node(CP4Program& program, object node, object ctx, set local_names) except -1:
    # ctx holds the context's admitted inputs: binding reads native columns and the tree only.
    from davinci import expressions as ex
    cdef _P8Inputs inputs = <_P8Inputs?>ctx
    cdef vector[int] children
    cdef CP4Column column
    cdef string kind = node[0].encode("utf-8"), name = b"", op = b""
    tag = node[0]
    if tag in ("num", "str"):
        column = _p8_expression_value(node[1])
        kind = b"const"
    elif tag == "attr":
        return _p8_shape_input(program, node, inputs)
    elif tag == "name":
        name = node[1].encode("utf-8")
        if node[1] not in local_names and not p8_bind_name(program, inputs.native, name) and node[1] != "skip":
            if _p4_owned_property(inputs.props, node[1], column, True):
                program.input(name, column)
                column = CP4Column()
            elif inputs.props is not None:
                value = inputs.props.column(node[1])
                if value is not None:
                    program.input(name, _p8_expression_value(value))
    elif tag == "call":
        if node[1] in ("value", "put", "skip"):
            if node[1] == "value":
                if len(node[2]) != 1:
                    raise ValueError("value(name) takes exactly one name")
                key = ex._literal(node[2][0], "value")
                if _p4_owned_property(inputs.props, key, column, True):
                    name = ("@property:" + key).encode("utf-8")
                    program.input(name, column)
                    return program.add(b"input", b"", name, children, CP4Column())
                value = None if inputs.props is None else inputs.props.column(key)
                if value is None:
                    column.number(float("nan"))
                    return program.add(b"missing", b"", b"", children, column)
                return _p8_expression_input(program, "@property:" + key, value)
            if node[1] == "put":
                if len(node[2]) != 2:
                    raise ValueError("put(name, value) takes a name and a value")
                name = ex._literal(node[2][0], "put").encode("utf-8")
                children.push_back(_p8_expression_node(program, node[2][1], ctx, local_names))
            else:
                if len(node[2]) > 1:
                    raise ValueError("skip takes one argument at most")
                if node[2]:
                    children.push_back(_p8_expression_node(program, node[2][0], ctx, local_names))
            kind = node[1].encode("utf-8")
        elif node[1] in inputs.keyed_names:
            if len(node[2]) != 1:
                raise ValueError(f"{node[1]}(symbol) takes exactly one symbol")
            return _p8_keyed_input(program, node, inputs)
        else:
            raise ValueError(f"{node[1]}() is not part of the expression language this engine implements")
    elif tag == "seq":
        for child in node[1]:
            children.push_back(_p8_expression_node(program, child, ctx, local_names))
    elif tag == "var":
        children.push_back(_p8_expression_node(program, node[2], ctx, local_names))
        name = node[1].encode("utf-8")
        local_names.add(node[1])
    else:
        if tag in ("bin", "un"):
            op = node[1].encode("utf-8")
            args = node[2:]
        else:
            args = node[1:]
        for child in args:
            children.push_back(_p8_expression_node(program, child, ctx, local_names))
    return program.add(kind, op, name, children, column)


def facade_expression_program(tree, context):
    """Admit the context's values as native columns once, then bind and execute the program in C++."""
    from davinci import expressions as ex
    if type(context) is not ex.Context:
        raise TypeError(f"an expression runs in a davinci.expressions.Context, got {type(context).__name__}")
    cdef CP4Program program = CP4Program(context.size)
    cdef object key, value
    cdef CP4Column local_value
    for key, value in context.locals.items():
        if isinstance(value, ex.Deferred):
            raise TypeError(f"an expression context holds values, not computations: locals[{key!r}]")
        local_value = _p8_expression_value(value)
        program.local(key.encode("utf-8"), local_value)
    cdef const uint8_t[::1] previous = np.ascontiguousarray(context.skipped, dtype=np.uint8)
    if previous.shape[0] != context.size or <size_t>previous.shape[0] != program.skipped.size():
        raise ValueError("expression column has the wrong row count")
    if previous.shape[0]:
        memcpy(program.skipped.data(), &previous[0], previous.shape[0])
    cdef _P8Inputs inputs = _p8_admit(context)
    cdef int root = _p8_expression_node(program, tree, inputs, set())
    cdef CP4Column result
    cdef map[string, CP4Column].iterator entry
    try:
        with nogil:
            result = program.run(root)
    finally:
        entry = program.written.begin()
        while entry != program.written.end():
            context.written[deref(entry).first.decode("utf-8")] = _p8_expression_output(deref(entry).second)
            preincrement(entry)
        entry = program.locals.begin()
        while entry != program.locals.end():
            context.locals[deref(entry).first.decode("utf-8")] = _p8_expression_output(deref(entry).second)
            preincrement(entry)
        context.skipped = _copy8(program.skipped).view(np.bool_)
    return _p8_expression_output(result)


cdef vector[P8Column] _p8_arrays(dict plan, list keep):
    cdef vector[P8Column] out
    for name in ("a_cols", "a_rows", "a_x", "a_y", "a_csx", "a_csy", "a_rsx", "a_rsy"):
        out.push_back(_p8_column(plan[name], keep))
    return out


def facade_selection_rows(rows):
    """Normalize native row answers, accepting duplicate and unordered positions."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = p8_selection(rr)
    return _p8_view(out[0]), bool(out[1].get().integer(0))


def facade_array_members(dict plan):
    """Expand array members in column/row order, preserving int64 wrap arithmetic."""
    cdef list keep = []
    cdef vector[P8Column] arrays = _p8_arrays(plan, keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = p8_members(arrays)
    return _p8_views(out)


def facade_bent_placements(dict plan, single_ids, array_ids, *, bint _native=False):
    """Prepare cluster placements with the lowest parent and stable instance/member order."""
    cdef list keep = []
    cdef vector[P8Column] variants, singles, arrays
    for name in ("cell_of", "ct_angle", "ct_mag", "ct_mirror"):
        variants.push_back(_p8_column(plan[name], keep))
    for value in (plan["s_parent_ct"], plan["s_ref_ct"], single_ids, plan["s_dx"], plan["s_dy"]):
        singles.push_back(_p8_column(value, keep))
    arrays = _p8_arrays(plan, keep)
    for value in (plan["a_parent_ct"], plan["a_ref_ct"], array_ids):
        arrays.push_back(_p8_column(value, keep))
    cdef int64_t cells = plan["n_cells"]
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = p8_bent(variants, singles, arrays, cells)
    result = _p8_views(out, _native)
    return result[:7], result[7]


def facade_edge_windows(edges):
    """Bounding windows of endpoint rows, without widening geometry elsewhere."""
    cdef list keep = []
    cdef P8Column ee = _p8_column(np.asarray(edges, dtype=np.int64).reshape(-1), keep)
    cdef shared_ptr[P8Buffer] out
    with nogil:
        out = p8_edge_windows(ee)
    return _p8_view(out).reshape(-1, 4)


def facade_split_masks(sloped, near):
    """Prepare split masks and diagnostic counts in one native pass."""
    cdef list keep = []
    cdef P8Column ss = _p8_column(sloped, keep), nn = _p8_column(near, keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = p8_split_masks(ss, nn)
    return _p8_views(out)


def facade_split_combine(swept, shared, merged):
    """Combine exact int64 component totals with the original wrap semantics."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(swept, keep), bb = _p8_column(shared, keep), cc = _p8_column(merged, keep)
    cdef shared_ptr[P8Buffer] out
    with nogil:
        out = p8_split_combine(aa, bb, cc)
    return _p8_view(out)


def facade_wanted_rows(nets, wanted):
    """Stable positions of rings whose net verdict is nonzero."""
    cdef list keep = []
    cdef P8Column nn = _p8_column(nets, keep), ww = _p8_column(wanted, keep)
    cdef shared_ptr[P8Buffer] out
    with nogil:
        out = p8_wanted_rows(nn, ww)
    return _p8_view(out)


def facade_prepare_queries(rows, boxes, own):
    """Build stable query CSR and its inverse permutation, checking containment."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(rows, keep)
    cdef P8Column bb = _p8_column(np.asarray(boxes, dtype=np.int64).reshape(-1), keep)
    cdef P8Column oo = _p8_column(np.asarray(own, dtype=np.int64).reshape(-1), keep)
    cdef vector[shared_ptr[P8Buffer]] out
    with nogil:
        out = p8_queries(rr, bb, oo)
    return _p8_views(out)


def facade_placed_points(offsets, points, copies):
    """Exact probe point counts weighted by placement multiplicity, as a Python integer."""
    cdef list keep = []
    cdef P8Column oo = _p8_column(offsets, keep), pp = _p8_column(points, keep), cc = _p8_column(copies, keep)
    cdef string out
    with nogil:
        out = p8_placed_points(oo, pp, cc)
    return int(out)
