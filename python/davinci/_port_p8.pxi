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

cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8" nogil:
    cdef cppclass P8Column "davinci::port::p8::Column":
        const void* data
        int64_t size
        int64_t stride
        int type
        int64_t integer(int64_t) except +
    cdef cppclass P8Buffer "davinci::port::p8::Buffer":
        int64_t size
        int type
        int64_t integer(int64_t) except +
        void* data()
    shared_ptr[P8Buffer] p8_convert "davinci::port::p8::convert"(P8Column, int, P8Column, bint) except +
    int64_t p8_convert_team_count "davinci::port::p8::convert_teams"()
    shared_ptr[P8Buffer] p8_sequence "davinci::port::p8::sequence"(int64_t, int, int64_t, bint) except +
    shared_ptr[P8Buffer] p8_offsets "davinci::port::p8::offsets"(P8Column) except +
    int64_t p8_reduce "davinci::port::p8::reduction"(P8Column, bint) except +
    bint p8_fits "davinci::port::p8::fits"(P8Column, int) except +
    vector[shared_ptr[P8Buffer]] p8_facts "davinci::port::p8::polygon_facts"(P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_gather "davinci::port::p8::gather_rings"(P8Column, P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_boxes "davinci::port::p8::local_boxes"(P8Column, P8Column, P8Column, P8Column, int64_t) except +
    vector[shared_ptr[P8Buffer]] p8_graph_cols "davinci::port::p8::graph_columns"(P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_graph "davinci::port::p8::graph_info"(P8Column, P8Column, int64_t, P8Column) except +
    shared_ptr[P8Buffer] p8_scope "davinci::port::p8::scoped_rows"(P8Column, P8Column, P8Column) except +

    vector[shared_ptr[P8Buffer]] p8_matrix "davinci::port::p8::matrix_info"(P8Column, P8Column, P8Column, P8Column, int64_t) except +
    shared_ptr[P8Buffer] p8_rows "davinci::port::p8::checked_rows"(P8Column, int64_t) except +
    shared_ptr[P8Buffer] p8_tops "davinci::port::p8::top_rows"(P8Column, int64_t) except +

    int64_t p8_max "davinci::port::p8::maximum"(P8Column) except +
    shared_ptr[P8Buffer] p8_names "davinci::port::p8::name_rows"(const vector[string]&, const string&) except +
    vector[shared_ptr[P8Buffer]] p8_split "davinci::port::p8::split_pairs"(const vector[P8Column]&, P8Column, P8Column, int) except +
    vector[shared_ptr[P8Buffer]] p8_transform "davinci::port::p8::transform_points"(P8Column, P8Column, double, double, bint, int64_t, int64_t) except +
    shared_ptr[P8Buffer] p8_round "davinci::port::p8::rounded_column"(P8Column, int, bint, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] p8_box_ring "davinci::port::p8::box_ring"(const vector[int64_t]&, int) except +
    bint p8_equal "davinci::port::p8::equal_columns"(P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_numpy_take "davinci::port::p8::numpy_take"(P8Column, P8Column, int) except +
    bint p8_invariant "davinci::port::p8::invariant"(P8Column, P8Column, bint, bint, bint) except +
    vector[shared_ptr[P8Buffer]] p8_point_boxes "davinci::port::p8::point_boxes"(P8Column, P8Column, int64_t, int64_t, int64_t, int64_t) except +
    shared_ptr[P8Buffer] p8_missing "davinci::port::p8::missing_column"(int64_t) except +
    vector[shared_ptr[P8Buffer]] p8_implicit "davinci::port::p8::implicit_edges"(P8Column, P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_zip "davinci::port::p8::zip_points"(P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_dense "davinci::port::p8::dense_entries"(const vector[P8Column]&, P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_csr "davinci::port::p8::graph_csr"(P8Column, P8Column, int64_t) except +
    vector[shared_ptr[P8Buffer]] p8_reverse "davinci::port::p8::reverse_rings"(P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_area_weights "davinci::port::p8::area_weights"(const vector[P8Column]&, int64_t, int64_t) except +
    shared_ptr[P8Buffer] p8_order "davinci::port::p8::stable_order"(P8Column) except +
    vector[int64_t] p8_union_boxes "davinci::port::p8::union_boxes"(const vector[vector[int64_t]]&) except +
    vector[shared_ptr[P8Buffer]] p8_cell_seed "davinci::port::p8::cell_box_seed"(const vector[P8Column]&, const vector[P8Column]&) except +
    cdef cppclass P8ProbeWrite "davinci::port::p8::ProbeWrite":
        int64_t nanoseconds
        int error
    P8ProbeWrite p8_write_probe "davinci::port::p8::write_probe"(int, int64_t, int64_t) except +

_P8_TYPES = {"bool": 0, "uint8": 1, "int32": 2, "uint32": 3,
             "int64": 4, "uint64": 5, "float64": 6, "int8": 7,
             "int16": 8, "uint16": 9}


def facade_write_probe(int fd, int64_t byte_count, int64_t block_size):
    """Write a bounded deterministic calibration pattern without the interpreter lock."""
    cdef P8ProbeWrite answer
    with nogil:
        answer = p8_write_probe(fd, byte_count, block_size)
    if answer.error:
        import os
        raise OSError(answer.error, os.strerror(answer.error))
    return answer.nanoseconds

cdef P8Column _p8_column(object value, list keep) except *:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.dtype.name not in _P8_TYPES:
        raise TypeError("expected a one-dimensional numeric column")
    keep.append(arr)
    cdef P8Column out
    out.data = <const void*><size_t>arr.ctypes.data
    out.size = arr.size
    out.stride = arr.strides[0]
    out.type = _P8_TYPES[arr.dtype.name]
    return out

cdef class _P8Owner:
    cdef shared_ptr[P8Buffer] _buffer
    cdef Py_ssize_t _shape
    cdef Py_ssize_t _stride
    cdef bytes _format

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

cdef object _p8_view(shared_ptr[P8Buffer] value):
    cdef _P8Owner owner = _P8Owner.__new__(_P8Owner)
    owner._buffer = value
    cdef int t = value.get().type
    cdef int itemsize = (1, 1, 4, 4, 8, 8, 8, 1, 2, 2)[t]
    cdef bytes fmt = (b"?", b"B", b"i", b"I", b"q", b"Q", b"d", b"b", b"h", b"H")[t]
    owner._shape = value.get().size
    owner._stride = itemsize
    owner._format = fmt
    return np.asarray(owner)

cdef tuple _p8_views(vector[shared_ptr[P8Buffer]] values):
    return tuple(_p8_view(values[i]) for i in range(values.size()))


def port_p8_convert_teams():
    """Return the column copies since load long enough for a thread team (131,072 rows on) -- tests."""
    return p8_convert_team_count()


def facade_column(value, dtype=None, rows=None):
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
    return _p8_view(answer)


def facade_cell_box_seed(boxes, variants):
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
    return _p8_views(answer)


def facade_sequence(int64_t size, dtype="int64", int64_t value=0, bint increment=False):
    """Build a constant or consecutive C++ column."""
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_sequence(size, t, value, increment)
    return _p8_view(answer)


def facade_offsets(sizes):
    """Exclusive scan with the total appended, owned by C++."""
    cdef list keep = []
    cdef P8Column col = _p8_column(sizes, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_offsets(col)
    return _p8_view(answer)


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


def facade_polygon_facts(x, y, sizes):
    """Return orthogonal and repeated-vertex flags as native views."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_facts(xx, yy, ss)
    return _p8_views(answer)


def facade_gather_rings(x, y, sizes, rows):
    """Gather selected ragged rows in one native call."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep), rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_gather(xx, yy, ss, rr)
    return _p8_views(answer)


def facade_local_boxes(x, y, sizes, variant, int64_t count):
    """Reduce polygons into per-variant native bounding boxes."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep), vv = _p8_column(variant, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_boxes(xx, yy, ss, vv, count)
    return _p8_views(answer)


def facade_graph_columns(cell, child, parent):
    """Map variant graph endpoints into cell ids."""
    cdef list keep = []
    cdef P8Column cc = _p8_column(cell, keep), ch = _p8_column(child, keep), pp = _p8_column(parent, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_graph_cols(cc, ch, pp)
    return _p8_views(answer)


def facade_graph_info(child, parent, int64_t count, tops=()):
    """Native tops, cycle members, BFS depths, reach and heights."""
    cdef list keep = []
    cdef P8Column ch = _p8_column(child, keep), pp = _p8_column(parent, keep), tt = _p8_column(np.asarray(tops, dtype=np.int64), keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_graph(ch, pp, count, tt)
    return _p8_views(answer)


def facade_scoped_rows(reachable, cell, variant):
    """Select stored rows in the chosen top's reachable subtree."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(reachable, keep), cc = _p8_column(cell, keep), vv = _p8_column(variant, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_scope(rr, cc, vv)
    return _p8_view(answer)


def facade_matrix_info(angle, mag, mirror, cell, int64_t count):
    """Build orthogonal codes, nonorthogonal indices and cell identities."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(angle, keep), gg = _p8_column(mag, keep), mm = _p8_column(mirror, keep), cc = _p8_column(cell, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_matrix(aa, gg, mm, cc, count)
    return _p8_views(answer)


def facade_checked_rows(rows, int64_t size):
    """Validate an ascending unique row index in C++."""
    cdef list keep = []
    cdef P8Column rr = _p8_column(rows, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_rows(rr, size)
    return _p8_view(answer)


def facade_tops(child, int64_t count):
    """Find unreferenced cells in C++."""
    cdef list keep = []
    cdef P8Column cc = _p8_column(child, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_tops(cc, count)
    return _p8_view(answer)



def facade_name_rows(names, str wanted):
    """Match cell names in C++."""
    cdef vector[string] nn = [n.encode("utf-8") for n in names]
    cdef string ww = wanted.encode("utf-8")
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_names(nn, ww)
    return _p8_view(answer)


def facade_max(value):
    """Maximum integer in a compiled column; -1 for an empty column."""
    cdef list keep = []
    cdef P8Column col = _p8_column(value, keep)
    cdef int64_t answer
    with nogil:
        answer = p8_max(col)
    return answer


def facade_split_pairs(columns, symmetric, rows, int side):
    """Canonical first, second or interleaved pair edges."""
    cdef list keep = []
    cdef vector[P8Column] cols
    for col in columns:
        cols.push_back(_p8_column(col, keep))
    if symmetric is None:
        symmetric = facade_sequence(len(columns[0]), "bool")
    cdef P8Column ss = _p8_column(symmetric, keep), rr = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_split(cols, ss, rr, side)
    return _p8_views(answer)


def facade_transform(x, y, double degrees=0, double mag=1, bint mirror=False, int64_t dx=0, int64_t dy=0):
    """Transform whole coordinate columns, checking the run width."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_transform(xx, yy, degrees, mag, mirror, dx, dy)
    return _p8_views(answer)


def facade_round(value, dtype, bint up, has=None):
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
    return _p8_view(answer)


def facade_box_ring(coords, dtype):
    """Build one clockwise rectangle or an empty native ring stream."""
    cdef vector[int64_t] cc = [] if coords is None else coords
    cdef int t = _P8_TYPES[np.dtype(dtype).name]
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_box_ring(cc, t)
    return _p8_views(answer)


def facade_equal(first, second):
    """Compare integer columns in C++."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(first, keep), bb = _p8_column(second, keep)
    cdef bint answer
    with nogil:
        answer = p8_equal(aa, bb)
    return answer


cdef extern from "port/p8/notes.hpp" namespace "davinci::port::p8" nogil:
    void p8_gather_props "davinci::port::p8::gather_properties"(const vector[vector[double]]&, const vector[vector[string]]&, const vector[vector[uint8_t]]&, int64_t, P8Column, vector[vector[double]]&, vector[vector[string]]&, vector[vector[uint8_t]]&) except +
    string p8_escape_note "davinci::port::p8::escape_note_text"(const string&) except +
    vector[shared_ptr[P8Buffer]] p8_pack_rows "davinci::port::p8::pack_note_rows"(const vector[vector[string]]&, P8Column, bint) except +
    shared_ptr[P8Buffer] p8_note_buffer "davinci::port::p8::note_buffer"(P8Column, int, const vector[int64_t]&, const vector[int64_t]&, int64_t, bint) except +
    vector[shared_ptr[P8Buffer]] p8_pack "davinci::port::p8::pack_encoded"(const vector[string]&, P8Column, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] p8_selected_notes "davinci::port::p8::pack_selected"(const vector[string]&, P8Column, P8Column, bint, P8Column, bint) except +
    vector[string] p8_strings "davinci::port::p8::select_strings"(const vector[string]&, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_plain_notes "davinci::port::p8::plain_notes"(const vector[string]&, const vector[uint8_t]&, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] p8_tagged "davinci::port::p8::tagged_notes"(const vector[string]&, const vector[P8Column]&, const vector[vector[string]]&, const vector[vector[uint8_t]]&, const vector[int]&, int64_t, P8Column, bint) except +


def facade_pack_encoded(encoded, counts, kinds=None, rows=None):
    """Pack UTF-8 notes and item boundaries into native buffers."""
    cdef list keep = []
    cdef vector[string] lines = encoded
    cdef P8Column cc = _p8_column(counts, keep), kk, rr
    cdef bint subset = rows is not None
    if subset:
        rr = _p8_column(rows, keep)
    cdef bint has_kinds = kinds is not None
    if has_kinds:
        kk = _p8_column(np.asarray(kinds, dtype=np.uint8), keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_selected_notes(lines, cc, kk, has_kinds, rr, subset)
    return _p8_views(answer)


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
    cdef list seq = list(notes)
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


def facade_point_boxes(x, y, int64_t left, int64_t bottom, int64_t right, int64_t top):
    """Build untidied rectangle columns around whole point columns."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_point_boxes(xx, yy, left, bottom, right, top)
    return _p8_views(answer)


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


def facade_dense_entries(entries, quarter, mirror, ortho):
    """Restore exact integer quarter-turn entries around skewed coefficients."""
    cdef list keep = []
    cdef vector[P8Column] ee
    for col in entries:
        ee.push_back(_p8_column(col, keep))
    cdef P8Column qq = _p8_column(quarter, keep), mm = _p8_column(mirror, keep), oo = _p8_column(ortho, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_dense(ee, qq, mm, oo)
    return _p8_views(answer)


def facade_graph_csr(child, parent, int64_t count):
    """Sort and reduce cell edges into native CSR columns."""
    cdef list keep = []
    cdef P8Column cc = _p8_column(child, keep), pp = _p8_column(parent, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_csr(cc, pp, count)
    return _p8_views(answer)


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


def facade_callback_notes(callback, positions):
    """Marshal explicit user callbacks at the compiled argument boundary."""
    cdef list keep = []
    cdef P8Column rows = _p8_column(positions, keep)
    cdef list lines = []
    cdef int64_t i
    for i in range(rows.size):
        lines.append(callback(rows.integer(i)))
    return facade_pack_lists(lines)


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


def facade_stable_order(keys):
    """Native stable row order for an integer key column."""
    cdef list keep = []
    cdef P8Column col = _p8_column(keys, keep)
    cdef shared_ptr[P8Buffer] answer
    with nogil:
        answer = p8_order(col)
    return _p8_view(answer)


def facade_props(props, rows=None):
    """Copy or gather numeric and nullable string properties in C++."""
    if props is None:
        return None
    cdef NumericProps source
    cdef NumericProps out
    if isinstance(props, NumericProps):
        source = props
    else:
        # Import the external carrier once. Numeric values enter as read-only
        # columns; string encoding is argument marshaling, with no row algebra.
        source = NumericProps(props.size)
        for name in props.names():
            source._positions[name] = source._values.size()
            source._values.push_back(vector[double]())
            source._text.push_back(vector[string]())
            source._present.push_back(vector[uint8_t]())
            if props.kind(name) == "string":
                source._string_names.add(name)
                for value in props.column(name):
                    source._text.back().push_back(b"" if value is None else value.encode("utf8"))
                    source._present.back().push_back(value is not None)
            else:
                source._values.back().resize(source.size)
                column = props.column(name)
                _p8_copy_numbers(column, source._values.back())
    if rows is None:
        return source.copy()
    cdef list keep = []
    cdef P8Column idx = _p8_column(rows, keep)
    out = NumericProps(idx.size)
    out._positions = dict(source._positions)
    out._string_names = set(source._string_names)
    with nogil:
        p8_gather_props(source._values, source._text, source._present, source.size, idx,
                        out._values, out._text, out._present)
    return out


cdef void _p8_copy_numbers(object values, vector[double]& out) except *:
    cdef list keep = []
    cdef P8Column column = _p8_column(values, keep)
    cdef shared_ptr[P8Buffer] converted
    cdef P8Column empty
    if column.size != <int64_t>out.size():
        raise ValueError("property column length differs")
    with nogil:
        converted = p8_convert(column, 6, empty, False)
        if out.size():
            memcpy(out.data(), converted.get().data(), out.size() * sizeof(double))


cdef extern from "port/p8/calibration.hpp" namespace "davinci::port::p8" nogil:
    vector[string] p8_calibration_widths "davinci::port::p8::calibration_widths"(const string&) except +
    vector[vector[size_t]] p8_calibration_orders "davinci::port::p8::calibration_orders"(size_t) except +
    string p8_calibration_median "davinci::port::p8::calibration_median"(const vector[string]&) except +
    string p8_calibration_select "davinci::port::p8::calibration_select"(
        const vector[string]&, const vector[string]&, const string&, bint, const string&, const string&) except +
    ctypedef int (*P8FormatProbe)(void*, int64_t, int64_t, int64_t*, uint64_t*) noexcept
    cdef cppclass P8FormatMeasurements "davinci::port::p8::FormatMeasurements":
        vector[int64_t] widths
        vector[vector[int64_t]] samples
        vector[int64_t] medians
        uint64_t bytes
        bint ok
    P8FormatMeasurements p8_calibration_measure "davinci::port::p8::calibration_measure"(
        const vector[int64_t]&, int64_t, P8FormatProbe, void*) except +


cdef string _p8_integer(object value) except *:
    # Hex encoding has no decimal digit limit and accepts integer subclasses.
    return format(int(value), "x").encode("ascii")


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
    cdef vector[string] column = [_p8_integer(value) for value in values]
    cdef string answer
    with nogil:
        answer = p8_calibration_median(column)
    return int(answer, 16)


def facade_calibration_select(formatted, storage, tolerance):
    """Select the smallest qualifying width using exact native integer policy."""
    medians = formatted["median_ns"]
    cdef vector[string] widths = [_p8_integer(width) for width in medians]
    cdef vector[string] times = [_p8_integer(elapsed) for elapsed in medians.values()]
    cdef bint durable = bool(storage.get("ok"))
    cdef string byte_count = _p8_integer(formatted["bytes"] if durable else 0)
    cdef string rate = _p8_integer(storage["durable_bytes_s"] if durable else 1)
    cdef string percent = _p8_integer(tolerance)
    cdef string answer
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


def facade_calibration_measure(widths, int64_t items, probe):
    """Run the whole balanced schedule natively and box the small diagnostic record."""
    cdef vector[int64_t] candidates = widths
    cdef P8FormatMeasurements answer
    cdef object context = (probe, [])
    cdef void* address = <void*>context
    with nogil:
        answer = p8_calibration_measure(candidates, items, _p8_format_probe, address)
    if not answer.ok:
        raise context[1][0]
    samples = {}
    medians = {}
    cdef size_t at
    for at in range(answer.widths.size()):
        samples[answer.widths[at]] = answer.samples[at]
        medians[answer.widths[at]] = answer.medians[at]
    return {"items": items, "bytes": answer.bytes,
            "median_ns": medians, "samples_ns": samples}


cdef extern from "port/p8/calibration.hpp" namespace "davinci::port::p8" nogil:
    string p8_calibration_availability "davinci::port::p8::calibration_availability"(const vector[string]&) except +
    string p8_calibration_cap "davinci::port::p8::calibration_cap"(const string&, const string&, const string&) except +
    string p8_calibration_required "davinci::port::p8::calibration_required"(const string&, const string&) except +
    string p8_calibration_rate "davinci::port::p8::calibration_rate"(const string&, const string&, const string&) except +


def facade_calibration_availability(counts):
    """Reduce the CPU metadata supplied by the filesystem interface."""
    cdef vector[string] values = [_p8_integer(value) for value in counts]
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


cdef extern from "port/p8/builders.hpp" namespace "davinci::port::p8" nogil:
    string p8_length_dbu "davinci::port::p8::length_dbu"(const string&, const string&) except +
    vector[shared_ptr[P8Buffer]] p8_attributed_rows "davinci::port::p8::attributed_rows"(P8Column, P8Column, int64_t, bint) except +
    vector[shared_ptr[P8Buffer]] p8_generated_rows "davinci::port::p8::generated_rows"(P8Column, P8Column, P8Column, P8Column, P8Column, int) except +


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


def facade_attributed_rows(sizes, variants, int64_t top):
    """Build host row counts and attribution in one compiled call."""
    cdef list keep = []
    cdef P8Column ss = _p8_column(sizes, keep), vv
    cdef bint generated = variants is None
    if not generated:
        vv = _p8_column(variants, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_attributed_rows(ss, vv, top, generated)
    return _p8_views(answer)


def facade_generated_rows(x, y, sizes, ident, frames, int threads):
    """Tidy and attribute a generated ring stream in one compiled call."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep)
    cdef P8Column ss = _p8_column(sizes, keep), ii = _p8_column(ident, keep)
    cdef P8Column ff = _p8_column(frames, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = p8_generated_rows(xx, yy, ss, ii, ff, threads)
    return _p8_views(answer)


cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4" nogil:
    void p8_expression_kind "davinci::port::p4::value_kind"(CP4Column&, bint, bint, bint)
    void p8_expression_object_number "davinci::port::p4::object_number"(CP4Column&, double)
    bint p8_expression_scalar "davinci::port::p4::scalar_value"(const CP4Column&)
    bint p8_expression_boolean "davinci::port::p4::boolean_value"(const CP4Column&)
    vector[uint8_t] p8_expression_truth "davinci::port::p4::truth_column"(const CP4Column&, int64_t) except +


def facade_expression_truth(value, int64_t size):
    """Convert scalar or column expression values to a native boolean column."""
    cdef CP4Column column = _p8_expression_value(value)
    cdef vector[uint8_t] answer
    with nogil:
        answer = p8_expression_truth(column, size)
    return _copy8(answer).view(np.bool_)


cdef CP4Column _p8_expression_value(object value):
    cdef CP4Column out
    cdef int64_t i
    values = np.asarray(value)
    if values.ndim == 1 and values.dtype == object:
        out.text = True
        for i in range(len(values)):
            if values[i] is None:
                out.missing()
            elif isinstance(values[i], str):
                out.string(values[i].encode("utf-8"))
            else:
                p8_expression_object_number(out, float(values[i]))
    else:
        out = _p4_vm_value(value)
    p8_expression_kind(out, values.ndim == 0, isinstance(value, str), values.dtype.kind == "b")
    return out


cdef object _p8_expression_output(const CP4Column& value):
    out = _p4_vm_output(value, p8_expression_scalar(value))
    return np.asarray(out, dtype=np.bool_) if p8_expression_boolean(value) else out


cdef int _p8_expression_input(CP4Program& program, object name, object value):
    cdef CP4Column column = _p8_expression_value(value)
    cdef vector[int] children
    cdef string key = name.encode("utf-8")
    program.input(key, column)
    return program.add(b"input", b"", key, children, CP4Column())

cdef int _p8_expression_node(CP4Program& program, object node, object ctx, set local_names) except -1:
    from davinci import expressions as ex
    cdef vector[int] children
    cdef CP4Column column
    cdef string kind = node[0].encode("utf-8"), name = b"", op = b""
    tag = node[0]
    if tag in ("num", "str"):
        column = _p8_expression_value(node[1])
        kind = b"const"
    elif tag == "attr":
        return _p8_expression_input(program, "@shape:" + ex._spell(node), ex._attr(node, ctx))
    elif tag == "name":
        name = node[1].encode("utf-8")
        if node[1] not in local_names:
            if node[1] in ctx.locals:
                program.input(name, _p8_expression_value(ctx.locals[node[1]]))
            elif node[1] in ctx.variables:
                program.input(name, _p8_expression_value(ctx.variables[node[1]]))
            elif node[1] in ctx.scalars:
                program.input(name, _p8_expression_value(ex._column(ctx.scalars, node[1])))
            elif node[1] != "skip" and ctx.props is not None and ctx.props.column(node[1]) is not None:
                program.input(name, _p8_expression_value(ctx.props.column(node[1])))
    elif tag == "call":
        if node[1] in ("value", "put", "skip"):
            if node[1] == "value":
                if len(node[2]) != 1:
                    raise ValueError("value(name) takes exactly one name")
                key = ex._literal(node[2][0], "value")
                value = None if ctx.props is None else ctx.props.column(key)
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
        elif node[1] in ctx.keyed:
            if len(node[2]) != 1:
                raise ValueError(f"{node[1]}(symbol) takes exactly one symbol")
            return _p8_expression_input(program, "@keyed:" + repr(node), ex._keyed(ctx, node[1], node[2][0]))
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
    """Bind expression metadata once and execute all row columns in C++."""
    cdef CP4Program program = CP4Program(context.size)
    cdef object key, value
    for key, value in context.locals.items():
        program.locals[key.encode("utf-8")] = _p8_expression_value(value)
    cdef const uint8_t[::1] previous = np.ascontiguousarray(context.skipped, dtype=np.uint8)
    if previous.shape[0] != context.size:
        raise ValueError("expression column has the wrong row count")
    cdef int64_t i
    with nogil:
        for i in range(previous.shape[0]):
            program.skipped[i] = previous[i]
    cdef int root = _p8_expression_node(program, tree, context, set())
    cdef CP4Column result
    cdef pair[string, CP4Column] entry
    try:
        with nogil:
            result = program.run(root)
    finally:
        for entry in program.written:
            context.written[entry.first.decode("utf-8")] = _p8_expression_output(entry.second)
        for entry in program.locals:
            context.locals[entry.first.decode("utf-8")] = _p8_expression_output(entry.second)
        context.skipped = _copy8(program.skipped).view(np.bool_)
    return _p8_expression_output(result)


cdef extern from "port/p8/preparation.hpp" namespace "davinci::port::p8" nogil:
    vector[shared_ptr[P8Buffer]] p8_selection "davinci::port::p8::selection_rows"(P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_members "davinci::port::p8::array_members"(const vector[P8Column]&) except +
    vector[shared_ptr[P8Buffer]] p8_bent "davinci::port::p8::bent_placements"(const vector[P8Column]&, const vector[P8Column]&, const vector[P8Column]&, int64_t) except +
    shared_ptr[P8Buffer] p8_edge_windows "davinci::port::p8::edge_windows"(P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_split_masks "davinci::port::p8::split_masks"(P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_split_combine "davinci::port::p8::split_combine"(P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_wanted_rows "davinci::port::p8::wanted_rows"(P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_queries "davinci::port::p8::prepare_queries"(P8Column, P8Column, P8Column) except +
    string p8_placed_points "davinci::port::p8::placed_points"(P8Column, P8Column, P8Column) except +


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


def facade_bent_placements(dict plan, single_ids, array_ids):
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
    result = _p8_views(out)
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
