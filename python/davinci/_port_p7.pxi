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
"""Stored hierarchy decisions and column kernels."""

# Cache byte accounting. The ordered Python registries own the weak references.
from cpython.long cimport PyLong_AsLongLongAndOverflow


def _p7_region_bytes(Region region not None):
    """Estimate the retained bytes from vertex and polygon counts in that order."""
    if region._impl.get() == NULL:
        raise ValueError("unbound region")
    cdef size_t vertices = ring_vertex_count(region._impl.get()[0])
    cdef size_t polygons = polygon_count(region._impl.get()[0])
    cdef pair[uint64_t, uint64_t] words = p7_region_bytes(vertices, polygons)
    if words.first == 0:
        return words.second
    return (int(words.first) << 64) + int(words.second)


cdef int64_t _p7_native_charge(object size):
    cdef int overflow
    cdef int64_t n
    if type(size) is int:
        n = PyLong_AsLongLongAndOverflow(size, &overflow)
        if not overflow:
            return n
    return -1


cdef class _P7CacheBudget:
    """Running bytes for one recency walk, including charges a pin refused to release."""

    cdef object _bytes(self):
        if self._wide is None:
            return self._budget.bytes()
        return self._wide

    cdef void _charge(self, object size) except *:
        cdef int64_t n
        if self._wide is None:
            n = _p7_native_charge(size)
            if n >= 0 and self._budget.charge(n):
                return
        self._wide = self._bytes() + size

    def charge(self, size):
        """Count a record even when it exceeds the limit."""
        self._charge(size)

    def keep_read_region(self, size, dict limits):
        """Charge an affordable region using the budget live after pricing (``limits["read_region_budget"]()``)."""
        cdef int64_t n, ceiling
        budget = limits["read_region_budget"]()
        if self._wide is None:
            n = _p7_native_charge(size)
            if n >= 0:
                ceiling = _p7_native_charge(budget)
                if ceiling >= 0:
                    return bool(self._budget.keep_if_fits(n, ceiling))
        if self._bytes() + size > budget:
            return False
        self._charge(size)
        return True

    def release_oldest(self, list keys, protected, limit, release):
        """Visit live cutter records in snapshot order until their current charges fit."""
        cdef P7CacheOrder order = P7CacheOrder(len(keys))
        cdef int64_t ceiling = _p7_native_charge(limit)
        cdef size_t pos = 0
        while True:
            if self._wide is None and ceiling >= 0:
                if not order.oldest_over(self._budget, ceiling, pos):
                    return
            elif not order.oldest(pos) or self._bytes() <= limit:
                return
            key = keys[pos]
            if key == protected:
                continue
            release(key, self)

    def discharge(self, size):
        """Debit the live charge before the owner drops the payload."""
        cdef int64_t n
        if self._wide is None:
            n = _p7_native_charge(size)
            if n >= 0 and self._budget.discharge(n):
                return
        self._wide = self._bytes() - size


def _p7_newest_records(list records):
    """Walk the existing item snapshot without acquiring its weak owners or copying payloads."""
    cdef P7CacheOrder order = P7CacheOrder(len(records))
    cdef size_t pos = 0
    while order.newest(pos):
        yield records[pos]


cdef _P7CacheBudget _p7_sum_cache(entries, int size_column, bint live_only):
    """Sum ordered record charges, checking each weak owner at its turn if requested."""
    cdef _P7CacheBudget held = _P7CacheBudget()
    for entry in entries:
        if not live_only or entry[0]() is not None:
            held._charge(entry[size_column])
    return held


def _p7_cache_total(entries, int size_column, bint live_only=False):
    """Return the exact byte total for a cache diagnostic or admission."""
    return _p7_sum_cache(entries, size_column, live_only)._bytes()


def _p7_cutter_budget(entries):
    """Start an oldest-first walk with the charges published before eviction."""
    return _p7_sum_cache(entries, 2, False)


cdef _HierColumn _p7_admit(arr, _HierKind kind):
    cdef _HierColumn col = _hier_column(arr, kind)
    if col.ndim != 1:
        if kind == _h_byte:
            raise ValueError("hier mask must be one-dimensional")
        raise ValueError("hier column must be one-dimensional")
    return col


cdef tuple _p7_inputs(first, second, _HierKind kind):
    # An unaligned external int64 buffer aliases its caller until the worker
    # starts. A later __array__ can edit it. Pin its original shape and defer
    # the alignment copy until that converter returns.
    if (not isinstance(first, _PinnedColumn) and _hier_may_call_python(second)
            and (type(first) is not np.ndarray or not first.flags.aligned)):
        raw = np.ascontiguousarray(first, dtype=np.int64)
        if raw.ndim != 1:
            raise ValueError("hier column must be one-dimensional")
        if not raw.flags.aligned:
            lease = memoryview(raw)
            right = _p7_admit(second, kind)
            return _p7_admit(np.asarray(lease), _h_int64), right
        first = raw
    return _p7_admit(first, _h_int64), _p7_admit(second, kind)


cdef object _p7_i64(object arr):
    cdef _HierColumn col = _p7_admit(arr, _h_int64)
    return memoryview(_AuditColumn.over(col, col.native.data, col.count, 1, sizeof(int64_t), b"q"))


cdef object _p7_u8(object arr):
    cdef _HierColumn col = _p7_admit(arr, _h_byte)
    return memoryview(_AuditColumn.over(col, col.native.data, col.count, 1, 1, b"B"))


cdef object _p7_boxes(object arr):
    cdef _HierColumn col
    if isinstance(arr, _PinnedColumn):
        col = _hier_column(arr, _h_int64)
        if col.count % 4:
            raise ValueError("hier boxes must have four columns")
    else:
        if type(arr) is not np.ndarray or arr.dtype.kind not in "biuf":
            arr = np.ascontiguousarray(arr, dtype=np.int64)
        col = _hier_column(arr, _h_int64)
        if col.ndim != 2 or arr.shape[1] != 4:
            raise ValueError("hier boxes must have four columns")
    return memoryview(_AuditColumn.over(col, col.native.data, col.count // 4, 4, sizeof(int64_t), b"q"))


cdef class _P7Buffer:
    """A fixed-size C++ vector exposed as a writable buffer for legacy column interfaces.

    No vector is resized after publication. NumPy and memoryview consumers
    retain this owner, including when their originating layer is released.
    """

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        buffer.buf = self._data
        buffer.obj = self
        buffer.len = self._shape[0] * self._strides[0]
        buffer.readonly = 0
        buffer.itemsize = self._strides[0]
        buffer.format = self._format
        buffer.ndim = 1
        buffer.shape = self._shape
        buffer.strides = self._strides
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer* buffer):
        pass


cdef object _p7_result(const TypedSpan& values, bint native):
    if native:
        return pinned_column_v1(None, values)
    cdef _P7Buffer owner = _P7Buffer.__new__(_P7Buffer)
    owner._pin = values.view(values.kind(), values.width(), 0, values.length())
    owner._data = <void*>owner._pin.data if values.length() else <void*>&owner._empty
    owner._shape[0] = values.length()
    owner._strides[0] = values.width()
    owner._format = _pin_formats[<int>values.kind()]
    return np.asarray(owner)


cdef object _p7_view(vector[int64_t]& got, bint native=False):
    return _p7_result(take_result(got), native)


cdef object _p7_mask(vector[uint8_t]& got, bint native=False):
    # The buffer exposes bool format over the original bytes. Relation callers
    # can still recover all eight bits through their uint8 view.
    return _p7_result(take_mask(got), native)


cdef object _p7_coordinates(vector[int64_t]& got, bint wide, bint native=False):
    if wide:
        return _p7_view(got, native)
    cdef vector[int32_t] words
    with nogil:
        words = p7_c_narrow(got)
    return _p7_result(take_result(words), native)


def _p7_narrow(values, *, bint _native=False):
    """int64 values as int32 through the compiled narrowing; FOR TESTS ONLY."""
    cdef int64_t checked
    if not isinstance(values, _PinnedColumn) and not (type(values) is np.ndarray and values.ndim == 1):
        raw = np.ascontiguousarray(values, dtype=np.int64)
        if raw.ndim > 1 and raw.shape[0]:
            # All first-axis items have the same shape and scalar conversion rules.
            checked = raw[0]
        values = raw.reshape(-1)
    cdef _HierColumn col = _p7_admit(values, _h_int64)
    cdef vector[int32_t] words
    with nogil:
        words = p7_narrow_column(col.native.words(), col.count)
    return _p7_result(take_result(words), _native)


def _p7_narrow_teams():
    """Narrowings since load long enough for a thread team (131,072 values on); FOR TESTS ONLY."""
    return p7_c_narrow_teams()


def p7_starts(sizes, *, bint _native=False):
    """Exclusive ring offsets, computed in C++."""
    cdef _HierColumn col = _p7_admit(sizes, _h_int64)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_starts(col.native.words(), col.count)
    return _p7_view(out, _native)


def p7_take(column, rows=None, *, bint _native=False):
    """Gather an integer column with native bounds checking."""
    cdef _HierColumn values, selection
    cdef const int64_t* indices = NULL
    cdef int64_t count
    if rows is None:
        values = _p7_admit(column, _h_int64)
        count = values.count
    else:
        values, selection = _p7_inputs(column, rows, _h_int64)
        indices, count = selection.native.words(), selection.count
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_take(values.native.words(), values.count, indices, count)
    return _p7_view(out, _native)


def p7_choose(rows, mask, bint negate=False, *, bint _native=False):
    """Choose rows using a compiled boolean-column pass."""
    cdef _HierColumn values, flags
    values, flags = _p7_inputs(rows, mask, _h_byte)
    if flags.count != values.count:
        raise ValueError("hier selection: mask count differs from rows")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_choose(values.native.words(), values.count, <const uint8_t*>flags.native.data, negate)
    return _p7_view(out, _native)


def p7_row_count(mult, cells):
    """Sum multiplicities by stored cell without expanding placements."""
    cdef _HierColumn weights, rows
    weights, rows = _p7_inputs(mult, cells, _h_int64)
    cdef int64_t out
    with nogil:
        out = p7_c_count(weights.native.words(), weights.count, rows.native.words(), rows.count)
    return out


cdef _HierColumn _p7_operand(value, _HierKind kind, list pending=None):
    # External converters run in argument order. An unaligned array of the
    # requested dtype still aliases its caller until the last converter runs.
    cdef _HierColumn col
    if not isinstance(value, _PinnedColumn):
        target = np.float64 if kind == _h_real else np.uint8 if kind == _h_byte else np.int64
        if type(value) is not np.ndarray:
            value = np.ascontiguousarray(value, dtype=target)
        if (pending is not None and value.dtype == target and value.flags.c_contiguous
                and not value.flags.aligned):
            col = _HierColumn.__new__(_HierColumn)
            PyObject_GetBuffer(value, &col.buffer, PyBUF_STRIDES)
            col.acquired = True
            col.count = value.size
            col.ndim = max(1, value.ndim)
            col.rows = value.shape[0] if value.ndim else 1
            pending.append((col, kind))
            return col
    return _hier_column(value, kind)


cdef void _p7_finish(list pending) except *:
    cdef StreamColumn src
    cdef _HierColumn col
    for col, kind in pending:  # loop-ok: external argument buffers
        src.data = <const unsigned char*>col.buffer.buf
        src.count = col.count
        src.stride = src.width = sizeof(int64_t)
        if kind == _h_real:
            with nogil:
                col.native.reals(src, True)
        else:
            with nogil:
                col.native.integers(src, sizeof(int64_t), False)


cdef _HierColumn _p7_word(value, list pending=None):
    if pending is None or isinstance(value, _PinnedColumn):
        return _p7_admit(value, _h_int64)
    cdef _HierColumn col = _p7_operand(value, _h_int64, pending)
    if col.ndim != 1:
        raise ValueError("hier column must be one-dimensional")
    return col


cdef _HierColumn _p7_table_column(value, int width, str error, list pending=None):
    if not isinstance(value, _PinnedColumn) and type(value) is not np.ndarray:
        value = np.ascontiguousarray(value, dtype=np.int64)
    cdef _HierColumn col = _p7_operand(value, _h_int64, pending)
    if isinstance(value, _PinnedColumn):
        if width and col.count % width:
            raise ValueError(error)
    elif (width and (col.ndim != 2 or value.shape[1] != width)) or (not width and col.ndim != 1):
        raise ValueError(error)
    return col


cdef _HierColumn _p7_box_column(value, list pending=None):
    return _p7_table_column(value, 4, "hier boxes must have four columns", pending)


cdef object _p7_dtype(value):
    if isinstance(value, _PinnedColumn):
        return _stream_dtypes[<int>(<_PinnedColumn>value).span.kind()]
    return np.asarray(value).dtype


cdef object _p7_matrix(vector[int64_t]& out, bint native, int64_t width):
    values = _p7_view(out, native)
    return values if native else values.reshape(-1, width)


cdef tuple _p7_pin_pair(pair[TypedSpan, TypedSpan] spans):
    return pinned_column_v1(None, spans.first), pinned_column_v1(None, spans.second)


cdef tuple _p7_export_pair(values):
    cdef Py_ssize_t half = len(values) // 2
    return values[:half], values[half:]


cdef tuple _p7_word_pair(vector[int64_t]& packed, bint native):
    return _p7_pin_pair(p7_halves(packed)) if native else _p7_export_pair(_p7_view(packed))


def p7_ring_boxes(x, y, sizes, bint cover=False, *, bint _native=False):
    """Ring bounds or exact outward slab covers, computed in C++."""
    cdef list pending = []
    cdef _HierColumn a = _p7_word(x, pending)
    cdef _HierColumn b = _p7_word(y, pending)
    cdef _HierColumn s = _p7_word(sizes, pending)
    if a.count != b.count:
        raise ValueError("ring x/y counts differ")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        if cover:
            out = p7_c_cover(a.native.words(), b.native.words(),
                             a.count, s.native.words(), s.count)
        else:
            out = p7_c_boxes(a.native.words(), b.native.words(),
                             a.count, s.native.words(), s.count)
    return _p7_matrix(out, _native, 4)


def p7_box_rings(boxes, *, bint _native=False):
    """Closed boxes as clockwise ring columns."""
    cdef _HierColumn b = _p7_box_column(boxes)
    cdef int64_t n = b.count // 4
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_rings(b.native.words(), n)
    x, y = _p7_word_pair(out, _native)
    return x, y, facade_sequence(n, value=4, _native=_native)


def p7_boxes_by_tile(boxes, xs, ys, int64_t halo, *, bint _native=False):
    """Stable closed-box membership of each tile in a border grid."""
    cdef list pending = []
    cdef _HierColumn b = _p7_box_column(boxes, pending)
    cdef _HierColumn x = _p7_word(xs, pending)
    cdef _HierColumn y = _p7_word(ys, pending)
    cdef P7Tiles out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_tiles(b.native.words(), b.count // 4,
                         x.native.words(), x.count,
                         y.native.words(), y.count, halo)
    return _p7_view(out.offsets, _native), _p7_view(out.ids, _native)


def p7_reached_cells(boxes, tile, int64_t halo, int64_t grow, int64_t cell_halos, int64_t grid_side, *, bint _native=False):
    """Paint reached tile cells and return their horizontal runs."""
    cdef list pending = []
    cdef _HierColumn b = _p7_box_column(boxes, pending)
    cdef _HierColumn t = _p7_word(tile, pending)
    if t.count != 4:
        raise ValueError("tile must have four coordinates")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_reached(b.native.words(), b.count // 4, t.native.words(),
                           halo, grow, cell_halos, grid_side)
    return _p7_matrix(out, _native, 4)


def p7_gather(dict table, rows, *, bint _native=False):
    """Gather attributed rings, retaining their coordinate width and row order."""
    cdef list pending = []
    cdef _HierColumn x = _p7_word(table["x"], pending)
    cdef _HierColumn y = _p7_word(table["y"], pending)
    cdef _HierColumn s = _p7_word(table["sizes"], pending)
    cdef _HierColumn f = _p7_word(table["starts"], pending)
    cdef _HierColumn c = _p7_word(table["cell"], pending)
    cdef _HierColumn o = _p7_word(table["owner"], pending)
    cdef _HierColumn r = _p7_word(rows, pending)
    if x.count != y.count or s.count != f.count or s.count != c.count or s.count != o.count:
        raise ValueError("ring table column counts differ")
    cdef vector[int64_t] offsets
    cdef P7Rings out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_gather(x.native.words(), y.native.words(), x.count,
                          f.native.words(), s.native.words(),
                          c.native.words(), o.native.words(), s.count,
                          r.native.words(), r.count, &offsets)
    sizes = _p7_view(out.sizes, _native)
    wide = _p7_dtype(table["x"]) == np.int64
    return {"x": _p7_coordinates(out.x, wide, _native), "y": _p7_coordinates(out.y, wide, _native),
            "sizes": sizes, "starts": _p7_view(offsets, _native),
            "cell": _p7_view(out.cell, _native), "owner": _p7_view(out.owner, _native)}


cdef bint _p7_separate_relations(rows, pieces, int64_t count):
    if type(pieces) not in (list, tuple):
        return False
    cdef bint regular = isinstance(rows, _PinnedColumn) or type(rows) in (list, tuple, np.ndarray)
    for piece in pieces:  # loop-ok: one column per related operand
        if isinstance(piece, _PinnedColumn):
            return True
        if regular:
            regular = (type(piece) is np.ndarray and piece.dtype == np.uint8 and
                       piece.ndim == 1 and piece.size == count)
    return regular


cdef class P7Rows:
    """Native decisions over a retained merge audit, independent of its index lifetime."""

    def __cinit__(self, HierMergeAudit audit, cells):
        self._rows = NULL
        cdef _HierColumn c = _p7_word(cells)
        if audit is None:
            raise TypeError("audit must be a HierMergeAudit")
        self._audit = audit  # includes the leases for caller-owned audit inputs
        with nogil:
            self._rows = new CP7Rows(audit._owner, c.native.words(), c.count)

    def __dealloc__(self):
        if self._rows != NULL:
            del self._rows

    def clean(self, bint dirty=False, *, bint _native=False):
        """The audit's clean or dirty row ids, in stored order."""
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.clean(dirty)
        return _p7_view(out, _native)

    def present(self, rows, *, bint _native=False):
        """Positive-area stored rows, excluding absent rows."""
        cdef _HierColumn r = _p7_word(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.present(r.native.words(), r.count)
        return _p7_view(out, _native)

    def mask(self, rows, *, bint _native=False):
        """A full audit-row membership mask."""
        cdef _HierColumn r = _p7_word(rows)
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.mask(r.native.words(), r.count)
        return _p7_mask(out, _native)

    def measures(self, rows, *, bint _native=False):
        """The width and height of each stored row."""
        cdef _HierColumn r = _p7_word(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.measures(r.native.words(), r.count)
        return _p7_word_pair(out, _native)

    def images(self, rows):
        """The selected rows' placed image count."""
        cdef _HierColumn r = _p7_word(rows)
        cdef int64_t out
        with nogil:
            out = self._rows.images(r.native.words(), r.count)
        return out

    def has_images(self, rows):
        """Whether any selected row has a placed occurrence, without overflowing a sum."""
        cdef _HierColumn r = _p7_word(rows)
        cdef bint out
        with nogil:
            out = self._rows.has_images(r.native.words(), r.count)
        return out

    def join_flags(self, rows, pieces, *, bint _native=False):
        """Stored and flat memberships for a union of separately related operands."""
        cdef list pending = [], owners = []
        cdef _HierColumn r = _p7_word(rows, pending)
        cdef _HierColumn col, matrix = None
        cdef vector[const uint8_t*] columns
        cdef int64_t count
        cdef vector[uint8_t] out
        if isinstance(pieces, _PinnedColumn):
            matrix = _p7_admit(pieces, _h_byte)
            if (not r.count and matrix.count) or (r.count and matrix.count % r.count):
                raise ValueError("hier join: packed piece count differs from rows")
            count = matrix.count // r.count if r.count else 0
        elif _p7_separate_relations(rows, pieces, r.count):
            for piece in pieces:  # loop-ok: one column per operand
                col = _p7_admit(piece, _h_byte)
                if col.count != r.count:
                    raise ValueError("hier join: piece count differs from rows")
                owners.append(col)
                columns.push_back(<const uint8_t*>col.native.data)
            if len(rows) != r.count and pieces:
                raise ValueError("hier join: piece count differs from rows")
        else:
            # Preserve NumPy's ordered coercion and reshape diagnostics for
            # foreign sequences, including ragged inputs and scalar pieces.
            raw = np.ascontiguousarray(pieces, dtype=np.uint8)
            raw = raw.reshape(len(pieces), len(rows))
            matrix = _hier_column(raw, _h_byte)
            count = raw.shape[0]
            if count and raw.shape[1] < r.count:
                raise ValueError("hier join: piece count differs from rows")
        if pending:
            _p7_finish(pending)
        with nogil:
            if matrix is None:
                out = self._rows.join_flags(r.native.words(), r.count, columns)
            else:
                out = self._rows.join_flags(r.native.words(), r.count, <const uint8_t*>matrix.native.data, count)
        return _p7_pin_pair(p7_halves(out)) if _native else _p7_export_pair(_p7_mask(out))

    def rectangles(self, rows):
        """Whether every selected row is a rectangle."""
        cdef _HierColumn r = _p7_word(rows)
        cdef bint out
        with nogil:
            out = self._rows.rectangles(r.native.words(), r.count)
        return out

    def lengths_kept(self, rows, window, bint negate=False):
        """Whether any retained rectangle side passes a length window."""
        cdef list pending = []
        cdef _HierColumn r = _p7_word(rows, pending)
        lo, hi, exact = window
        cdef bint hl = lo is not None, hh = hi is not None, inclusive = exact
        cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
        cdef bint out
        if pending:
            _p7_finish(pending)
        with nogil:
            out = self._rows.lengths_kept(r.native.words(), r.count,
                                           hl, low, hh, high, inclusive, negate)
        return out

    def shrink_survivors(self, rows, int64_t dx, int64_t dy, *, bint _native=False):
        """Stored rows not eliminated by shrinking a rectangle's shorter side."""
        cdef _HierColumn r = _p7_word(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.shrink_survivors(r.native.words(), r.count, dx, dy)
        return _p7_view(out, _native)

    def max_span(self, rows):
        """Largest selected width or height, or zero for an empty selection."""
        cdef _HierColumn r = _p7_word(rows)
        cdef int64_t out
        with nogil:
            out = self._rows.max_span(r.native.words(), r.count)
        return out

    def squares(self, rows, bint negate=False, *, bint _native=False):
        """Square membership of each stored row."""
        cdef _HierColumn r = _p7_word(rows)
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.squares(r.native.words(), r.count, negate)
        return _p7_mask(out, _native)

    def window(self, rows, str which, lo, hi, bint exact=False, bint negate=False, *, bint _native=False):
        """Compare stored measures, refusing contradictory axis classes."""
        cdef int kind = {"min": 0, "max": 1, "width": 2, "height": 3, "area": 4}[which]
        cdef list pending = []
        cdef _HierColumn r = _p7_word(rows, pending)
        cdef bint hl = lo is not None, hh = hi is not None
        cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
        cdef cppbool clash = False
        cdef vector[uint8_t] out
        if pending:
            _p7_finish(pending)
        with nogil:
            out = self._rows.window(r.native.words(), r.count, kind,
                                    hl, low, hh, high, exact, negate, clash)
        return None if clash else _p7_mask(out, _native)

    def decide(self, rows, bits, int mode=0, bint negate=False, double share=0.5, *, bint _native=False):
        """Classify partial booleans or meetings, with complete twin closure."""
        cdef list pending = []
        cdef _HierColumn r = _p7_word(rows, pending)
        cdef _HierColumn b = _p7_admit(bits, _h_byte)
        cdef P7Split out
        if pending:
            _p7_finish(pending)
        with nogil:
            out = self._rows.decide(r.native.words(), r.count,
                                    <const uint8_t*>b.native.data, b.count, mode, negate, share)
        return _p7_view(out.stored, _native), _p7_view(out.flat, _native), out.refused


cdef object _p7_doubles(vector[double]& got, bint native):
    return _p7_result(take_result(got), native)


cdef _HierColumn _p7_real(value, list pending):
    cdef _HierColumn col = _p7_operand(value, _h_real, pending)
    col.check()
    return col


def p7_variants(dict columns, int64_t n_cells, *, bint _native=False):
    """Classify variant orientations and identities in one native pass."""
    cdef list pending = []
    cdef _HierColumn c = _p7_word(columns["cell"], pending)
    cdef _HierColumn a = _p7_real(columns["angle"], pending)
    cdef _HierColumn m = _p7_real(columns["mag"], pending)
    cdef _HierColumn b = _p7_admit(columns["mirror"], _h_byte)
    if c.count != a.count or c.count != m.count or c.count != b.count or n_cells < 0:
        raise ValueError("variant column counts differ")
    cdef P7Variants out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_variants(c.native.words(), <const double*>a.native.data,
                            <const double*>m.native.data, <const uint8_t*>b.native.data,
                            c.count, n_cells)
    return {"cell": _p7_view(out.cell, _native), "code": _p7_view(out.code, _native),
            "ortho": _p7_mask(out.ortho, _native), "identity": _p7_mask(out.identity, _native),
            "ident": _p7_view(out.ident, _native), "exact": _p7_mask(out.exact, _native),
            "q": _p7_result(take_result(out.quarter), _native), "m": _p7_mask(out.mirror, _native),
            "nvid": _p7_view(out.nvid, _native), "angle": _p7_doubles(out.angle, _native),
            "mag": _p7_doubles(out.mag, _native), "mirror": _p7_mask(out.nonmirror, _native)}


def p7_level_check(dict columns, int64_t n_cells, dict edges, int64_t chosen):
    """Preserve the hierarchy depth, cycle, and top-cell acceptance rules."""
    cdef list pending = []
    cdef _HierColumn c = _p7_word(columns["cell"], pending)
    cdef _HierColumn p = _p7_word(edges["parent_cell_trans_id"], pending)
    cdef _HierColumn r = _p7_word(edges["ref_cell_trans_id"], pending)
    if p.count != r.count or n_cells < 0:
        raise ValueError("placement edge column counts differ")
    if pending:
        _p7_finish(pending)
    with nogil:
        p7_c_level_check(c.native.words(), c.count, n_cells,
                          p.native.words(), r.native.words(),
                          p.count, chosen)


def p7_window_mask(values, lo, hi, bint exact=False, bint negate=False, *, bint _native=False):
    """Native integer-window comparisons for deferred-edge decisions."""
    cdef list pending = []
    cdef _HierColumn v = _p7_word(values, pending)
    cdef bint hl = lo is not None, hh = hi is not None
    cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
    cdef vector[uint8_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_window(v.native.words(), v.count, hl, low, hh, high, exact, negate)
    return _p7_mask(out, _native)


def p7_all_equal(values, int64_t value):
    """Whether every item of an integer column has the requested value."""
    cdef _HierColumn v = _p7_word(values)
    cdef bint out
    with nogil:
        out = p7_c_equal(v.native.words(), v.count, value)
    return out


def p7_edge_variants(variants, offsets, rows=None, int64_t count=0, *, bint _native=False):
    """Map implicit edge rows through polygon offsets with native binary searches."""
    cdef list pending = []
    cdef _HierColumn v = _p7_word(variants, pending)
    cdef _HierColumn o = _p7_word(offsets, pending)
    cdef bint implicit = rows is None
    cdef _HierColumn selected
    cdef const int64_t* indices = NULL
    cdef int64_t n = count
    if not implicit:
        selected = _p7_word(rows, pending)
        n = selected.count
    if n < 0:
        raise ValueError("edge count must be nonnegative")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        if not implicit:
            indices = selected.native.words()
        out = p7_c_edges(v.native.words(), v.count,
                          o.native.words(), o.count,
                          indices, n, implicit)
    return _p7_view(out, _native)


def p7_median_box_area(x, y, starts, sizes):
    """The lower median of stored-row bounding-box areas."""
    cdef list pending = []
    cdef _HierColumn a = _p7_word(x, pending)
    cdef _HierColumn b = _p7_word(y, pending)
    cdef _HierColumn f = _p7_word(starts, pending)
    cdef _HierColumn s = _p7_word(sizes, pending)
    if a.count != b.count or f.count != s.count:
        raise ValueError("ring column counts differ")
    cdef int64_t out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_median(a.native.words(), b.native.words(),
                           a.count, f.native.words(), s.native.words(), s.count)
    return out


def p7_constant(int64_t count, int64_t value, *, bint _native=False):
    """A native constant column for top-frame ownership and empty selections."""
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_constant(count, value)
    return _p7_view(out, _native)


def p7_classified_boxes(x, y, sizes, bint sloped=False, int64_t vertices=0, int64_t hollow=0, *, bint _native=False):
    """Stored-order boxes for sloped rings or the route's loose-ring rule."""
    cdef list pending = []
    cdef _HierColumn a = _p7_word(x, pending)
    cdef _HierColumn b = _p7_word(y, pending)
    cdef _HierColumn s = _p7_word(sizes, pending)
    if a.count != b.count:
        raise ValueError("ring x/y counts differ")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_classify(a.native.words(), b.native.words(),
                            a.count, s.native.words(), s.count, sloped, vertices, hollow)
    return _p7_matrix(out, _native, 4)


cdef class P7Zone:
    """Immutable native painted grid; queries and ring gathers release the GIL."""

    def __cinit__(self, boxes, int64_t grow, int64_t grid_side):
        self._zone = NULL
        cdef _HierColumn b = _p7_box_column(boxes)
        with nogil:
            self._zone = new CP7Zone(b.native.words(), b.count // 4, grow, grid_side)

    def __dealloc__(self):
        if self._zone != NULL:
            del self._zone

    def meets(self, boxes, *, bint _native=False):
        """Whole-column conservative closed-box intersection queries."""
        cdef _HierColumn b = _p7_box_column(boxes)
        cdef vector[uint8_t] out
        with nogil:
            out = self._zone.meets(b.native.words(), b.count // 4)
        return _p7_mask(out, _native)

    def select(self, x, y, sizes, P7Zone also=None, *, bint _native=False):
        """Gather rings meeting either zone, preserving input coordinate widths."""
        cdef list pending = []
        cdef _HierColumn a = _p7_word(x, pending)
        cdef _HierColumn b = _p7_word(y, pending)
        cdef _HierColumn s = _p7_word(sizes, pending)
        if a.count != b.count:
            raise ValueError("ring x/y counts differ")
        cdef const CP7Zone* other = NULL
        if also is not None:
            other = also._zone
        cdef P7Stream out
        if pending:
            _p7_finish(pending)
        with nogil:
            out = self._zone.select(a.native.words(), b.native.words(),
                                     a.count, s.native.words(), s.count, other)
        return (_p7_coordinates(out.x, _p7_dtype(x) != np.int32, _native),
                _p7_coordinates(out.y, _p7_dtype(y) != np.int32, _native), _p7_view(out.sizes, _native))


cdef object _p7_pending_field(value):
    if isinstance(value, _PinnedColumn):
        return _p7_admit(value, _h_int64)
    if type(value) is not np.ndarray:
        value = np.ascontiguousarray(value, dtype=np.int64)
    if value.dtype == np.int64 and value.flags.c_contiguous:
        if value.ndim > 1:
            raise ValueError("hier column must be one-dimensional")
        return value if value.ndim else value.reshape(1)
    return _p7_admit(value, _h_int64)


cdef _HierColumn _p7_finish_field(value, list pending):
    cdef const int64_t[::1] checked
    if isinstance(value, _HierColumn):
        return value
    if value.dtype != np.int64 or value.ndim != 1 or not value.flags.c_contiguous:
        checked = value
    return _p7_word(value, pending)


cdef list _p7_record_columns(columns, vector[const int64_t*]& pointers, int64_t& n, bint pack):
    cdef list pending = []
    owners = [_p7_pending_field(column) for column in columns]
    if not owners:
        raise ValueError("column packing needs columns" if pack else "placement records need columns")
    first = owners[0]
    n = (<_HierColumn>first).count if isinstance(first, _HierColumn) else len(first)
    cdef _HierColumn col
    for i, field in enumerate(owners):  # loop-ok: table fields
        col = _p7_finish_field(field, pending)
        owners[i] = col
        if col.count != n:
            raise ValueError("packed column counts differ" if pack else "placement record column counts differ")
    if pending:
        _p7_finish(pending)
    for col in owners:
        pointers.push_back(col.native.words())
    return owners


def p7_unique_records(columns, *, bint _native=False):
    """First occurrence of each placement record, in original row order."""
    cdef vector[const int64_t*] pointers
    cdef int64_t n = 0
    owners = _p7_record_columns(columns, pointers, n, False)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_unique(pointers, n)
    return _p7_view(out, _native)


def p7_pack_columns(columns, *, bint _native=False):
    """Interleave complete coordinate columns into a native row-major table."""
    cdef vector[const int64_t*] pointers
    cdef int64_t n = 0
    owners = _p7_record_columns(columns, pointers, n, True)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_pack(pointers, n)
    return _p7_matrix(out, _native, len(owners))


def p7_concat(columns, int width=0, bint wide=True, *, bint _native=False):
    """Concatenate integer columns or fixed-width tables in compiled code."""
    if width < 0:
        raise ValueError("column width must be nonnegative")
    cdef list pending = []
    owners = [_p7_table_column(value, width, "concatenated column dimensions differ", pending)
              for value in columns]
    if pending:
        _p7_finish(pending)
    cdef _HierColumn col
    cdef vector[const int64_t*] pointers
    cdef vector[int64_t] sizes
    for col in owners:  # loop-ok: variable number of input tables
        pointers.push_back(col.native.words())
        sizes.push_back(col.count)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_concat(pointers, sizes)
    got = _p7_coordinates(out, wide, _native)
    return got.reshape(-1, width) if width and not _native else got


def p7_union_rows(first, second, *, bint _native=False):
    """Sorted union of stored row identifiers."""
    cdef list pending = []
    cdef _HierColumn a = _p7_word(first, pending)
    cdef _HierColumn b = _p7_word(second, pending)
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_union(a.native.words(), a.count,
                         b.native.words(), b.count)
    return _p7_view(out, _native)


def p7_owned_pairs(first, second, tile, *, bint _native=False):
    """Keep both sides of pairs whose subject midpoint lies in a half-open tile."""
    cdef list pending = []
    cdef _HierColumn a = _p7_box_column(first, pending)
    cdef _HierColumn b = _p7_box_column(second, pending)
    cdef _HierColumn t = _p7_word(tile, pending)
    if a.count != b.count or t.count != 4:
        raise ValueError("pair rows or tile dimensions differ")
    cdef P7PairTables out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_owned_pairs(a.native.words(), b.native.words(),
                               a.count // 4, t.native.words())
    return _p7_matrix(out.first, _native, 4), _p7_matrix(out.second, _native, 4)


def p7_pair_result(first, second, bint wide=True, *, bint _native=False):
    """Convert paired row tables to eight contiguous native coordinate columns."""
    cdef list pending = []
    cdef _HierColumn a = _p7_box_column(first, pending)
    cdef _HierColumn b = _p7_box_column(second, pending)
    if a.count != b.count:
        raise ValueError("pair row counts differ")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_pair_result(a.native.words(),
                               b.native.words(), a.count // 4)
    got = _p7_coordinates(out, wide, _native)
    return got if _native else got.reshape(8, a.count // 4)


def p7_near_boxes(boxes, rows, tile, int64_t halo, *, bint _native=False):
    """Stable row IDs of closed boxes touching a tile grown by a halo."""
    cdef list pending = []
    cdef _HierColumn b = _p7_box_column(boxes, pending)
    cdef _HierColumn r = _p7_word(rows, pending)
    cdef _HierColumn t = _p7_word(tile, pending)
    if t.count != 4:
        raise ValueError("tile must have four coordinates")
    cdef vector[int64_t] out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_near_boxes(b.native.words(), b.count // 4,
                              r.native.words(), r.count, t.native.words(), halo)
    return _p7_view(out, _native)


def p7_owned_box_count(boxes, tile):
    """Distinct boxes whose origins belong to the half-open tile."""
    cdef list pending = []
    cdef _HierColumn b = _p7_box_column(boxes, pending)
    cdef _HierColumn t = _p7_word(tile, pending)
    if t.count != 4:
        raise ValueError("tile must have four coordinates")
    cdef int64_t out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = p7_c_owned_count(b.native.words(), b.count // 4, t.native.words())
    return out


def p7_grown_boxes(boxes, int64_t grow, *, bint _native=False):
    """Offset all closed-box bounds by an integer margin."""
    cdef _HierColumn b = _p7_box_column(boxes)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_grown(b.native.words(), b.count // 4, grow)
    return _p7_matrix(out, _native, 4)


cdef object _p7_stored_field(value):
    cdef _HierColumn col
    if isinstance(value, _PinnedColumn):
        col = _p7_admit(value, _h_int64)
        if col.acquired:
            # An exceptional floating-point cast used the caller's NumPy policy.
            col.freeze_words()
        return col
    if (type(value) in (list, tuple, range, bool, int, float) or isinstance(value, np.generic) or
            (type(value) is np.ndarray and (value.dtype != np.int64 or not value.flags.c_contiguous))):
        # A converting admission has no writable alias to preserve. Store its
        # int64 snapshot directly in the retained table's native inputs.
        col = _hier_column(value, _h_counts)
        if col.ndim != 1:
            raise ValueError("hier column must be one-dimensional")
        return col
    return _p7_pending_field(value)


cdef void _p7_field_addresses(list fields, const void** pointers, int64_t* lengths) except *:
    cdef _HierColumn col
    cdef size_t i
    for i, col in enumerate(fields):  # loop-ok: fixed table fields
        # Defer alignment of borrowed external buffers until the worker reads them.
        pointers[i] = col.native.data if col.native.data != NULL else col.buffer.buf
        lengths[i] = col.count


cdef class _P7Table:
    """Retain the checked table and its input leases across cover queries."""

    def __cinit__(self, dict table):
        keys = ("x", "y", "starts", "sizes", "cell", "owner")
        cdef list pending = []
        cdef list fields
        cdef _PinnedColumn pin
        cdef _HierColumn col
        # Only coalesce native integer inputs. A foreign lookup or converter can
        # change an earlier column between fields, and floating casts can warn.
        pins = None
        if type(table) is dict and len(table) == len(keys) and all(type(k) is str for k in table):
            pins = tuple(table.get(key) for key in keys)
        if pins is not None and all(type(v) in (_PinnedColumn, _FormattedColumn) and
                                    (<_PinnedColumn>v).span.kind() != ColumnKind.Float64 for v in pins):
            admitted = {}
            fields = []
            for pin in pins:  # loop-ok: six table fields
                col = admitted.get(pin)
                if col is None:
                    col = admitted[pin] = _p7_stored_field(pin)
                else:
                    col.pin = pin.span.view(pin.span.kind(), pin.span.width(), 0, pin.span.length())
                fields.append(col)
            owners = list(admitted.values())
        else:
            raw = [_p7_stored_field(table[key]) for key in keys]
            fields = [_p7_finish_field(field, pending) for field in raw]
            owners = fields
        cdef const void* pointers[6]
        cdef int64_t lengths[6]
        _p7_field_addresses(fields, pointers, lengths)
        self._table.bind(pointers, lengths)
        self._external = _retain_audit_inputs(self._inputs, owners)


cdef dict _p7_ring_table(const P7RingColumns& columns, bint native):
    return {"x": _p7_result(columns.x, native), "y": _p7_result(columns.y, native),
            "sizes": _p7_result(columns.sizes, native), "starts": _p7_result(columns.first, native),
            "cell": _p7_result(columns.cell, native), "owner": _p7_result(columns.owner, native)}


cdef class P7CellCuts:
    """Compiled per-cell booleans, followed by compiled verification and gathering."""

    def __cinit__(self, uint32_t key, dict table, cut, dict partner, str op, *, bint _native=False):
        if op not in ("and", "not"):
            raise ValueError("cell boolean must be and or not")
        cdef _P7Table mine = _P7Table(table)
        cdef _P7Table other = _P7Table(partner)
        cdef list pending = []
        cdef _HierColumn r = _p7_word(cut, pending)
        cdef bint intersect = op == "and"
        self._wide = _p7_dtype(table["x"]) != np.int32
        self._native = _native
        if pending:
            _p7_finish(pending)
        cdef vector[StreamBuffer] aligned
        with nogil:
            self._cuts = new CP7CellCuts(key, mine._table.read(aligned), r.native.words(),
                                         r.count, other._table.read(aligned), intersect)
            self._queries = p7_take_ring_columns(self._cuts.queries, self._wide)
            self._of_row = take_result(self._cuts.of_row)

    def __dealloc__(self):
        del self._cuts

    def __len__(self):
        return self._cuts.count()

    @property
    def queries(self):
        if self._query_export is None:
            result = _p7_ring_table(self._queries, self._native)
            if self._query_export is None:
                self._query_export = result
        return self._query_export

    @property
    def of_row(self):
        if self._row_export is None:
            result = _p7_result(self._of_row, self._native)
            if self._row_export is None:
                self._row_export = result
        return self._row_export

    def covered(self, *, bint _native=False):
        """Original rows covered entirely by their own cell's partner rows."""
        cdef vector[int64_t] out
        with nogil:
            out = self._cuts.covered()
        return _p7_view(out, self._native or _native)

    def resolve(self, bits, *, bint _native=False):
        """Gather accepted answers and remaining cut rows after all image tests."""
        cdef _HierColumn b = _p7_admit(bits, _h_byte)
        cdef P7CellResolution out
        cdef P7RingColumns pieces
        with nogil:
            out = self._cuts.resolve(<const uint8_t*>b.native.data, b.count)
            if out.has_pieces:
                pieces = p7_take_ring_columns(out.pieces, self._wide)
        _native = self._native or _native
        return (_p7_ring_table(pieces, _native) if out.has_pieces else None, _p7_view(out.flat, _native))


cdef object _p7_relation_field(value):
    if isinstance(value, _PinnedColumn):
        return _p7_admit(value, _h_byte)
    if type(value) is not np.ndarray:
        value = np.ascontiguousarray(value, dtype=np.uint8)
    if value.dtype != np.uint8 or not value.flags.c_contiguous:
        return _p7_admit(value, _h_byte)
    if value.ndim > 1:
        raise ValueError("hier mask must be one-dimensional")
    return value if value.ndim else value.reshape(1)


def p7_relation_union(columns, *, bint _native=False):
    """Reduce whole image-relation columns using the cover route's conservative union rule."""
    owners = [_p7_relation_field(column) for column in columns]
    if not owners:
        raise ValueError("cover relation needs columns")
    first = owners[0]
    cdef int64_t n = (<_HierColumn>first).count if isinstance(first, _HierColumn) else len(first)
    cdef _HierColumn col
    cdef const uint8_t[::1] checked
    cdef vector[const uint8_t*] pointers
    for i, field in enumerate(owners):  # loop-ok: one relation column per operand
        if isinstance(field, _HierColumn):
            col = field
        else:
            if field.dtype != np.uint8 or field.ndim != 1 or not field.flags.c_contiguous:
                checked = field
            col = _p7_admit(field, _h_byte)
            owners[i] = col
        if col.count != n:
            raise ValueError("cover relation column counts differ")
        pointers.push_back(<const uint8_t*>col.native.data)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_relation_union(pointers, n)
    return _p7_result(take_result(out), _native)


cdef extern from "port/p7/partner.hpp" namespace "davinci::port::p7":
    vector[int64_t] p7_c_nonempty "davinci::port::p7::nonempty_positions"(const vector[CPolygonSet*]&) except +


def p7_nonempty_regions(regions):
    """A cover partner's emptiness phase: its regions that hold a path, in order.

    Parameters
    ----------
    regions : sequence
        The partner's merged regions, resolved in order.

    Returns
    -------
    list
        The regions holding a path, in their order, each asked once in one
        native pass. Should an item be anything but a region, every item
        answers through its own ``is_empty`` instead, in order, as the
        cover route asked it before.
    """
    cdef list held = list(regions)
    cdef vector[CPolygonSet*] sets
    cdef vector[int64_t] keep
    for region in held:  # loop-ok: one handle per partner leaf
        if not isinstance(region, Region):
            return [item for item in held if not item.is_empty()]  # loop-ok: foreign items
        sets.push_back((<Region>region)._impl.get())
    keep = p7_c_nonempty(sets)
    return [held[i] for i in keep]  # loop-ok: the kept handles


def p7_byte_column(int64_t count, uint8_t value, *, bint _native=False):
    """A native uint8 constant column retaining all eight relation bits."""
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_bytes(count, value)
    return _p7_result(take_result(out), _native)


def p7_bit_rows(bits, uint8_t value, *, bint _native=False):
    """Stable stored row positions whose relation byte equals the requested value."""
    cdef _HierColumn b = _p7_admit(bits, _h_byte)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_bit_rows(<const uint8_t*>b.native.data, b.count, value)
    return _p7_view(out, _native)


def p7_boxes_contained(boxes, own, rows):
    """Whether every query fits its original row box."""
    cdef list pending = []
    cdef _HierColumn b = _p7_box_column(boxes, pending)
    cdef _HierColumn a = _p7_box_column(own, pending)
    cdef _HierColumn r = _p7_word(rows, pending)
    if r.count != b.count // 4:
        raise ValueError("query boxes and rows differ")
    if pending:
        _p7_finish(pending)
    cdef bint out
    with nogil:
        out = p7_c_contained(b.native.words(), r.count, a.native.words(), a.count // 4, r.native.words())
    return out


def p7_signed_areas(table, *, bint _native=False):
    """Signed shoelace sums over entire stored ring columns, with int64 array semantics."""
    cdef _P7Table t = table if isinstance(table, _P7Table) else _P7Table(table)
    cdef vector[StreamBuffer] aligned
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_areas(t._table.read(aligned))
    return _p7_view(out, _native)


def p7_has_placed_area(table, multiplicity):
    """Whether any stored row has nonzero signed area and a positive placed multiplicity."""
    cdef _P7Table t = table if isinstance(table, _P7Table) else _P7Table(table)
    cdef vector[StreamBuffer] aligned
    cdef _HierColumn m = _p7_word(multiplicity)
    cdef bint out
    with nogil:
        out = p7_c_has_area(t._table.read(aligned), m.native.words(), m.count)
    return out


def p7_flat_share_exceeded(multiplicity, cells, flat, double share):
    """Compare projected and total image counts using the caller's route share setting."""
    cdef list pending = []
    cdef _HierColumn m = _p7_word(multiplicity, pending)
    cdef _HierColumn c = _p7_word(cells, pending)
    cdef _HierColumn f = _p7_word(flat, pending)
    if pending:
        _p7_finish(pending)
    cdef bint out
    with nogil:
        out = p7_c_flat_share(m.native.words(), m.count, c.native.words(), c.count,
                              f.native.words(), f.count, share)
    return out


def p7_covered_bits(bits, rows, *, bint _native=False):
    """Native relation column with completely covered stored rows marked inside."""
    cdef _HierColumn b = _p7_admit(bits, _h_byte)
    cdef _HierColumn r = _p7_word(rows)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_covered_bits(<const uint8_t*>b.native.data, b.count, r.native.words(), r.count)
    return _p7_result(take_result(out), _native)


def p7_all_outside(bits, rows):
    """Whether every selected relation byte is outside or unplaced."""
    cdef _HierColumn b = _p7_admit(bits, _h_byte)
    cdef _HierColumn r = _p7_word(rows)
    cdef bint out
    with nogil:
        out = p7_c_outside(<const uint8_t*>b.native.data, b.count, r.native.words(), r.count)
    return out


def p7_stream_needs_wide(x, y, bint wide):
    """The cover net export's coordinate-width admission over the complete flat part."""
    cdef _HierColumn a, b
    a, b = _p7_inputs(x, y, _h_int64)
    if a.count != b.count:
        raise ValueError("ring x/y counts differ")
    cdef bint out
    with nogil:
        out = p7_c_needs_wide(a.native.words(), b.native.words(), a.count, wide)
    return out


cdef class P7TileCursor:
    """A native streaming planner retaining its audit and copying planning columns."""

    def __cinit__(self, HierMergeAudit audit not None, keep, int64_t images, int64_t halo,
                  partners=None, grow=None, int64_t cap=1000000,
                  int64_t cell_halos=8, int64_t grid_side=1024, *, bint _native=False):
        cdef _HierColumn k = _p7_admit(keep, _h_byte)
        cdef list pending = []
        cdef _HierColumn p
        cdef const int64_t* boxes = NULL
        cdef int64_t count = 0
        if partners is not None:
            p = _p7_box_column(partners, pending)
            count = p.count // 4
        cdef bint cells = grow is not None
        cdef int64_t g = 0 if grow is None else grow
        if pending:
            _p7_finish(pending)
        if count:
            boxes = p.native.words()
        self._owner = audit
        self._partnered = partners is not None
        self._native = _native
        with nogil:
            self._cursor = new CP7TileCursor(deref(audit._impl), <const uint8_t*>k.native.data,
                                            k.count, images, boxes, count, self._partnered, halo,
                                            cap, cells, g, cell_halos, grid_side)

    def __dealloc__(self):
        del self._cursor

    def __iter__(self):
        return self

    def __next__(self):
        cdef P7TileBatch out
        cdef bint found
        if self._busy:
            raise ValueError("tile cursor is already executing")
        self._busy = True
        try:
            with nogil:
                found = self._cursor.next(out)
        finally:
            self._busy = False
        if not found:
            raise StopIteration
        return ((out.bounds[0], out.bounds[1], out.bounds[2], out.bounds[3]),
                _p7_matrix(out.boxes, self._native, 4), _p7_view(out.near, self._native) if self._partnered else None)

    def gather(self, *, bint _native=False):
        """Consume the remaining tiles and return distinct sorted image boxes."""
        cdef vector[int64_t] out
        if self._busy:
            raise ValueError("tile cursor is already executing")
        self._busy = True
        try:
            with nogil:
                out = self._cursor.gather()
        finally:
            self._busy = False
        return _p7_matrix(out, self._native or _native, 4)

    def count(self):
        """Consume the remaining tiles and count each distinct owned image once."""
        cdef int64_t out
        if self._busy:
            raise ValueError("tile cursor is already executing")
        self._busy = True
        try:
            with nogil:
                out = self._cursor.count()
        finally:
            self._busy = False
        return out

    def check(self, Region partner not None, uint32_t key, plan, bint by_rows,
              int64_t reach, int64_t sloped_reach, int64_t few_partners, bint wide, Region negative_part=None,
              *, bint _native=False):
        """Consume the tiles, run the checks and retain both owned marker edges in C++."""
        cdef CCheckOptions options
        options.subject_faces = <CFacingSide><int>_FACING[plan.subject_faces]
        options.partner_faces = <CFacingSide><int>_FACING[plan.partner_faces]
        options.pool = _POOLS[plan.pool]
        options.rule_dbu = plan.d
        options.different_polygons = plan.different_polygons
        options.metric = <CMetric><int>_METRICS[plan.metric]
        options.angle_limit_deg = plan.angle
        options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[plan.zero_distance]
        options.min_proj_dbu = plan.min_projection
        options.max_proj_dbu = plan.max_projection
        options.with_shielding = plan.shielded
        options.whole_edges = plan.whole_edges
        options.rect_modes = plan.rect_modes
        options.negative = plan.negative
        options.net_match = <CNetMatch><int>_NET_MATCH[plan.net_match]
        cdef P7TilePairs out
        cdef CPolygonSet* part = NULL
        if negative_part is not None:
            part = negative_part._impl.get()
        if self._busy:
            raise ValueError("tile cursor is already executing")
        self._busy = True
        try:
            with nogil:
                out = self._cursor.check(deref(partner._impl), key, options, by_rows,
                                         reach, sloped_reach, few_partners, wide, part)
        finally:
            self._busy = False
        _native = self._native or _native
        return (_p7_matrix(out.pairs.first, _native, 4), _p7_matrix(out.pairs.second, _native, 4), out.tiles)


cdef _HierColumn _p7_frame_coordinate(value):
    if isinstance(value, _HierColumn):
        return value
    cdef _HierColumn col = _HierColumn.__new__(_HierColumn)
    PyObject_GetBuffer(value, &col.buffer, PyBUF_C_CONTIGUOUS)
    col.acquired = True
    col.count = value.size
    return col


cdef class _P7FrameInput:
    def __cinit__(self, x, y, first, sizes, owner=None, *, bint _orientation=False):
        ax, ay = _hier_pending_coordinate(x), _hier_pending_coordinate(y)
        cx, cy = isinstance(ax, _HierColumn), isinstance(ay, _HierColumn)
        dx = (<_HierColumn>ax).dtype if cx else ax.dtype
        dy = (<_HierColumn>ay).dtype if cy else ay.dtype
        if ((not cx and ax.ndim != 1) or (not cy and ay.ndim != 1) or
                _hier_rows_of(ax) != _hier_rows_of(ay) or dx != dy):
            raise ValueError("frame coordinate dimensions or widths differ")
        if dx not in (np.int32, np.int64):
            raise ValueError("frame coordinates require int32 or int64")
        cdef list fields = [_p7_frame_coordinate(ax), _p7_frame_coordinate(ay)]
        cdef list pending = []
        fields.append(_p7_finish_field(_p7_stored_field(first), pending))
        fields.append(_p7_finish_field(_p7_stored_field(sizes), pending))
        if owner is None and not _orientation:
            # Explicit None historically supplies an unspecified external owner column.
            owner = np.empty((<_HierColumn>fields[3]).count, dtype=np.int64)
        if owner is not None:
            fields.append(_p7_finish_field(_p7_stored_field(owner), pending))
        cdef const void* pointers[5]
        cdef int64_t lengths[5]
        pointers[4], lengths[4] = NULL, 0
        _p7_field_addresses(fields, pointers, lengths)
        self.view.bind(pointers, lengths, dx == np.int64, owner is not None)
        self._external = _retain_audit_inputs(self._inputs, fields)


cdef object _p7_frame_result(P7FrameResult& out, bint wide, bint resolved, bint native=False):
    if not out.changed:
        return None
    x, y = _p7_coordinates(out.x, wide, native), _p7_coordinates(out.y, wide, native)
    sizes = _p7_view(out.sizes, native)
    cdef TypedSpan owners
    cdef uint32_t[::1] exported
    if native:
        with nogil:
            owners = p7_frame_owners(out.owner)
        owner = pinned_column_v1(None, owners)
    else:
        owner = np.empty(out.owner.size(), dtype=np.uint32)
        exported = owner
        if exported.shape[0]:
            with nogil:
                p7_export_frame_owners(out.owner, &exported[0])
    holes = _p7_result(take_result(out.hole), native)
    if resolved:
        return x, y, _p7_view(out.first, native), sizes, owner, holes
    return x, y, sizes, owner, holes


def p7_merge_frames(x, y, first, sizes, owner, picked, cells, int64_t gap, int64_t limit, *, bint _native=False):
    """Merge whole selected ring columns in separate cell bands and restore their frames."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes, owner)
    cdef _HierColumn p, c
    p, c = _p7_inputs(picked, cells, _h_int64)
    if p.count != c.count:
        raise ValueError("one cell per picked frame ring required")
    cdef P7FrameResult out
    with nogil:
        out = p7_c_merge_frames(inp.view, p.native.words(), c.native.words(), p.count, gap, limit)
    return _p7_frame_result(out, True, False, _native)


def p7_resolve_frames(x, y, first, sizes, owner, chosen, cell_of, int64_t gap, int64_t limit, *, bint _native=False):
    """Resolve selected cells and assemble their kept and merged ring columns natively."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes, owner)
    cdef _HierColumn c = _p7_admit(chosen, _h_byte)
    cdef _HierColumn v = _p7_word(cell_of)
    cdef P7FrameResult out
    with nogil:
        out = p7_c_resolve_frames(inp.view, <const uint8_t*>c.native.data, c.count,
                                  v.native.words(), v.count, gap, limit)
    return _p7_frame_result(out, inp.view.wide, True, _native)


def p7_counter_clockwise(x, y, first, sizes, *, bint _native=False):
    """Reduce translated shoelace orientations over complete ragged ring columns."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes, _orientation=True)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_ccw(inp.view)
    return _p7_result(take_result(out), _native)


cdef class P7NearJoin:
    """Native deferred-join assembly; the caller streams whole operand columns."""

    def __cinit__(self, HierMergeAudit audit not None, keep, int64_t images,
                  Region partner not None, uint32_t key, int64_t reach, int64_t sloped_reach,
                  int64_t cap, bint cells, int64_t cell_halos, int64_t cell_grid, int64_t zone_grid):
        cdef _HierColumn k = _p7_admit(keep, _h_byte)
        self._audit = audit
        self._partner = partner._impl
        self._key = key
        with nogil:
            self._join = new CP7NearJoin(deref(audit._impl), <const uint8_t*>k.native.data,
                                         k.count, images, deref(self._partner), key, reach,
                                         sloped_reach, cap, cells, cell_halos, cell_grid, zone_grid)

    def __dealloc__(self):
        del self._join

    def add(self, x, y, sizes):
        """Select and retain an operand's complete columns, without retaining its export."""
        cdef list pending = []
        cdef _HierColumn a = _p7_word(x, pending)
        cdef _HierColumn b = _p7_word(y, pending)
        cdef _HierColumn s = _p7_word(sizes, pending)
        if a.count != b.count:
            raise ValueError("join coordinate columns differ")
        if pending:
            _p7_finish(pending)
        if self._busy:
            raise ValueError("join is already executing")
        self._busy = True
        try:
            with nogil:
                self._join.add(a.native.words(), b.native.words(), a.count, s.native.words(), s.count)
        finally:
            self._busy = False

    def prepare(self):
        """Decide admission and whether operands must be streamed again for sloped cutters."""
        cdef int phase
        if self._busy:
            raise ValueError("join is already executing")
        self._busy = True
        try:
            with nogil:
                phase = self._join.prepare()
        finally:
            self._busy = False
        return phase

    def finish(self):
        """Return reached rows, their merged view and the native gather counters."""
        cdef P7JoinCarrier out
        if self._busy:
            raise ValueError("join is already executing")
        self._busy = True
        try:
            with nogil:
                out = self._join.finish()
        finally:
            self._busy = False
        return (Region.wrap(move(out.rows), self._key), Region.wrap(move(out.merged), self._key),
                out.images, out.operands)


def p7_coordinates_fit(x, y, int64_t lo, int64_t hi):
    """Check the closed output-width range over both complete coordinate columns."""
    cdef _HierColumn a, b
    a, b = _p7_inputs(x, y, _h_int64)
    if a.count != b.count:
        raise ValueError("coordinate columns differ")
    cdef bint out
    with nogil:
        out = p7_c_coordinates_fit(a.native.words(), b.native.words(), a.count, lo, hi)
    return bool(out)


cdef class _P7SignedRegions:
    def __cinit__(self, terms):
        # Exhaust the external iterable before checking its handles and coefficients.
        items = tuple(terms)
        cdef vector[CRegionHandle] owners
        cdef vector[int64_t] signs
        owners.reserve(len(items))
        signs.reserve(len(items))
        for item, sign in items:  # loop-ok: external region-handle arguments
            if not isinstance(item, Region):
                raise TypeError("signed parts require region handles")
            owners.push_back((<Region>item)._impl)
            signs.push_back(sign)
        with nogil:
            self._parts.bind(move(owners), move(signs))


def p7_signed_area(terms):
    """Reduce signed exact part areas in C++, returning a small arbitrary-width scalar."""
    cdef _P7SignedRegions parts = terms if isinstance(terms, _P7SignedRegions) else _P7SignedRegions(terms)
    cdef string out
    with nogil:
        out = parts._parts.area()
    return None if out.empty() else int(<bytes>out)


def p7_signed_windows(terms, origin, count, size, step, *, bint _native=False):
    """Measure and accumulate signed part windows in one released-GIL native call."""
    cdef _P7SignedRegions parts = terms if isinstance(terms, _P7SignedRegions) else _P7SignedRegions(terms)
    cdef CWindowGrid grid
    cdef vector[int64_t] out
    cdef bint answered
    grid.ox, grid.oy = int(origin[0]), int(origin[1])
    grid.nx, grid.ny = int(count[0]), int(count[1])
    grid.sw, grid.sh = int(size[0]), int(size[1])
    grid.px, grid.py = int(step[0]), int(step[1])
    with nogil:
        answered = parts._parts.windows(grid, out)
    if not answered:
        return None
    values = _p7_view(out, _native)
    return values if _native else values.reshape(grid.nx, grid.ny)
