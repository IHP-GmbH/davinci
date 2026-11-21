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

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Split "davinci::port::p7::Split":
        vector[int64_t] stored
        vector[int64_t] flat
        cppbool refused
    cdef cppclass P7Rings "davinci::port::p7::Rings":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
        vector[int64_t] cell
        vector[int64_t] owner
    cdef cppclass P7Tiles "davinci::port::p7::Tiles":
        vector[int64_t] offsets
        vector[int64_t] ids
    cdef cppclass CP7Rows "davinci::port::p7::Rows":
        CP7Rows(const CMergeAudit&, const int64_t*, int64_t) except +
        vector[int64_t] clean(bint) except +
        vector[int64_t] present(const int64_t*, int64_t) except +
        vector[uint8_t] mask(const int64_t*, int64_t) except +
        vector[int64_t] measures(const int64_t*, int64_t) except +
        int64_t images(const int64_t*, int64_t) except +
        bint has_images(const int64_t*, int64_t) except +
        bint rectangles(const int64_t*, int64_t) except +
        vector[uint8_t] squares(const int64_t*, int64_t, bint) except +
        vector[uint8_t] window(const int64_t*, int64_t, int, bint, int64_t,
                               bint, int64_t, bint, bint, cppbool&) except +
        P7Split decide(const int64_t*, int64_t, const uint8_t*, int64_t,
                       int, bint, double) except +
        vector[uint8_t] join_flags(const int64_t*, int64_t, const uint8_t*, int64_t) except +
        bint lengths_kept(const int64_t*, int64_t, bint, int64_t, bint, int64_t, bint, bint) except +
        vector[int64_t] shrink_survivors(const int64_t*, int64_t, int64_t, int64_t) except +
        int64_t max_span(const int64_t*, int64_t) except +
    vector[int32_t] p7_c_narrow "davinci::port::p7::narrow"(const vector[int64_t]&) except +
    int64_t p7_c_narrow_teams "davinci::port::p7::narrow_teams"()
    vector[int64_t] p7_c_starts "davinci::port::p7::starts"(const int64_t*, int64_t) except +
    vector[int64_t] p7_c_take "davinci::port::p7::take"(const int64_t*, int64_t, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_choose "davinci::port::p7::choose"(const int64_t*, int64_t, const uint8_t*, bint) except +
    int64_t p7_c_count "davinci::port::p7::row_count"(const int64_t*, int64_t, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_boxes "davinci::port::p7::ring_boxes"(const int64_t*, const int64_t*, int64_t,
                                                             const int64_t*, int64_t) except +
    vector[int64_t] p7_c_cover "davinci::port::p7::cover_boxes"(const int64_t*, const int64_t*, int64_t,
                                                             const int64_t*, int64_t) except +
    vector[int64_t] p7_c_rings "davinci::port::p7::box_rings"(const int64_t*, int64_t) except +
    P7Tiles p7_c_tiles "davinci::port::p7::boxes_by_tile"(const int64_t*, int64_t, const int64_t*, int64_t,
                                                        const int64_t*, int64_t, int64_t) except +
    vector[int64_t] p7_c_reached "davinci::port::p7::reached_cells"(const int64_t*, int64_t, const int64_t*,
                                                                 int64_t, int64_t, int64_t, int64_t) except +
    P7Rings p7_c_gather "davinci::port::p7::gather"(const int64_t*, const int64_t*, int64_t,
                                                  const int64_t*, const int64_t*, const int64_t*,
                                                  const int64_t*, int64_t, const int64_t*, int64_t) except +


cdef object _p7_i64(object arr):
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 1:
        raise ValueError("hier column must be one-dimensional")
    return out


cdef object _p7_u8(object arr):
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    if out.ndim != 1:
        raise ValueError("hier mask must be one-dimensional")
    return out


cdef object _p7_boxes(object arr):
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 2 or out.shape[1] != 4:
        raise ValueError("hier boxes must have four columns")
    return out


cdef class _P7Buffer:
    """A fixed-size C++ vector exposed as a writable buffer for legacy column interfaces.

    No vector is resized after publication. NumPy and memoryview consumers
    retain this owner, including when their originating layer is released.
    """
    cdef vector[int64_t] _longs
    cdef vector[int32_t] _words
    cdef vector[uint8_t] _bytes
    cdef vector[double] _doubles
    cdef void* _data
    cdef Py_ssize_t _shape[1]
    cdef Py_ssize_t _strides[1]
    cdef bytes _format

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


cdef object _p7_view(vector[int64_t]& got):
    cdef _P7Buffer owner = _P7Buffer.__new__(_P7Buffer)
    owner._longs = move(got)
    owner._data = owner._longs.data()
    owner._shape[0] = owner._longs.size()
    owner._strides[0] = sizeof(int64_t)
    owner._format = b"q"
    return np.asarray(owner)


cdef object _p7_mask(vector[uint8_t]& got):
    cdef _P7Buffer owner = _P7Buffer.__new__(_P7Buffer)
    owner._bytes = move(got)
    owner._data = owner._bytes.data()
    owner._shape[0] = owner._bytes.size()
    owner._strides[0] = sizeof(uint8_t)
    owner._format = b"B"
    return np.asarray(owner).view(bool)


cdef object _p7_coordinates(vector[int64_t]& got, bint wide):
    if wide:
        return _p7_view(got)
    cdef _P7Buffer owner = _P7Buffer.__new__(_P7Buffer)
    with nogil:
        owner._words = p7_c_narrow(got)
    owner._data = owner._words.data()
    owner._shape[0] = owner._words.size()
    owner._strides[0] = sizeof(int32_t)
    owner._format = b"i"
    return np.asarray(owner)


def _p7_narrow(values):
    """int64 values as int32 through the compiled narrowing; FOR TESTS ONLY."""
    cdef vector[int64_t] got = np.ascontiguousarray(values, dtype=np.int64)
    return _p7_coordinates(got, False)


def _p7_narrow_teams():
    """Narrowings since load long enough for a thread team (131,072 values on); FOR TESTS ONLY."""
    return p7_c_narrow_teams()


def p7_starts(sizes):
    """Exclusive ring offsets, computed in C++."""
    cdef const int64_t[::1] s = _p7_i64(sizes)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_starts(&s[0] if s.shape[0] else NULL, s.shape[0])
    return _p7_view(out)


def p7_take(column, rows=None):
    """Gather an integer column with native bounds checking."""
    cdef const int64_t[::1] c = _p7_i64(column)
    cdef const int64_t[::1] r = _p7_i64([] if rows is None else rows)
    cdef int64_t count = c.shape[0] if rows is None else r.shape[0]
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_take(&c[0] if c.shape[0] else NULL, c.shape[0],
                        &r[0] if r.shape[0] else NULL, count)
    return _p7_view(out)


def p7_choose(rows, mask, bint negate=False):
    """Choose rows using a compiled boolean-column pass."""
    cdef const int64_t[::1] r = _p7_i64(rows)
    cdef const uint8_t[::1] m = _p7_u8(mask)
    if m.shape[0] != r.shape[0]:
        raise ValueError("hier selection: mask count differs from rows")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_choose(&r[0] if r.shape[0] else NULL, r.shape[0],
                          &m[0] if m.shape[0] else NULL, negate)
    return _p7_view(out)


def p7_row_count(mult, cells):
    """Sum multiplicities by stored cell without expanding placements."""
    cdef const int64_t[::1] m = _p7_i64(mult)
    cdef const int64_t[::1] c = _p7_i64(cells)
    cdef int64_t out
    with nogil:
        out = p7_c_count(&m[0] if m.shape[0] else NULL, m.shape[0],
                         &c[0] if c.shape[0] else NULL, c.shape[0])
    return out


def p7_ring_boxes(x, y, sizes, bint cover=False):
    """Ring bounds or exact outward slab covers, computed in C++."""
    cdef const int64_t[::1] a = _p7_i64(x)
    cdef const int64_t[::1] b = _p7_i64(y)
    cdef const int64_t[::1] s = _p7_i64(sizes)
    if a.shape[0] != b.shape[0]:
        raise ValueError("ring x/y counts differ")
    cdef vector[int64_t] out
    with nogil:
        if cover:
            out = p7_c_cover(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                             a.shape[0], &s[0] if s.shape[0] else NULL, s.shape[0])
        else:
            out = p7_c_boxes(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                             a.shape[0], &s[0] if s.shape[0] else NULL, s.shape[0])
    return _p7_view(out).reshape(-1, 4)


def p7_box_rings(boxes):
    """Closed boxes as clockwise ring columns."""
    arr = _p7_boxes(boxes)
    cdef int64_t n = arr.shape[0]
    cdef const int64_t[:, ::1] b = arr
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_rings(&b[0, 0] if n else NULL, n)
    got = _p7_view(out)
    return got[:4*n], got[4*n:], facade_sequence(n, value=4)


def p7_boxes_by_tile(boxes, xs, ys, int64_t halo):
    """Stable closed-box membership of each tile in a border grid."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef const int64_t[::1] x = _p7_i64(xs)
    cdef const int64_t[::1] y = _p7_i64(ys)
    cdef P7Tiles out
    with nogil:
        out = p7_c_tiles(&b[0, 0] if b.shape[0] else NULL, b.shape[0],
                         &x[0] if x.shape[0] else NULL, x.shape[0],
                         &y[0] if y.shape[0] else NULL, y.shape[0], halo)
    return _p7_view(out.offsets), _p7_view(out.ids)


def p7_reached_cells(boxes, tile, int64_t halo, int64_t grow, int64_t cell_halos, int64_t grid_side):
    """Paint reached tile cells and return their horizontal runs."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef const int64_t[::1] t = _p7_i64(tile)
    if t.shape[0] != 4:
        raise ValueError("tile must have four coordinates")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_reached(&b[0, 0] if b.shape[0] else NULL, b.shape[0], &t[0],
                           halo, grow, cell_halos, grid_side)
    return _p7_view(out).reshape(-1, 4)


def p7_gather(dict table, rows):
    """Gather attributed rings, retaining their coordinate width and row order."""
    cdef const int64_t[::1] x = _p7_i64(table["x"])
    cdef const int64_t[::1] y = _p7_i64(table["y"])
    cdef const int64_t[::1] s = _p7_i64(table["sizes"])
    cdef const int64_t[::1] f = _p7_i64(table["starts"])
    cdef const int64_t[::1] c = _p7_i64(table["cell"])
    cdef const int64_t[::1] o = _p7_i64(table["owner"])
    cdef const int64_t[::1] r = _p7_i64(rows)
    if x.shape[0] != y.shape[0] or s.shape[0] != f.shape[0] or s.shape[0] != c.shape[0] or s.shape[0] != o.shape[0]:
        raise ValueError("ring table column counts differ")
    cdef P7Rings out
    with nogil:
        out = p7_c_gather(&x[0] if x.shape[0] else NULL, &y[0] if y.shape[0] else NULL, x.shape[0],
                          &f[0] if f.shape[0] else NULL, &s[0] if s.shape[0] else NULL,
                          &c[0] if c.shape[0] else NULL, &o[0] if o.shape[0] else NULL, s.shape[0],
                          &r[0] if r.shape[0] else NULL, r.shape[0])
    sizes = _p7_view(out.sizes)
    width = np.asarray(table["x"]).dtype
    return {"x": _p7_coordinates(out.x, width == np.int64), "y": _p7_coordinates(out.y, width == np.int64),
            "sizes": sizes, "starts": p7_starts(sizes), "cell": _p7_view(out.cell), "owner": _p7_view(out.owner)}


cdef class P7Rows:
    """Native decisions over a retained merge audit, independent of its index lifetime."""
    cdef CP7Rows* _rows
    cdef object _audit

    def __cinit__(self, HierMergeAudit audit, cells):
        self._rows = NULL
        self._audit = audit
        cdef const int64_t[::1] c = _p7_i64(cells)
        with nogil:
            self._rows = new CP7Rows(deref(audit._impl), &c[0] if c.shape[0] else NULL, c.shape[0])

    def __dealloc__(self):
        if self._rows != NULL:
            del self._rows

    def clean(self, bint dirty=False):
        """The audit's clean or dirty row ids, in stored order."""
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.clean(dirty)
        return _p7_view(out)

    def present(self, rows):
        """Positive-area stored rows, excluding absent rows."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.present(&r[0] if r.shape[0] else NULL, r.shape[0])
        return _p7_view(out)

    def mask(self, rows):
        """A full audit-row membership mask."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.mask(&r[0] if r.shape[0] else NULL, r.shape[0])
        return _p7_mask(out)

    def measures(self, rows):
        """The width and height of each stored row."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.measures(&r[0] if r.shape[0] else NULL, r.shape[0])
        got = _p7_view(out)
        return got[:r.shape[0]], got[r.shape[0]:]

    def images(self, rows):
        """The selected rows' placed image count."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef int64_t out
        with nogil:
            out = self._rows.images(&r[0] if r.shape[0] else NULL, r.shape[0])
        return out

    def has_images(self, rows):
        """Whether any selected row has a placed occurrence, without overflowing a sum."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef bint out
        with nogil:
            out = self._rows.has_images(&r[0] if r.shape[0] else NULL, r.shape[0])
        return out

    def join_flags(self, rows, pieces):
        """Stored and flat memberships for a union of separately related operands."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        bits = np.ascontiguousarray(pieces, dtype=np.uint8).reshape(len(pieces), len(rows))
        cdef const uint8_t[:, ::1] b = bits
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.join_flags(&r[0] if r.shape[0] else NULL, r.shape[0],
                                        &b[0, 0] if b.shape[0] and b.shape[1] else NULL, b.shape[0])
        flags = _p7_mask(out)
        return flags[:r.shape[0]], flags[r.shape[0]:]

    def rectangles(self, rows):
        """Whether every selected row is a rectangle."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef bint out
        with nogil:
            out = self._rows.rectangles(&r[0] if r.shape[0] else NULL, r.shape[0])
        return out

    def lengths_kept(self, rows, window, bint negate=False):
        """Whether any retained rectangle side passes a length window."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        lo, hi, exact = window
        cdef bint hl = lo is not None, hh = hi is not None, inclusive = exact
        cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
        cdef bint out
        with nogil:
            out = self._rows.lengths_kept(&r[0] if r.shape[0] else NULL, r.shape[0],
                                           hl, low, hh, high, inclusive, negate)
        return out

    def shrink_survivors(self, rows, int64_t dx, int64_t dy):
        """Stored rows not eliminated by shrinking a rectangle's shorter side."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._rows.shrink_survivors(&r[0] if r.shape[0] else NULL, r.shape[0], dx, dy)
        return _p7_view(out)

    def max_span(self, rows):
        """Largest selected width or height, or zero for an empty selection."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef int64_t out
        with nogil:
            out = self._rows.max_span(&r[0] if r.shape[0] else NULL, r.shape[0])
        return out

    def squares(self, rows, bint negate=False):
        """Square membership of each stored row."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.squares(&r[0] if r.shape[0] else NULL, r.shape[0], negate)
        return _p7_mask(out)

    def window(self, rows, str which, lo, hi, bint exact=False, bint negate=False):
        """Compare stored measures, refusing contradictory axis classes."""
        cdef int kind = {"min": 0, "max": 1, "width": 2, "height": 3, "area": 4}[which]
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef bint hl = lo is not None, hh = hi is not None
        cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
        cdef cppbool clash = False
        cdef vector[uint8_t] out
        with nogil:
            out = self._rows.window(&r[0] if r.shape[0] else NULL, r.shape[0], kind,
                                    hl, low, hh, high, exact, negate, clash)
        return None if clash else _p7_mask(out)

    def decide(self, rows, bits, int mode=0, bint negate=False, double share=0.5):
        """Classify partial booleans or meetings, with complete twin closure."""
        cdef const int64_t[::1] r = _p7_i64(rows)
        cdef const uint8_t[::1] b = _p7_u8(bits)
        cdef P7Split out
        with nogil:
            out = self._rows.decide(&r[0] if r.shape[0] else NULL, r.shape[0],
                                    &b[0] if b.shape[0] else NULL, b.shape[0], mode, negate, share)
        return _p7_view(out.stored), _p7_view(out.flat), out.refused


cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Variants "davinci::port::p7::Variants":
        vector[int64_t] cell
        vector[int64_t] code
        vector[int64_t] ident
        vector[int64_t] nvid
        vector[uint8_t] ortho
        vector[uint8_t] identity
        vector[uint8_t] exact
        vector[uint8_t] quarter
        vector[uint8_t] mirror
        vector[double] angle
        vector[double] mag
        vector[uint8_t] nonmirror
    P7Variants p7_c_variants "davinci::port::p7::variants"(const int64_t*, const double*, const double*,
                                                          const uint8_t*, int64_t, int64_t) except +
    void p7_c_level_check "davinci::port::p7::level_check"(const int64_t*, int64_t, int64_t,
                                                          const int64_t*, const int64_t*, int64_t, int64_t) except +


cdef object _p7_doubles(vector[double]& got):
    cdef _P7Buffer owner = _P7Buffer.__new__(_P7Buffer)
    owner._doubles = move(got)
    owner._data = owner._doubles.data()
    owner._shape[0] = owner._doubles.size()
    owner._strides[0] = sizeof(double)
    owner._format = b"d"
    return np.asarray(owner)


def p7_variants(dict columns, int64_t n_cells):
    """Classify variant orientations and identities in one native pass."""
    cdef const int64_t[::1] c = _p7_i64(columns["cell"])
    cdef const double[::1] a = np.ascontiguousarray(columns["angle"], dtype=np.float64)
    cdef const double[::1] m = np.ascontiguousarray(columns["mag"], dtype=np.float64)
    cdef const uint8_t[::1] b = _p7_u8(columns["mirror"])
    if c.shape[0] != a.shape[0] or c.shape[0] != m.shape[0] or c.shape[0] != b.shape[0] or n_cells < 0:
        raise ValueError("variant column counts differ")
    cdef P7Variants out
    with nogil:
        out = p7_c_variants(&c[0] if c.shape[0] else NULL, &a[0] if a.shape[0] else NULL,
                            &m[0] if m.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                            c.shape[0], n_cells)
    return {"cell": _p7_view(out.cell), "code": _p7_view(out.code),
            "ortho": _p7_mask(out.ortho), "identity": _p7_mask(out.identity),
            "ident": _p7_view(out.ident), "exact": _p7_mask(out.exact),
            "q": _p7_mask(out.quarter).view(np.uint8), "m": _p7_mask(out.mirror),
            "nvid": _p7_view(out.nvid), "angle": _p7_doubles(out.angle),
            "mag": _p7_doubles(out.mag), "mirror": _p7_mask(out.nonmirror)}


def p7_level_check(dict columns, int64_t n_cells, dict edges, int64_t chosen):
    """Preserve the hierarchy depth, cycle, and top-cell acceptance rules."""
    cdef const int64_t[::1] c = _p7_i64(columns["cell"])
    cdef const int64_t[::1] p = _p7_i64(edges["parent_cell_trans_id"])
    cdef const int64_t[::1] r = _p7_i64(edges["ref_cell_trans_id"])
    if p.shape[0] != r.shape[0] or n_cells < 0:
        raise ValueError("placement edge column counts differ")
    with nogil:
        p7_c_level_check(&c[0] if c.shape[0] else NULL, c.shape[0], n_cells,
                          &p[0] if p.shape[0] else NULL, &r[0] if r.shape[0] else NULL,
                          p.shape[0], chosen)


cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    vector[uint8_t] p7_c_window "davinci::port::p7::window_mask"(const int64_t*, int64_t, bint, int64_t,
                                                               bint, int64_t, bint, bint) except +
    bint p7_c_equal "davinci::port::p7::all_equal"(const int64_t*, int64_t, int64_t) except +
    vector[int64_t] p7_c_edges "davinci::port::p7::edge_variants"(const int64_t*, int64_t, const int64_t*,
                                                                 int64_t, const int64_t*, int64_t, bint) except +
    int64_t p7_c_median "davinci::port::p7::median_box_area"(const int64_t*, const int64_t*, int64_t,
                                                            const int64_t*, const int64_t*, int64_t) except +


def p7_window_mask(values, lo, hi, bint exact=False, bint negate=False):
    """Native integer-window comparisons for deferred-edge decisions."""
    cdef const int64_t[::1] v = _p7_i64(values)
    cdef bint hl = lo is not None, hh = hi is not None
    cdef int64_t low = 0 if lo is None else lo, high = 0 if hi is None else hi
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_window(&v[0] if v.shape[0] else NULL, v.shape[0], hl, low, hh, high, exact, negate)
    return _p7_mask(out)


def p7_all_equal(values, int64_t value):
    """Whether every item of an integer column has the requested value."""
    cdef const int64_t[::1] v = _p7_i64(values)
    cdef bint out
    with nogil:
        out = p7_c_equal(&v[0] if v.shape[0] else NULL, v.shape[0], value)
    return out


def p7_edge_variants(variants, offsets, rows=None, int64_t count=0):
    """Map implicit edge rows through polygon offsets with native binary searches."""
    cdef const int64_t[::1] v = _p7_i64(variants)
    cdef const int64_t[::1] o = _p7_i64(offsets)
    cdef bint implicit = rows is None
    cdef const int64_t[::1] r = _p7_i64([] if rows is None else rows)
    cdef int64_t n = count if implicit else r.shape[0]
    if n < 0:
        raise ValueError("edge count must be nonnegative")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_edges(&v[0] if v.shape[0] else NULL, v.shape[0],
                          &o[0] if o.shape[0] else NULL, o.shape[0],
                          &r[0] if r.shape[0] else NULL, n, implicit)
    return _p7_view(out)


def p7_median_box_area(x, y, starts, sizes):
    """The lower median of stored-row bounding-box areas."""
    cdef const int64_t[::1] a = _p7_i64(x)
    cdef const int64_t[::1] b = _p7_i64(y)
    cdef const int64_t[::1] f = _p7_i64(starts)
    cdef const int64_t[::1] s = _p7_i64(sizes)
    if a.shape[0] != b.shape[0] or f.shape[0] != s.shape[0]:
        raise ValueError("ring column counts differ")
    cdef int64_t out
    with nogil:
        out = p7_c_median(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                           a.shape[0], &f[0] if f.shape[0] else NULL, &s[0] if s.shape[0] else NULL, s.shape[0])
    return out


def p7_constant(int64_t count, int64_t value):
    """A native constant column for top-frame ownership and empty selections."""
    if count < 0:
        raise ValueError("column count must be nonnegative")
    cdef vector[int64_t] out
    with nogil:
        out = vector[int64_t](count, value)
    return _p7_view(out)


cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Stream "davinci::port::p7::Stream":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
    cdef cppclass CP7Zone "davinci::port::p7::Zone":
        CP7Zone(const int64_t*, int64_t, int64_t, int64_t) except +
        vector[uint8_t] meets(const int64_t*, int64_t) except +
        P7Stream select(const int64_t*, const int64_t*, int64_t, const int64_t*,
                        int64_t, const CP7Zone*) except +
    vector[int64_t] p7_c_classify "davinci::port::p7::classified_boxes"(
        const int64_t*, const int64_t*, int64_t, const int64_t*, int64_t, bint, int64_t, int64_t) except +
    vector[int64_t] p7_c_unique "davinci::port::p7::unique_records"(
        const vector[const int64_t*]&, int64_t) except +
    vector[int64_t] p7_c_pack "davinci::port::p7::pack_columns"(
        const vector[const int64_t*]&, int64_t) except +
    vector[int64_t] p7_c_concat "davinci::port::p7::concatenate"(
        const vector[const int64_t*]&, const vector[int64_t]&) except +
    vector[int64_t] p7_c_union "davinci::port::p7::union_rows"(
        const int64_t*, int64_t, const int64_t*, int64_t) except +
    cdef cppclass P7PairTables "davinci::port::p7::PairTables":
        vector[int64_t] first
        vector[int64_t] second
    P7PairTables p7_c_owned_pairs "davinci::port::p7::owned_pairs"(
        const int64_t*, const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_pair_result "davinci::port::p7::pair_result"(
        const int64_t*, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_near_boxes "davinci::port::p7::near_boxes"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t) except +
    int64_t p7_c_owned_count "davinci::port::p7::owned_box_count"(
        const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_grown "davinci::port::p7::grown_boxes"(
        const int64_t*, int64_t, int64_t) except +


def p7_classified_boxes(x, y, sizes, bint sloped=False, int64_t vertices=0, int64_t hollow=0):
    """Stored-order boxes for sloped rings or the route's loose-ring rule."""
    cdef const int64_t[::1] a = _p7_i64(x)
    cdef const int64_t[::1] b = _p7_i64(y)
    cdef const int64_t[::1] s = _p7_i64(sizes)
    if a.shape[0] != b.shape[0]:
        raise ValueError("ring x/y counts differ")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_classify(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                            a.shape[0], &s[0] if s.shape[0] else NULL, s.shape[0], sloped, vertices, hollow)
    return _p7_view(out).reshape(-1, 4)


cdef class P7Zone:
    """Immutable native painted grid; queries and ring gathers release the GIL."""
    cdef CP7Zone* _zone

    def __cinit__(self, boxes, int64_t grow, int64_t grid_side):
        self._zone = NULL
        cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
        with nogil:
            self._zone = new CP7Zone(&b[0, 0] if b.shape[0] else NULL, b.shape[0], grow, grid_side)

    def __dealloc__(self):
        if self._zone != NULL:
            del self._zone

    def meets(self, boxes):
        """Whole-column conservative closed-box intersection queries."""
        cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
        cdef vector[uint8_t] out
        with nogil:
            out = self._zone.meets(&b[0, 0] if b.shape[0] else NULL, b.shape[0])
        return _p7_mask(out)

    def select(self, x, y, sizes, P7Zone also=None):
        """Gather rings meeting either zone, preserving input coordinate widths."""
        cdef const int64_t[::1] a = _p7_i64(x)
        cdef const int64_t[::1] b = _p7_i64(y)
        cdef const int64_t[::1] s = _p7_i64(sizes)
        if a.shape[0] != b.shape[0]:
            raise ValueError("ring x/y counts differ")
        cdef const CP7Zone* other = NULL
        if also is not None:
            other = also._zone
        cdef P7Stream out
        with nogil:
            out = self._zone.select(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                                     a.shape[0], &s[0] if s.shape[0] else NULL, s.shape[0], other)
        return (_p7_coordinates(out.x, np.asarray(x).dtype != np.int32),
                _p7_coordinates(out.y, np.asarray(y).dtype != np.int32), _p7_view(out.sizes))


def p7_unique_records(columns):
    """First occurrence of each placement record, in original row order."""
    owners = [_p7_i64(column) for column in columns]
    if not owners:
        raise ValueError("placement records need columns")
    cdef int64_t n = len(owners[0])
    cdef const int64_t[::1] col
    cdef vector[const int64_t*] pointers
    for owner in owners:
        col = owner
        if col.shape[0] != n:
            raise ValueError("placement record column counts differ")
        pointers.push_back(&col[0] if n else NULL)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_unique(pointers, n)
    return _p7_view(out)


def p7_pack_columns(columns):
    """Interleave complete coordinate columns into a native row-major table."""
    owners = [_p7_i64(column) for column in columns]
    if not owners:
        raise ValueError("column packing needs columns")
    cdef int64_t n = len(owners[0])
    cdef const int64_t[::1] col
    cdef vector[const int64_t*] pointers
    for owner in owners:
        col = owner
        if col.shape[0] != n:
            raise ValueError("packed column counts differ")
        pointers.push_back(&col[0] if n else NULL)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_pack(pointers, n)
    return _p7_view(out).reshape(n, len(owners))


def p7_concat(columns, int width=0, bint wide=True):
    """Concatenate integer columns or fixed-width tables in compiled code."""
    if width < 0:
        raise ValueError("column width must be nonnegative")
    owners = []
    for column in columns:
        arr = np.ascontiguousarray(column, dtype=np.int64)
        if (width and (arr.ndim != 2 or arr.shape[1] != width)) or (not width and arr.ndim != 1):
            raise ValueError("concatenated column dimensions differ")
        owners.append(arr.reshape(-1))
    cdef const int64_t[::1] col
    cdef vector[const int64_t*] pointers
    cdef vector[int64_t] sizes
    for owner in owners:
        col = owner
        pointers.push_back(&col[0] if col.shape[0] else NULL)
        sizes.push_back(col.shape[0])
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_concat(pointers, sizes)
    got = _p7_coordinates(out, wide)
    return got.reshape(-1, width) if width else got


def p7_union_rows(first, second):
    """Sorted union of stored row identifiers."""
    cdef const int64_t[::1] a = _p7_i64(first)
    cdef const int64_t[::1] b = _p7_i64(second)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_union(&a[0] if a.shape[0] else NULL, a.shape[0],
                         &b[0] if b.shape[0] else NULL, b.shape[0])
    return _p7_view(out)


def p7_owned_pairs(first, second, tile):
    """Keep both sides of pairs whose subject midpoint lies in a half-open tile."""
    cdef const int64_t[:, ::1] a = _p7_boxes(first)
    cdef const int64_t[:, ::1] b = _p7_boxes(second)
    cdef const int64_t[::1] t = _p7_i64(tile)
    if a.shape[0] != b.shape[0] or t.shape[0] != 4:
        raise ValueError("pair rows or tile dimensions differ")
    cdef P7PairTables out
    with nogil:
        out = p7_c_owned_pairs(&a[0, 0] if a.shape[0] else NULL, &b[0, 0] if b.shape[0] else NULL,
                               a.shape[0], &t[0])
    return _p7_view(out.first).reshape(-1, 4), _p7_view(out.second).reshape(-1, 4)


def p7_pair_result(first, second, bint wide=True):
    """Convert paired row tables to eight contiguous native coordinate columns."""
    cdef const int64_t[:, ::1] a = _p7_boxes(first)
    cdef const int64_t[:, ::1] b = _p7_boxes(second)
    if a.shape[0] != b.shape[0]:
        raise ValueError("pair row counts differ")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_pair_result(&a[0, 0] if a.shape[0] else NULL,
                               &b[0, 0] if b.shape[0] else NULL, a.shape[0])
    return _p7_coordinates(out, wide).reshape(8, a.shape[0])


def p7_near_boxes(boxes, rows, tile, int64_t halo):
    """Stable row IDs of closed boxes touching a tile grown by a halo."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef const int64_t[::1] r = _p7_i64(rows)
    cdef const int64_t[::1] t = _p7_i64(tile)
    if t.shape[0] != 4:
        raise ValueError("tile must have four coordinates")
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_near_boxes(&b[0, 0] if b.shape[0] else NULL, b.shape[0],
                              &r[0] if r.shape[0] else NULL, r.shape[0], &t[0], halo)
    return _p7_view(out)


def p7_owned_box_count(boxes, tile):
    """Distinct boxes whose origins belong to the half-open tile."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef const int64_t[::1] t = _p7_i64(tile)
    if t.shape[0] != 4:
        raise ValueError("tile must have four coordinates")
    cdef int64_t out
    with nogil:
        out = p7_c_owned_count(&b[0, 0] if b.shape[0] else NULL, b.shape[0], &t[0])
    return out


def p7_grown_boxes(boxes, int64_t grow):
    """Offset all closed-box bounds by an integer margin."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_grown(&b[0, 0] if b.shape[0] else NULL, b.shape[0], grow)
    return _p7_view(out).reshape(-1, 4)


cdef extern from "port/p7/cover.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7TableView "davinci::port::p7::TableView":
        const int64_t* x
        const int64_t* y
        const int64_t* first
        const int64_t* sizes
        const int64_t* cell
        const int64_t* owner
        int64_t vertices
        int64_t rows
    cdef cppclass P7CellResolution "davinci::port::p7::CellResolution":
        P7Rings pieces
        vector[int64_t] flat
        cppbool has_pieces
    cdef cppclass CP7CellCuts "davinci::port::p7::CellCuts":
        CP7CellCuts(uint32_t, const P7TableView&, const int64_t*, int64_t,
                    const P7TableView&, bint) except +
        P7Rings queries
        vector[int64_t] of_row
        vector[int64_t] covered() except +
        P7CellResolution resolve(const uint8_t*, int64_t) except +
        int64_t count()
    vector[uint8_t] p7_c_relation_union "davinci::port::p7::relation_union"(
        const vector[const uint8_t*]&, int64_t) except +
    vector[uint8_t] p7_c_covered_bits "davinci::port::p7::covered_bits"(
        const uint8_t*, int64_t, const int64_t*, int64_t) except +
    bint p7_c_needs_wide "davinci::port::p7::stream_needs_wide"(
        const int64_t*, const int64_t*, int64_t, bint) except +
    bint p7_c_outside "davinci::port::p7::all_outside"(
        const uint8_t*, int64_t, const int64_t*, int64_t) except +
    vector[uint8_t] p7_c_bytes "davinci::port::p7::byte_column"(int64_t, uint8_t) except +
    vector[int64_t] p7_c_bit_rows "davinci::port::p7::bit_rows"(const uint8_t*, int64_t, uint8_t) except +
    bint p7_c_contained "davinci::port::p7::boxes_contained"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_areas "davinci::port::p7::signed_areas"(const P7TableView&) except +
    bint p7_c_has_area "davinci::port::p7::has_placed_area"(
        const P7TableView&, const int64_t*, int64_t) except +
    bint p7_c_flat_share "davinci::port::p7::flat_share_exceeded"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t, double) except +


cdef class _P7Table:
    """Keep all borrowed table columns alive through the native call."""
    cdef object _owners
    cdef P7TableView view

    def __cinit__(self, dict table):
        self._owners = tuple(_p7_i64(table[key]) for key in ("x", "y", "starts", "sizes", "cell", "owner"))
        cdef const int64_t[::1] x = self._owners[0]
        cdef const int64_t[::1] y = self._owners[1]
        cdef const int64_t[::1] f = self._owners[2]
        cdef const int64_t[::1] s = self._owners[3]
        cdef const int64_t[::1] c = self._owners[4]
        cdef const int64_t[::1] o = self._owners[5]
        cdef int64_t n = s.shape[0]
        if x.shape[0] != y.shape[0] or f.shape[0] != n or c.shape[0] != n or o.shape[0] != n:
            raise ValueError("cover table column counts differ")
        self.view.x = &x[0] if x.shape[0] else NULL
        self.view.y = &y[0] if y.shape[0] else NULL
        self.view.first = &f[0] if n else NULL
        self.view.sizes = &s[0] if n else NULL
        self.view.cell = &c[0] if n else NULL
        self.view.owner = &o[0] if n else NULL
        self.view.vertices = x.shape[0]
        self.view.rows = n


cdef object _p7_ring_table(P7Rings& out, bint wide):
    sizes = _p7_view(out.sizes)
    return {"x": _p7_coordinates(out.x, wide), "y": _p7_coordinates(out.y, wide),
            "sizes": sizes, "starts": p7_starts(sizes), "cell": _p7_view(out.cell), "owner": _p7_view(out.owner)}


cdef class P7CellCuts:
    """Compiled per-cell booleans, followed by compiled verification and gathering."""
    cdef CP7CellCuts* _cuts
    cdef bint _wide
    cdef readonly object queries
    cdef readonly object of_row

    def __cinit__(self, uint32_t key, dict table, cut, dict partner, str op):
        self._cuts = NULL
        if op not in ("and", "not"):
            raise ValueError("cell boolean must be and or not")
        cdef _P7Table mine = _P7Table(table)
        cdef _P7Table other = _P7Table(partner)
        cdef const int64_t[::1] r = _p7_i64(cut)
        cdef bint intersect = op == "and"
        self._wide = np.asarray(table["x"]).dtype != np.int32
        with nogil:
            self._cuts = new CP7CellCuts(key, mine.view, &r[0] if r.shape[0] else NULL,
                                         r.shape[0], other.view, intersect)
        self.queries = _p7_ring_table(self._cuts.queries, self._wide)
        self.of_row = _p7_view(self._cuts.of_row)

    def __dealloc__(self):
        if self._cuts != NULL:
            del self._cuts

    def __len__(self):
        return self._cuts.count()

    def covered(self):
        """Original rows covered entirely by their own cell's partner rows."""
        cdef vector[int64_t] out
        with nogil:
            out = self._cuts.covered()
        return _p7_view(out)

    def resolve(self, bits):
        """Gather accepted answers and remaining cut rows after all image tests."""
        cdef const uint8_t[::1] b = _p7_u8(bits)
        cdef P7CellResolution out
        with nogil:
            out = self._cuts.resolve(&b[0] if b.shape[0] else NULL, b.shape[0])
        return (_p7_ring_table(out.pieces, self._wide) if out.has_pieces else None, _p7_view(out.flat))


def p7_relation_union(columns):
    """Reduce whole image-relation columns using the cover route's conservative union rule."""
    owners = [_p7_u8(column) for column in columns]
    if not owners:
        raise ValueError("cover relation needs columns")
    cdef int64_t n = len(owners[0])
    cdef const uint8_t[::1] col
    cdef vector[const uint8_t*] pointers
    for owner in owners:
        col = owner
        if col.shape[0] != n:
            raise ValueError("cover relation column counts differ")
        pointers.push_back(&col[0] if n else NULL)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_relation_union(pointers, n)
    return _p7_mask(out).view(np.uint8)


def p7_byte_column(int64_t count, uint8_t value):
    """A native uint8 constant column; relation bits retain all eight bits."""
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_bytes(count, value)
    return _p7_mask(out).view(np.uint8)


def p7_bit_rows(bits, uint8_t value):
    """Stable stored row positions whose relation byte equals the requested value."""
    cdef const uint8_t[::1] b = _p7_u8(bits)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_bit_rows(&b[0] if b.shape[0] else NULL, b.shape[0], value)
    return _p7_view(out)


def p7_boxes_contained(boxes, own, rows):
    """Whether all query boxes fit their original row boxes, without gathering them in Python."""
    cdef const int64_t[:, ::1] b = _p7_boxes(boxes)
    cdef const int64_t[:, ::1] a = _p7_boxes(own)
    cdef const int64_t[::1] r = _p7_i64(rows)
    if r.shape[0] != b.shape[0]:
        raise ValueError("query boxes and rows differ")
    cdef bint out
    with nogil:
        out = p7_c_contained(&b[0, 0] if b.shape[0] else NULL, b.shape[0],
                             &a[0, 0] if a.shape[0] else NULL, a.shape[0], &r[0] if r.shape[0] else NULL)
    return out


def p7_signed_areas(dict table):
    """Signed shoelace sums over entire stored ring columns, with int64 array semantics."""
    cdef _P7Table t = _P7Table(table)
    cdef vector[int64_t] out
    with nogil:
        out = p7_c_areas(t.view)
    return _p7_view(out)


def p7_has_placed_area(dict table, multiplicity):
    """Whether any stored row has nonzero signed area and a positive placed multiplicity."""
    cdef _P7Table t = _P7Table(table)
    cdef const int64_t[::1] m = _p7_i64(multiplicity)
    cdef bint out
    with nogil:
        out = p7_c_has_area(t.view, &m[0] if m.shape[0] else NULL, m.shape[0])
    return out


def p7_flat_share_exceeded(multiplicity, cells, flat, double share):
    """Compare projected and total image counts using the caller's route share setting."""
    cdef const int64_t[::1] m = _p7_i64(multiplicity)
    cdef const int64_t[::1] c = _p7_i64(cells)
    cdef const int64_t[::1] f = _p7_i64(flat)
    cdef bint out
    with nogil:
        out = p7_c_flat_share(&m[0] if m.shape[0] else NULL, m.shape[0],
                              &c[0] if c.shape[0] else NULL, c.shape[0],
                              &f[0] if f.shape[0] else NULL, f.shape[0], share)
    return out


def p7_covered_bits(bits, rows):
    """Native relation column with completely covered stored rows marked inside."""
    cdef const uint8_t[::1] b = _p7_u8(bits)
    cdef const int64_t[::1] r = _p7_i64(rows)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_covered_bits(&b[0] if b.shape[0] else NULL, b.shape[0],
                                &r[0] if r.shape[0] else NULL, r.shape[0])
    return _p7_mask(out).view(np.uint8)


def p7_all_outside(bits, rows):
    """Whether every selected relation byte is outside or unplaced."""
    cdef const uint8_t[::1] b = _p7_u8(bits)
    cdef const int64_t[::1] r = _p7_i64(rows)
    cdef bint out
    with nogil:
        out = p7_c_outside(&b[0] if b.shape[0] else NULL, b.shape[0],
                           &r[0] if r.shape[0] else NULL, r.shape[0])
    return out


def p7_stream_needs_wide(x, y, bint wide):
    """The cover net export's coordinate-width admission over the complete flat part."""
    cdef const int64_t[::1] a = _p7_i64(x)
    cdef const int64_t[::1] b = _p7_i64(y)
    if a.shape[0] != b.shape[0]:
        raise ValueError("ring x/y counts differ")
    cdef bint out
    with nogil:
        out = p7_c_needs_wide(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL, a.shape[0], wide)
    return out


cdef extern from "port/p7/tiles.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7TilePairs "davinci::port::p7::TilePairs":
        P7PairTables pairs
        int64_t tiles
    cdef cppclass P7TileBatch "davinci::port::p7::TileBatch":
        vector[int64_t] bounds
        vector[int64_t] boxes
        vector[int64_t] near
    cdef cppclass CP7TileCursor "davinci::port::p7::TileCursor":
        CP7TileCursor(CMergeAudit&, const uint8_t*, int64_t, int64_t,
                      const int64_t*, int64_t, bint, int64_t, int64_t,
                      bint, int64_t, int64_t, int64_t) except +
        bint next(P7TileBatch&) except +
        vector[int64_t] gather() except +
        int64_t count() except +
        P7TilePairs check(CPolygonSet&, uint32_t, const CCheckOptions&, bint,
                          int64_t, int64_t, int64_t, bint, CPolygonSet*) except +


cdef class P7TileCursor:
    """A native streaming planner retaining its audit and copying planning columns."""
    cdef CP7TileCursor* _cursor
    cdef object _owner
    cdef bint _partnered
    cdef bint _busy

    def __cinit__(self, HierMergeAudit audit not None, keep, int64_t images, int64_t halo,
                  partners=None, grow=None, int64_t cap=1000000,
                  int64_t cell_halos=8, int64_t grid_side=1024):
        cdef const uint8_t[::1] k = _p7_u8(keep)
        cdef const int64_t[:, ::1] p = _p7_boxes(np.empty((0, 4), dtype=np.int64) if partners is None else partners)
        cdef bint cells = grow is not None
        cdef int64_t g = 0 if grow is None else grow
        self._owner = audit
        self._partnered = partners is not None
        with nogil:
            self._cursor = new CP7TileCursor(deref(audit._impl), &k[0] if k.shape[0] else NULL,
                                            k.shape[0], images, &p[0, 0] if p.shape[0] else NULL,
                                            p.shape[0], self._partnered, halo, cap, cells, g,
                                            cell_halos, grid_side)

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
                _p7_view(out.boxes).reshape(-1, 4), _p7_view(out.near) if self._partnered else None)

    def gather(self):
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
        return _p7_view(out).reshape(-1, 4)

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
              int64_t reach, int64_t sloped_reach, int64_t few_partners, bint wide, Region negative_part=None):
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
        return (_p7_view(out.pairs.first).reshape(-1, 4),
                _p7_view(out.pairs.second).reshape(-1, 4), out.tiles)


cdef extern from "port/p7/frames.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7FrameView "davinci::port::p7::FrameView":
        const void* x
        const void* y
        const int64_t* first
        const int64_t* sizes
        const int64_t* owner
        int64_t vertices
        int64_t rows
        bint wide
    cdef cppclass P7FrameResult "davinci::port::p7::FrameResult":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] first
        vector[int64_t] sizes
        vector[int64_t] owner
        vector[uint8_t] hole
        bint changed
    P7FrameResult p7_c_merge_frames "davinci::port::p7::merge_frames"(
        const P7FrameView&, const int64_t*, const int64_t*, int64_t, int64_t, int64_t) except +
    P7FrameResult p7_c_resolve_frames "davinci::port::p7::resolve_frames"(
        const P7FrameView&, const uint8_t*, int64_t, const int64_t*, int64_t, int64_t, int64_t) except +
    vector[uint8_t] p7_c_ccw "davinci::port::p7::counter_clockwise"(const P7FrameView&) except +


cdef class _P7FrameInput:
    cdef P7FrameView view
    cdef const int32_t[::1] x32, y32
    cdef const int64_t[::1] x64, y64, first, sizes, owner

    def __cinit__(self, x, y, first, sizes, owner=None):
        ax, ay = np.ascontiguousarray(x), np.ascontiguousarray(y)
        if ax.ndim != 1 or ay.ndim != 1 or ax.shape != ay.shape or ax.dtype != ay.dtype:
            raise ValueError("frame coordinate dimensions or widths differ")
        self.view.vertices = ax.shape[0]
        self.view.wide = ax.dtype == np.int64
        if self.view.wide:
            self.x64, self.y64 = ax, ay
            self.view.x = &self.x64[0] if self.view.vertices else NULL
            self.view.y = &self.y64[0] if self.view.vertices else NULL
        elif ax.dtype == np.int32:
            self.x32, self.y32 = ax, ay
            self.view.x = &self.x32[0] if self.view.vertices else NULL
            self.view.y = &self.y32[0] if self.view.vertices else NULL
        else:
            raise ValueError("frame coordinates require int32 or int64")
        self.first, self.sizes = _p7_i64(first), _p7_i64(sizes)
        self.view.rows = self.sizes.shape[0]
        self.owner = _p7_i64(np.empty(self.view.rows, dtype=np.int64) if owner is None else owner)
        if self.first.shape[0] != self.view.rows or self.owner.shape[0] != self.view.rows:
            raise ValueError("frame ring column counts differ")
        self.view.first = &self.first[0] if self.view.rows else NULL
        self.view.sizes = &self.sizes[0] if self.view.rows else NULL
        self.view.owner = &self.owner[0] if self.view.rows else NULL


cdef object _p7_frame_result(P7FrameResult& out, bint wide, bint resolved):
    if not out.changed:
        return None
    x, y = _p7_coordinates(out.x, wide), _p7_coordinates(out.y, wide)
    sizes, owner = _p7_view(out.sizes), _p7_view(out.owner).astype(np.uint32)
    holes = _p7_mask(out.hole).view(np.uint8)
    if resolved:
        return x, y, _p7_view(out.first), sizes, owner, holes
    return x, y, sizes, owner, holes


def p7_merge_frames(x, y, first, sizes, owner, picked, cells, int64_t gap, int64_t limit):
    """Merge whole selected ring columns in separate cell bands and restore their frames."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes, owner)
    cdef const int64_t[::1] p = _p7_i64(picked)
    cdef const int64_t[::1] c = _p7_i64(cells)
    if p.shape[0] != c.shape[0]:
        raise ValueError("one cell per picked frame ring required")
    cdef P7FrameResult out
    with nogil:
        out = p7_c_merge_frames(inp.view, &p[0] if p.shape[0] else NULL,
                                &c[0] if c.shape[0] else NULL, p.shape[0], gap, limit)
    return _p7_frame_result(out, True, False)


def p7_resolve_frames(x, y, first, sizes, owner, chosen, cell_of, int64_t gap, int64_t limit):
    """Resolve selected cells and assemble their kept and merged ring columns natively."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes, owner)
    cdef const uint8_t[::1] c = _p7_u8(chosen)
    cdef const int64_t[::1] v = _p7_i64(cell_of)
    cdef P7FrameResult out
    with nogil:
        out = p7_c_resolve_frames(inp.view, &c[0] if c.shape[0] else NULL, c.shape[0],
                                  &v[0] if v.shape[0] else NULL, v.shape[0], gap, limit)
    return _p7_frame_result(out, inp.view.wide, True)


def p7_counter_clockwise(x, y, first, sizes):
    """Reduce translated shoelace orientations over complete ragged ring columns."""
    cdef _P7FrameInput inp = _P7FrameInput(x, y, first, sizes)
    cdef vector[uint8_t] out
    with nogil:
        out = p7_c_ccw(inp.view)
    return _p7_mask(out).view(np.uint8)


cdef extern from "port/p7/join.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7JoinCarrier "davinci::port::p7::JoinCarrier":
        unique_ptr[CPolygonSet] rows
        unique_ptr[CPolygonSet] merged
        int64_t images
        int64_t operands
    cdef cppclass CP7NearJoin "davinci::port::p7::NearJoin":
        CP7NearJoin(CMergeAudit&, const uint8_t*, int64_t, int64_t, CPolygonSet&, uint32_t,
                     int64_t, int64_t, int64_t, bint, int64_t, int64_t, int64_t) except +
        void add(const int64_t*, const int64_t*, int64_t, const int64_t*, int64_t) except +
        int prepare() except +
        P7JoinCarrier finish() except +


cdef class P7NearJoin:
    """Native deferred-join assembly; the caller streams whole operand columns."""
    cdef CP7NearJoin* _join
    cdef object _owners
    cdef uint32_t _key
    cdef bint _busy

    def __cinit__(self, HierMergeAudit audit not None, keep, int64_t images,
                  Region partner not None, uint32_t key, int64_t reach, int64_t sloped_reach,
                  int64_t cap, bint cells, int64_t cell_halos, int64_t cell_grid, int64_t zone_grid):
        cdef const uint8_t[::1] k = _p7_u8(keep)
        self._owners = audit, partner
        self._key = key
        with nogil:
            self._join = new CP7NearJoin(deref(audit._impl), &k[0] if k.shape[0] else NULL,
                                         k.shape[0], images, deref(partner._impl), key, reach,
                                         sloped_reach, cap, cells, cell_halos, cell_grid, zone_grid)

    def __dealloc__(self):
        del self._join

    def add(self, x, y, sizes):
        """Select and retain an operand's complete columns, without retaining its export."""
        cdef const int64_t[::1] a = _p7_i64(x)
        cdef const int64_t[::1] b = _p7_i64(y)
        cdef const int64_t[::1] s = _p7_i64(sizes)
        if a.shape[0] != b.shape[0]:
            raise ValueError("join coordinate columns differ")
        if self._busy:
            raise ValueError("join is already executing")
        self._busy = True
        try:
            with nogil:
                self._join.add(&a[0] if a.shape[0] else NULL, &b[0] if b.shape[0] else NULL,
                                a.shape[0], &s[0] if s.shape[0] else NULL, s.shape[0])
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


cdef extern from "port/p7/cover.hpp" namespace "davinci::port::p7" nogil:
    bint p7_c_coordinates_fit "davinci::port::p7::coordinates_fit"(
        const int64_t*, const int64_t*, int64_t, int64_t, int64_t) except +


def p7_coordinates_fit(x, y, int64_t lo, int64_t hi):
    """Check the closed output-width range over both complete coordinate columns."""
    cdef const int64_t[::1] a = _p7_i64(x)
    cdef const int64_t[::1] b = _p7_i64(y)
    if a.shape[0] != b.shape[0]:
        raise ValueError("coordinate columns differ")
    cdef bint out
    with nogil:
        out = p7_c_coordinates_fit(&a[0] if a.shape[0] else NULL,
                                   &b[0] if b.shape[0] else NULL, a.shape[0], lo, hi)
    return bool(out)


cdef extern from "port/p7/measures.hpp" namespace "davinci::port::p7" nogil:
    string p7_c_signed_area "davinci::port::p7::signed_area"(
        const vector[CPolygonSet*]&, const vector[int64_t]&) except +
    bint p7_c_signed_windows "davinci::port::p7::signed_windows"(
        const vector[CPolygonSet*]&, const vector[int64_t]&, const CWindowGrid&, vector[int64_t]&) except +


cdef class _P7SignedRegions:
    cdef object owners
    cdef vector[CPolygonSet*] regions
    cdef vector[int64_t] signs

    def __cinit__(self, terms):
        self.owners = tuple(terms)
        cdef Region region
        for item, sign in self.owners:
            if not isinstance(item, Region):
                raise TypeError("signed parts require region handles")
            region = item
            self.regions.push_back(region._impl.get())
            self.signs.push_back(sign)


def p7_signed_area(terms):
    """Reduce signed exact part areas in C++, returning a small arbitrary-width scalar."""
    cdef _P7SignedRegions parts = _P7SignedRegions(terms)
    cdef string out
    with nogil:
        out = p7_c_signed_area(parts.regions, parts.signs)
    return None if out.empty() else int(<bytes>out)


def p7_signed_windows(terms, origin, count, size, step):
    """Measure and accumulate signed part windows in one released-GIL native call."""
    cdef _P7SignedRegions parts = _P7SignedRegions(terms)
    cdef CWindowGrid grid
    cdef vector[int64_t] out
    cdef bint answered
    grid.ox, grid.oy = int(origin[0]), int(origin[1])
    grid.nx, grid.ny = int(count[0]), int(count[1])
    grid.sw, grid.sh = int(size[0]), int(size[1])
    grid.px, grid.py = int(step[0]), int(step[1])
    with nogil:
        answered = p7_c_signed_windows(parts.regions, parts.signs, grid, out)
    return _p7_view(out).reshape(grid.nx, grid.ny) if answered else None
