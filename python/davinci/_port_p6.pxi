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
# 1.3.0 port area p6: bindings of src/kernel/port/p6/ (empty until the area adds them).

cdef extern from "port/p6/density.hpp" namespace "davinci::port::p6":
    cdef cppclass CP6DensityOptions "davinci::port::p6::DensityOptions":
        int64_t sw, sh, px, py, ox, oy, nx, ny
        cppbool origin, count, ignore, inverse, raw
        int bits
        string lo, hi
    cdef cppclass CP6DensityResult "davinci::port::p6::DensityResult":
        unique_ptr[CPolygonSet] windows
        vector[int64_t] numerator, denominator
    CP6DensityResult p6_density "davinci::port::p6::density"(
        CPolygonSet&, CPolygonSet*, const CP6DensityOptions&,
        CPolygonSet*, CPolygonSet*) except + nogil
    vector[uint64_t] p6_stats "davinci::port::p6::stats"(cppbool) except +


def port_p6_density(Region source, boundary, size, step, origin, count,
                    lo, hi, bint ignore=False, bint inverse=False, int bits=64,
                    other=None, overlap=None):
    """Scan a native region; return the windows and measurement columns."""
    cdef CP6DensityOptions o
    o.sw, o.sh = size
    o.px, o.py = step
    o.origin = origin is not None
    if o.origin:
        o.ox, o.oy = origin
    o.count = count is not None
    if o.count:
        o.nx, o.ny = count
    o.lo = b'' if lo is None else str(lo).encode()
    o.hi = b'' if hi is None else str(hi).encode()
    o.ignore, o.inverse, o.bits = ignore, inverse, bits
    cdef CPolygonSet* b = NULL
    if boundary is not None:
        b = (<Region>boundary)._impl.get()
    cdef CPolygonSet* a = NULL
    cdef CPolygonSet* s = NULL
    if other is not None:
        a = (<Region>other)._impl.get()
    if overlap is not None:
        s = (<Region>overlap)._impl.get()
    cdef CP6DensityResult result
    with nogil:
        result = p6_density(source._impl.get()[0], b, o, a, s)
    return (Region.wrap(move(result.windows), source.layer_key),
            _copy64(result.numerator), _copy64(result.denominator))


def port_p6_stats(bint reset=False):
    """Native scan counts, for route verification: [scans, rectilinear copies]."""
    return list(p6_stats(reset))

cdef extern from "port/p6/fill.hpp" namespace "davinci::port::p6":
    cdef cppclass CP6FillOptions "davinci::port::p6::FillOptions":
        int64_t x0, y0, x1, y1, mx, my, rx, ry, cx, cy, ox, oy
        int64_t bx0, by0, bx1, by1
        cppbool fixed, multi, left, initial_box
        int bits
    cdef cppclass CP6FillResult "davinci::port::p6::FillResult":
        unique_ptr[CPolygonSet] placed, remaining
    CP6FillResult p6_fill "davinci::port::p6::fill"(
        CPolygonSet&, CPolygonSet*, const CP6FillOptions&, CPolygonSet*) except + nogil
    vector[uint64_t] p6_fill_stats "davinci::port::p6::fill_stats"(cppbool) except +


def port_p6_fill(Region source, exclude, box, grown, rs, cs, origin,
                 bint multi=False, bint left=False, int bits=64, remainder_rows=None, initial_box=None):
    """Compute all fill placements and the optional remainder in C++."""
    cdef CP6FillOptions o
    o.x0, o.y0, o.x1, o.y1 = box
    o.mx, o.my = o.x0 - grown[0], o.y0 - grown[1]
    o.rx, o.ry = rs
    o.cx, o.cy = cs
    o.fixed = origin is not None
    if o.fixed:
        o.ox, o.oy = origin
    o.multi, o.left, o.bits = multi, left, bits
    o.initial_box = initial_box is not None
    if o.initial_box:
        o.bx0, o.by0, o.bx1, o.by1 = initial_box
    cdef CPolygonSet* e = NULL
    if exclude is not None:
        e = (<Region>exclude)._impl.get()
    cdef CPolygonSet* rows = NULL
    if remainder_rows is not None:
        rows = (<Region>remainder_rows)._impl.get()
    cdef CP6FillResult result
    with nogil:
        result = p6_fill(source._impl.get()[0], e, o, rows)
    remaining = Region.wrap(move(result.remaining), source.layer_key) if left else None
    return Region.wrap(move(result.placed), source.layer_key), remaining


def port_p6_fill_stats(bint reset=False):
    """Native fill counts, for route verification."""
    return list(p6_fill_stats(reset))

cdef extern from "port/p6/notes.hpp" namespace "davinci::port::p6":
    string p6_fixed3 "davinci::port::p6::fixed3"(const string&, const string&) except + nogil
    vector[int64_t] p6_boxes "davinci::port::p6::polygon_boxes"(
        const int64_t*, const int64_t*, const int64_t*, const int64_t*, int64_t) except + nogil
    vector[string] p6_local_notes "davinci::port::p6::local_notes"(
        const double*, const double*, const double*, const double*, const double*,
        const int64_t*, const int64_t*, const int64_t*, const int64_t*,
        int64_t, int64_t) except + nogil
    vector[string] p6_global_notes "davinci::port::p6::global_notes"(
        double, double, double, double, double, double, double, double, cppbool) except + nogil


def port_p6_fixed3(numerator, denominator):
    """Format one exact scalar with three decimal places."""
    cdef string n = str(numerator).encode(), d = str(denominator).encode()
    cdef string out
    with nogil:
        out = p6_fixed3(n, d)
    return out.decode()


def port_p6_boxes(arrays):
    """Reduce report polygon bounds in a compiled column pass."""
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef const int64_t* r = _i64_ptr(arrays[1], keep, &dummy)
    cdef const int64_t* v = _i64_ptr(arrays[2], keep, &dummy)
    cdef const int64_t* x = _i64_ptr(arrays[3], keep, &dummy)
    cdef const int64_t* y = _i64_ptr(arrays[4], keep, &dummy)
    cdef int64_t count = max(0, len(arrays[1]) - 1)
    cdef vector[int64_t] out
    with nogil:
        out = p6_boxes(r, v, x, y, count)
    rows = _copy64(out).reshape(4, count)
    return rows[0], rows[1], rows[2], rows[3]


cdef const double* _p6_double_ptr(object column, list keep, double* dummy) except NULL:
    cdef object array = np.ascontiguousarray(column, dtype=np.float64)
    cdef const double[::1] view = array
    keep.append(array)
    return &view[0] if view.shape[0] else dummy


def port_p6_local_notes(columns, boxes, int64_t dbu):
    """Format all local marker notes without Python row arithmetic."""
    cdef list keep = []
    cdef double d = 0
    cdef int64_t i = 0
    cdef const double* num = _p6_double_ptr(columns[0], keep, &d)
    cdef const double* den = _p6_double_ptr(columns[1], keep, &d)
    cdef const double* lo = _p6_double_ptr(columns[2], keep, &d)
    cdef const double* hi = _p6_double_ptr(columns[3], keep, &d)
    cdef const double* mode = _p6_double_ptr(columns[4], keep, &d)
    cdef const int64_t* x1 = _i64_ptr(boxes[0], keep, &i)
    cdef const int64_t* y1 = _i64_ptr(boxes[1], keep, &i)
    cdef const int64_t* x2 = _i64_ptr(boxes[2], keep, &i)
    cdef const int64_t* y2 = _i64_ptr(boxes[3], keep, &i)
    cdef int64_t count = len(columns[0])
    if any(len(c) != count for c in (*columns, *boxes)):
        raise ValueError("density note columns have different lengths")
    cdef vector[string] out
    with nogil:
        out = p6_local_notes(num, den, lo, hi, mode, x1, y1, x2, y2, count, dbu)
    return np.asarray([s.decode() for s in out], dtype=str).reshape(count, 8)


def port_p6_global_notes(bbox, double chip, double layer, double ratio,
                         double limit, bint minimum):
    """Format one global density marker's scalar values."""
    cdef double x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3]
    cdef vector[string] out
    with nogil:
        out = p6_global_notes(x1, y1, x2, y2, chip, layer, ratio, limit, minimum)
    return [s.decode() for s in out]
