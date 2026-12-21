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
"""Checked ring columns shared by membership and exact geometry commands."""


cdef class _PredicateRings:
    pass


cdef void _bind_predicate_input(_StreamInput source) except *:
    if source.raw is None:
        return
    if source.raw.size:
        source.bind_array()
    else:
        # Empty external columns still undergo their dtype-specific cast at
        # the original admission step. No buffer format is needed to read zero words.
        source.dtype = source.raw.dtype
        source.column.writable = source.raw.flags.writeable
        source.column.width = source.dtype.itemsize


cdef _PredicateRings _predicate_rings(x, y, sizes, bint writable=False, bint borrow=True):
    cdef _RingInputs cols = _RingInputs.__new__(_RingInputs)
    cols.xi = _stream_input("x", x, True, True)
    cols.yi = _stream_input("y", y, True, True)
    cols.si = _stream_input("sizes", sizes, True, True)
    _ring_dimensions(cols, False)
    _bind_predicate_input(cols.xi)
    _bind_predicate_input(cols.yi)
    _bind_predicate_input(cols.si)
    cdef _PredicateRings rings = _PredicateRings.__new__(_PredicateRings)
    cdef Result bounds, totals
    if cols.xi.retyped or cols.yi.retyped:
        _ring_range(cols)
        cols.xi.cast_coordinate(np.int64)
        cols.yi.cast_coordinate(np.int64)
    cdef bint borrow_x = borrow and cols.xi.token is not None and not cols.xi.column.writable
    cdef bint borrow_y = borrow and cols.yi.token is not None and not cols.yi.column.writable
    if borrow_x or borrow_y:
        rings.pins = cols.xi if borrow_x else None, cols.yi if borrow_y else None
    with nogil:
        rings.x.assign(cols.xi.column, borrow_x)
        rings.y.assign(cols.yi.column, borrow_y)
        bounds = rings.x.range(Field.x)
        if bounds.failure == Failure.none:
            bounds = rings.y.range(Field.y)
    _range_error(bounds)
    cols.si.empty_cast(np.int64)
    with nogil:
        rings.counts.assign(cols.si.column, False)
        totals = rings.counts.sizes(cols.vertices)
    _ring_size_error(totals, cols.vertices)
    cols.xi.empty_cast(np.int64)
    cols.yi.empty_cast(np.int64)
    cols.xi.consumer_view(False, False, writable and cols.xi.token is None)
    cols.yi.consumer_view(False, False, writable and cols.yi.token is None)
    if writable and cols.si.token is None and cols.si.readonly_i64():
        raise ValueError("buffer source array is read-only")
    return rings


cdef class _PredicateArgument:
    cdef void freeze(self, bint borrow=False) except *:
        cdef bint readonly
        if self.borrowed is not None:
            readonly = borrow and self.borrowed.token is not None and not self.borrowed.column.writable
            if readonly:
                self.pin = self.borrowed
            with nogil:
                self.words.assign(self.borrowed.column, readonly)
            self.borrowed = None


cdef _PredicateArgument _predicate_argument(str name, value):
    cdef _StreamInput src = _stream_input(name, value, True, True)
    _bind_predicate_input(src)
    src.empty_cast(np.int64)
    cdef _PredicateArgument arg = _PredicateArgument.__new__(_PredicateArgument)
    # The original conversion borrowed contiguous native i8 and u8 until
    # all arguments were converted. Other widths were copied immediately.
    arg.borrowed = src
    if (src.column.width != 8 or src.column.swapped or
            (src.column.count > 1 and src.column.stride != 8)):
        arg.freeze()
    return arg


cdef object _predicate_pairs(ax, ay, sa, bx, by, sb, pa, pb, bint native):
    cdef _PredicateArgument xa = _predicate_argument("ax", ax)
    cdef _PredicateArgument ya = _predicate_argument("ay", ay)
    cdef _PredicateArgument na = _predicate_argument("a_sizes", sa)
    cdef _PredicateArgument xb = _predicate_argument("bx", bx)
    cdef _PredicateArgument yb = _predicate_argument("by", by)
    cdef _PredicateArgument nb = _predicate_argument("b_sizes", sb)
    cdef _PredicateArgument ia = _predicate_argument("pair_a", pa)
    cdef _PredicateArgument ib = _predicate_argument("pair_b", pb)
    cdef _PredicateArgument arg
    for arg in (xa, ya, xb, yb):  # loop-ok: four coordinate columns
        arg.freeze(True)
    for arg in (na, nb, ia, ib):  # loop-ok: four count and index columns
        arg.freeze()
    with nogil:
        predicate_check_side(xa.words, ya.words, na.words, True)
        predicate_check_side(xb.words, yb.words, nb.words, False)
    cdef size_t n = ia.words.size()
    if n != ib.words.size():
        raise ValueError("ring pairs: pair_a and pair_b differ in length")
    cdef vector[uint8_t] flags
    cdef uint8_t[::1] view
    cdef uint8_t* dest = NULL
    if native:
        flags.resize(n)
        dest = flags.data()
    else:
        out = np.empty(n, dtype=np.uint8)
        view = out
        if n:
            dest = &view[0]
    if n:
        with nogil:
            c_ring_pairs_sharing_area(xa.words.data(), ya.words.data(), na.words.data(), na.words.size(),
                                      xb.words.data(), yb.words.data(), nb.words.data(), nb.words.size(),
                                      ia.words.data(), ib.words.data(), n, dest)
    return pinned_column_v1(None, take_result(flags)) if native else out
