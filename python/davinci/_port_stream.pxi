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
"""Borrow integer columns for the ring-stream admission reductions."""

from cpython.buffer cimport PyBUF_SIMPLE, PyBUF_STRIDES, PyObject_GetBuffer, PyBuffer_Release
from libc.stddef cimport ptrdiff_t


cdef StridedColumn _stream_column(Py_buffer* buf) noexcept nogil:
    cdef StridedColumn column
    column.data = <const unsigned char*>buf.buf
    column.stride = buf.strides[0]
    column.count = buf.shape[0]
    return column


cdef Result _stream_column_range(object column, Field field):
    cdef Py_buffer buf
    cdef Result result
    if column.itemsize != 8 or not column.size:
        result.failure = Failure.none
        return result
    cdef bint is_unsigned = column.dtype.kind == 'u'
    cdef bint swapped = not column.dtype.isnative
    PyObject_GetBuffer(column, &buf, PyBUF_STRIDES)
    try:
        with nogil:
            result = check_range(_stream_column(&buf), field, is_unsigned, swapped)
    finally:
        PyBuffer_Release(&buf)
    return result


cdef Result _stream_range(object xs, object ys):
    cdef Result result = _stream_column_range(xs, Field.x)
    if result.failure == Failure.none:
        return _stream_column_range(ys, Field.y)
    return result


cdef SizeColumn _stream_sizes(Py_buffer* buf) noexcept nogil:
    # Callers materialize native, contiguous int64. Count every dimension
    # here: several entry points validate the sum before acquiring a 1-D view.
    cdef SizeColumn column
    column.data = <const int64_t*>buf.buf
    column.count = buf.len // sizeof(int64_t)
    return column


cdef void _stream_exact_sizes(object sizes, int64_t n) except *:
    cdef Py_buffer buf
    cdef Result result
    PyObject_GetBuffer(sizes, &buf, PyBUF_SIMPLE)
    try:
        with nogil:
            result = check_sizes(_stream_sizes(&buf), n)
    finally:
        PyBuffer_Release(&buf)
    if result.failure == Failure.negative_size:
        raise ValueError("ring stream: a ring size is negative")
    if result.failure == Failure.large_size:
        raise ValueError(f"ring stream: a ring of {result.low} vertices, the columns hold {n}")
    if result.failure == Failure.total:
        total = (int(result.high) << 64) + int(result.low)
        raise ValueError(f"ring stream: sizes add up to {total} vertices, the columns hold {n}")


cdef bint _stream_tiles(object sizes, int64_t nx, int64_t ny) except *:
    cdef Py_buffer buf
    PyObject_GetBuffer(sizes, &buf, PyBUF_SIMPLE)
    try:
        with nogil:
            return tiles(_stream_sizes(&buf), nx, ny)
    finally:
        PyBuffer_Release(&buf)


cdef object _stream_mirrors(object mirrors):
    column = np.asarray(mirrors)
    if column.ndim > 1 or column.dtype.kind not in 'biuf' or column.itemsize > 8:
        # Object comparisons can execute Python, and other foreign dtypes
        # have NumPy-specific comparison results and exceptions.
        return np.ascontiguousarray(column != 0, dtype=np.uint8)
    if not column.ndim:
        column = column.reshape(1)
    out = np.empty(column.size, dtype=np.uint8)
    if not column.size:
        return out
    cdef uint8_t[::1] flags = out
    cdef uint8_t* dest = &flags[0]
    cdef int width = column.itemsize
    cdef bint floating = column.dtype.kind == 'f'
    cdef bint swapped = not column.dtype.isnative
    cdef Py_buffer buf
    PyObject_GetBuffer(column, &buf, PyBUF_STRIDES)
    try:
        with nogil:
            mirror_flags(_stream_column(&buf), width, floating, swapped, dest)
    finally:
        PyBuffer_Release(&buf)
    return out
