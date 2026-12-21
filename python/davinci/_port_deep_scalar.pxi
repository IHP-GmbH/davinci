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
"""Column admission and scalar command bindings for deep hierarchy operations."""

from cpython.buffer cimport PyBUF_WRITABLE
from cpython.memoryview cimport PyMemoryView_GET_BUFFER
from ._kernel cimport ColumnKind


cdef extern from "hierarchy/deep_scalar.hpp" namespace "davinci::hierarchy" nogil:
    cppclass DeepColumnInput:
        void bind(const TypedSpan&, ColumnKind) except +
        const void* data
        cpp_bool writable

    cppclass WeightedScalarRows:
        void assign(const void*, const void*, ColumnKind, size_t, const void*, size_t) except +
        DeepScalarResult total() except +

    enum class RingLengthError:
        Valid
        Rows
        Vertices

    cppclass ProjectionBytes:
        int64_t high
        uint64_t low

    void widen_cell_ids(const vector[uint32_t]&, int64_t*) noexcept
    RingLengthError ring_length_error(size_t, size_t, size_t, size_t, size_t) noexcept
    double projection_extent(double) noexcept
    ProjectionBytes projection_bytes(uint64_t, uint64_t, int, int) noexcept
    vector[int64_t] c_scalar_row_measures "davinci::hierarchy::scalar_row_measures"[T](
        const T*, const T*, size_t, const int64_t*, const int64_t*, size_t, ScalarOperation) except +


cdef class _DeepPinned:
    cdef DeepColumnInput column
    cdef _PinnedColumn source
    cdef Py_ssize_t count, width
    cdef bytes code
    cdef readonly object dtype
    cdef char empty

    @property
    def shape(self):
        return (self.count,)

    @property
    def ndim(self):
        return 1

    @property
    def size(self):
        return self.count

    def __getbuffer__(self, Py_buffer* buf, int flags):
        if flags & PyBUF_WRITABLE and not self.column.writable:
            raise BufferError("column is read-only")
        buf.buf = <void*>self.column.data if self.count else <void*>&self.empty
        buf.obj = self
        buf.len = self.count * self.width
        buf.readonly = not self.column.writable
        buf.itemsize = self.width
        buf.format = self.code
        buf.ndim = 1
        buf.shape = &self.count
        buf.strides = &self.width
        buf.suboffsets = NULL
        buf.internal = NULL


cdef dict _deep_kinds = {_np.dtype(t): i for i, t in enumerate(_export_types)}


cdef object _deep_column(object value, object dtype=None):
    """Pin native inputs. External sequences and array casts use the public coercion."""
    if not isinstance(value, _PinnedColumn):
        return _np.ascontiguousarray(value, dtype=dtype)
    cdef _PinnedColumn token = value
    cdef ColumnKind original = token.span.kind()
    cdef _DeepPinned arg = _DeepPinned.__new__(_DeepPinned)
    cdef int requested = <int>original
    if dtype is not None:
        requested = _deep_kinds.get(_np.dtype(dtype), -1)
    # External unusual dtypes and float-to-integer casts follow NumPy's
    # overflow, warning and conversion protocol after admitting the source.
    cdef bint external_cast = requested < 0 or (
        original == ColumnKind.Float64 and requested not in
        (<int>ColumnKind.Float64, <int>ColumnKind.Bool))
    if external_cast:
        requested = <int>original
    arg.source = token
    arg.column.bind(token.span, <ColumnKind>requested)
    arg.dtype = _np.dtype(_export_types[requested])
    arg.code = _export_codes[requested]
    arg.count = token.span.length()
    arg.width = arg.dtype.itemsize
    if external_cast:
        return _np.ascontiguousarray(arg, dtype=dtype)
    return arg


cdef object _aligned_deep_argument(object arg):
    if isinstance(arg, _np.ndarray) and not arg.flags.aligned:
        return arg.copy()
    return arg


def native_ring_measures(x, y, starts, sizes):
    """Batch doubled areas through the existing checked native row kernel."""
    xa, ya = _deep_column(x), _deep_column(y)
    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size or xa.dtype != ya.dtype:
        raise ValueError("row-measure coordinate columns differ")
    cdef const int64_t[::1] ss = _aligned_deep_argument(_deep_column(starts, _np.int64))
    cdef const int64_t[::1] nn = _aligned_deep_argument(_deep_column(sizes, _np.int64))
    if ss.shape[0] != nn.shape[0]:
        raise ValueError("row-measure windows differ in length")
    cdef size_t rows = nn.shape[0], vertices = xa.size
    cdef const int64_t* sp = &ss[0] if rows else NULL
    cdef const int64_t* nptr = &nn[0] if rows else NULL
    cdef const int32_t[::1] xx32, yy32
    cdef const int64_t[::1] xx64, yy64
    cdef const int32_t* xp32 = NULL
    cdef const int32_t* yp32 = NULL
    cdef const int64_t* xp64 = NULL
    cdef const int64_t* yp64 = NULL
    cdef vector[int64_t] answer
    if xa.dtype == _np.int32:
        xx32, yy32 = _aligned_deep_argument(xa), _aligned_deep_argument(ya)
        if vertices:
            xp32, yp32 = &xx32[0], &yy32[0]
        with nogil:
            answer = c_scalar_row_measures[int32_t](xp32, yp32, vertices, sp, nptr, rows, ScalarOperation.Area)
    elif xa.dtype == _np.int64:
        xx64, yy64 = _aligned_deep_argument(xa), _aligned_deep_argument(ya)
        if vertices:
            xp64, yp64 = &xx64[0], &yy64[0]
        with nogil:
            answer = c_scalar_row_measures[int64_t](xp64, yp64, vertices, sp, nptr, rows, ScalarOperation.Area)
    else:
        raise TypeError("row measures need int32 or int64 coordinates")
    return _export_tree_column(take_tree_column[int64_t](answer))


def native_weighted_total(measures, cells, weights):
    """Reduce checked weighted rows, retaining the exact or fractional scalar."""
    cdef const int64_t[::1] mm = _deep_column(measures, _np.int64)
    owners = _deep_column(cells)
    if owners.dtype.kind not in "iuO":
        # Sequence coercion reports errors on the caller's original scalars.
        owners = _deep_column(cells if type(cells) in (list, tuple) else owners, _np.uint32)
    if owners.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {owners.ndim})")
    cdef const double[::1] ww = _deep_column(weights, _np.float64)
    if mm.shape[0] != owners.size:
        raise ValueError("weighted rows differ in length")
    if owners.dtype.kind == "O":
        import operator
        ids = _np.frompyfunc(operator.index, 1, 1)(owners.copy())
        if ids.size and (ids.min() < 0 or ids.max() > 4294967295):
            raise ValueError("weighted cell outside plan")
        owners = _np.ascontiguousarray(ids, dtype=_np.uint32)
    elif type(owners) is _np.ndarray:
        # A weight converter may have changed the earlier array's strides.
        owners = _np.ascontiguousarray(owners, dtype=owners.dtype.newbyteorder("="))
    owner_view = memoryview(owners)
    cdef Py_buffer* cc = PyMemoryView_GET_BUFFER(owner_view)
    cdef WeightedScalarRows snapshot
    snapshot.assign(&mm[0] if mm.shape[0] else NULL, cc.buf, <ColumnKind><int>_deep_kinds[owners.dtype], mm.shape[0],
                    &ww[0] if ww.shape[0] else NULL, ww.shape[0])
    cdef DeepScalarResult answer
    with nogil:
        answer = snapshot.total()
    return int(answer.integer_text.decode("ascii")) if not answer.integer_text.empty() else int(answer.value)


cdef WindowSet* _window_set(boxes) except NULL:
    """Closed boxes as a new ``WindowSet`` (the caller deletes it).

    ``boxes`` is anything numpy reads as ``(k, 4)`` integers ``x0, y0, x1,
    y1`` (k may be 0); a box past int64 raises OverflowError, any other shape
    ValueError. The set copies the boxes (32 B each) and indexes them.
    """
    cdef const int64_t[::1] flat
    cdef size_t n
    if isinstance(boxes, _PinnedColumn):
        flat = _deep_column(boxes, _np.int64)
        n = flat.shape[0]
        if n % 4:
            raise ValueError(f"cannot reshape array of size {n} into shape (4)")
    else:
        arr = _np.asarray(boxes, dtype=_np.int64).reshape(-1, 4)
        flat = _aligned_deep_argument(_np.ascontiguousarray(arr)).reshape(-1)
        n = flat.shape[0]
    return new WindowSet(<const CoordBox*>&flat[0] if n else NULL, n // 4)


cdef object _u32_as_i64(const vector[uint32_t]& v):
    """Export one fresh int64 index column."""
    out = _np.empty(v.size(), dtype=_np.int64)
    cdef int64_t[::1] target = out
    if v.size():
        widen_cell_ids(v, &target[0])
    return out


def _check_projection(double extent, uint64_t rings, uint64_t vertices,
                      int coordinate_bytes, dict limits):
    """Refuse a projection the route cannot hold exactly, before allocating.

    Parameters
    ----------
    extent : float
        ``LayerExpansion::extent_bound()``: a bound on every coordinate and
        intermediate value the flatten forms.
    rings, vertices : int
        The planned answer's size (already checked to fit 63 bits).
    coordinate_bytes : int
        4 on an int32 run, 8 on an int64 one.
    limits : dict
        ``coordinate`` (the largest magnitude the width holds) and
        ``budget`` (bytes the answer may take; -1 for no limit).

    Raises
    ------
    OverflowError
        When the bound -- grown by a relative 2**-40 and two dbu for its own
        float rounding -- passes the coordinate limit, or is not a number.
    MemoryError
        When the answer's bytes pass the budget.

    Notes
    -----
    THE CORE HAS ALREADY REFUSED a bound past the run's width (every
    flatten, ``LayerExpansion``'s constructor); the limit here is the
    caller's own and may be tighter -- the C++ route's +-2**60 on an int64
    run. ``limits`` without ``coordinate`` checks the budget alone.

    The footprint includes both coordinate columns and the per-ring int64
    columns. Its products and sum are exact even beyond int64.
    """
    coordinate = limits.get("coordinate")
    if coordinate is not None and not projection_extent(extent) <= coordinate:
        raise OverflowError(
            f"project: the flat projection may reach |coordinate| "
            f"{extent:.6g}, past the run width's {coordinate:.6g}")
    fields = limits.get("ring_columns", 1)
    cdef ProjectionBytes count
    cdef object high, needed
    if type(fields) is int and -2147483648 <= fields <= 2147483647:
        count = projection_bytes(rings, vertices, coordinate_bytes, fields)
        high = count.high
        needed = (high << 64) + count.low
    else:
        # Callers may provide an unbounded integer or custom numeric policy.
        # Its multiplication and addition hooks run before the budget lookup.
        needed = 2 * int(vertices) * coordinate_bytes + 8 * int(rings) * fields
    if 0 <= limits["budget"] < needed:
        raise MemoryError(
            f"flatten: the flat projection takes {needed} bytes, over the "
            f"budget of {limits['budget']}")


cdef void _ring_lengths(object what, size_t nx, size_t ny, size_t starts, size_t sizes, size_t owners) except *:
    cdef RingLengthError error = ring_length_error(nx, ny, starts, sizes, owners)
    if error == RingLengthError.Rows:
        raise ValueError(f"{what}: start, size and owner need one entry per ring")
    if error == RingLengthError.Vertices:
        raise ValueError(f"{what}: x and y hold {nx} and {ny} vertices")


def _ring_columns(x, y, start, size, owner_variant, what):
    """One layer's ring columns in the types the core reads, lengths checked.

    Returns
    -------
    tuple of contiguous columns
        ``(x, y, start, size, owner_variant)``: x and y contiguous at one
        width, int64 start and size, uint32 owners -- views where the
        caller's columns already are that. Native handles retain their read pins.

    Raises
    ------
    ValueError
        For x and y of two lengths, or start / size / owners not one per
        ring.

    Notes
    -----
    ONLY THE LENGTHS HERE. Each ring's window (start, size) and owner are
    checked in the core, ring by ring and without forming start + size,
    which wraps in int64 for a crafted pair near 2**62: the check here
    once did exactly that, passed, and the walk read 2**62 elements past
    the columns (review finding B1).
    """
    x = _deep_column(x)
    y = _deep_column(y, x.dtype)
    start = _deep_column(start, _np.int64)
    size = _deep_column(size, _np.int64)
    owner_variant = _deep_column(owner_variant, _np.uint32)
    _ring_lengths(what, x.shape[0], y.shape[0], start.shape[0], size.shape[0], owner_variant.shape[0])
    return x, y, start, size, owner_variant


def _deep_ring_inputs(*args):
    """Keep any alignment copies alive for the full native command."""
    x, y, start, size, owners = _ring_columns(*args)
    return (_aligned_deep_argument(x), _aligned_deep_argument(y), _aligned_deep_argument(start),
            _aligned_deep_argument(size), _aligned_deep_argument(owners))
