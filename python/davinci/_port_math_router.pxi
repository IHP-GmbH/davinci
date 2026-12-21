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
"""Argument views and writable result owners for the public math interface."""

from cpython.buffer cimport PyBUF_FORMAT, PyBUF_ND, PyBUF_STRIDES, PyObject_CheckBuffer
from cython cimport boundscheck
from libc.stdint cimport uintptr_t


cdef const vector[string]* _retained_text(values) except? NULL:
    """Borrow an exact native text column, reporting its first invalid UTF-8 name."""
    if type(values) is not PortP5TextColumn:
        return NULL
    cdef const vector[string]* names = &(<PortP5TextColumn>values)._data
    cdef size_t bad = next_invalid_text(names[0], 0)
    if bad < names.size():
        names[0][bad].decode("utf-8")
    return names


cdef vector[string] _text_list(values):
    """Admit user-supplied names in iteration order, including custom string conversions."""
    cdef const vector[string]* names = _retained_text(values)
    if names != NULL:
        return names[0]
    cdef vector[string] out
    for value in values or ():
        out.push_back(str(value).encode())
    return out


cdef void _router_array_error() except *:
    """Report a failed result allocation with its public NumPy shape and dtype."""
    cdef int64_t rows = 0, cols = -1
    cdef const char* dtype = NULL
    if not router_allocation_failure(rows, cols, dtype):
        rethrow_exception(current_exception())
    try:
        from numpy._core._exceptions import _ArrayMemoryError
    except ImportError:
        from numpy.core._exceptions import _ArrayMemoryError
    cdef tuple shape = (rows,)
    if cols >= 0:
        shape = (rows, cols)
    raise _ArrayMemoryError(shape, np.dtype(dtype.decode()))


cdef extern from "machine/router_arrays.hpp" namespace "davinci::machine::math" nogil:
    cdef cppclass RouterKeys:
        void table(const int64_t*, int64_t, int64_t) except +
        void append(const int64_t*, int64_t) except +
        void require_columns() except +

    cdef cppclass RouterArray:
        int64_t rows, cols
        string backend
        cppbool answered
        void* data() noexcept
        void exclusive_scan(CRouter*, const int64_t*, int64_t) except +_router_array_error
        void prepare_segmented(const int64_t*, int64_t, const uint32_t*, int64_t, int64_t, cppbool) except +_router_array_error
        void segmented_sum(CRouter*, const int64_t*, const uint32_t*, const int64_t*, const string*) except +
        void prepare_components(int64_t, const uint32_t*, int64_t, cppbool) except +_router_array_error
        void connected_components(CRouter*, const uint32_t*, int64_t, const string*) except +
        void window_sum_2d(CRouter*, const int64_t*, const CWindowSpec&) except +_router_array_error
        void orientation_signs(CRouter*, const int32_t*, int64_t, const int32_t*, int64_t) except +_router_array_error
        void arg_sort(CRouter*, RouterKeys&, cppbool) except +_router_array_error
        void prepare_gemm(int64_t, int64_t, int64_t, int64_t) except +_router_array_error
        void dense_gemm(CRouter*, const double*, const double*, int64_t, const string*) except +

    void check_csr(const int64_t*, int64_t, const uint32_t*, int64_t, int64_t, cppbool) except +
    void check_vertices(int64_t, const uint32_t*, int64_t, cppbool) except +
    string router_sort_keys(CRouter*, int64_t*, int64_t) except +
    pair[string, string] router_forms(const CResourceBudget&, const CRouter&, cppbool, cppbool, double) except +
    pair[cppbool, cppbool] router_npu_exact "davinci::machine::math::npu_window_sum_exact"(
        const int64_t*, const CWindowSpec&) except +


cdef class _MathResult:
    """Own the final native allocation for as long as any exported array needs it."""
    cdef RouterArray buffer
    cdef Py_ssize_t nbytes
    cdef char empty

    def __getbuffer__(self, Py_buffer* view, int flags):
        cdef void* data = self.buffer.data()
        if data == NULL:
            data = <void*>&self.empty
        view.buf = data
        view.len = self.nbytes
        view.itemsize = 1
        view.ndim = 1
        view.readonly = 0
        view.format = NULL
        if flags & PyBUF_FORMAT:
            view.format = "B"
        view.shape = &view.len if flags & PyBUF_ND else NULL
        view.strides = &view.itemsize if flags & PyBUF_STRIDES == PyBUF_STRIDES else NULL
        view.suboffsets = NULL
        view.internal = NULL
        view.obj = self

    cdef tuple export(self, dtype):
        if not self.buffer.answered:
            return None, self.buffer.backend.decode()
        cdef Py_ssize_t width = np.dtype(dtype).itemsize
        self.nbytes = self.buffer.rows * width
        if self.buffer.cols >= 0:
            self.nbytes *= self.buffer.cols
            array = np.ndarray((self.buffer.rows, self.buffer.cols), dtype, buffer=self,
                               strides=(self.buffer.cols * width, width))
        else:
            array = np.ndarray((self.buffer.rows,), dtype, buffer=self, strides=(width,))
        return array, self.buffer.backend.decode()


ctypedef fused _RouterWord:
    int32_t
    uint32_t
    int64_t
    double


@boundscheck(False)
cdef inline const _RouterWord* _router_vector(const _RouterWord[::1] source) noexcept nogil:
    return &source[0] if source.shape[0] else NULL


@boundscheck(False)
cdef inline const _RouterWord* _router_matrix(const _RouterWord[:, ::1] source) noexcept nogil:
    return &source[0, 0] if source.shape[0] and source.shape[1] else NULL


cdef inline const _RouterWord[::1] _aligned_vector(const _RouterWord[::1] source):
    if <uintptr_t>_router_vector(source) % sizeof(_RouterWord):
        return np.asarray(source).copy()
    return source


cdef inline const _RouterWord[:, ::1] _aligned_matrix(const _RouterWord[:, ::1] source):
    if <uintptr_t>_router_matrix(source) % sizeof(_RouterWord):
        return np.asarray(source).copy()
    return source


cdef bint _graph_may_alias(original, array):
    """A typed NumPy conversion from a sequence or a different width owns its result."""
    if type(original) in (list, tuple):
        return False
    if not array.flags.writeable:
        owner = array
        while type(owner) is np.ndarray:
            owner = owner.base
        if type(owner) is bytes or (type(owner) is memoryview and type(owner.obj) is bytes):
            return False
    if isinstance(original, (np.ndarray, memoryview)):
        source = np.asarray(original)
        return source.dtype == array.dtype and source.flags.c_contiguous
    return True


cdef object _graph_view(array, bint snapshot):
    if snapshot or not array.flags.aligned:
        return array.copy(order="C")
    return array


cdef object _router_ids(values, bint flatten, cppbool* fits):
    """Keep wide integer IDs until checked narrowing. Other inputs use NumPy coercion."""
    cdef const int64_t[::1] wide
    cdef uint32_t[::1] narrow
    fits[0] = True
    if PyObject_CheckBuffer(values):
        raw = np.asarray(values)
        values = raw
        if raw.dtype.kind in "iu" and raw.itemsize == 8:
            # Unsigned words above INT64_MAX also fail the signed uint32 range test.
            raw = np.ascontiguousarray(raw, np.uint64 if raw.dtype.kind == "u" else np.int64).view(np.int64)
            wide = raw.reshape(-1) if flatten else raw
            wide = _aligned_vector(wide)
            array = np.empty(wide.shape[0], dtype=np.uint32)
            narrow = array
            if wide.shape[0]:
                fits[0] = copy_u32(&wide[0], wide.shape[0], &narrow[0])
            return array
    array = np.ascontiguousarray(values, dtype=np.uint32)
    return array.reshape(-1) if flatten else array


cdef const string* _router_pin(backend, string* storage) except? NULL:
    if backend is None:
        return NULL
    storage[0] = str(backend).encode()
    return storage


cdef CWindowSpec _router_window(int64_t rows, int64_t cols, window, step) except *:
    cdef CWindowSpec spec
    spec.rows = rows
    spec.cols = cols
    spec.window_rows, spec.window_cols = int(window[0]), int(window[1])
    spec.step_rows, spec.step_cols = int(step[0]), int(step[1])
    return spec


cdef tuple _router_forms(CRouter* router, const CResourceBudget& budget, lane, allow_cpu_lane, scale):
    cdef double factor = float(scale)
    cdef cppbool allow = bool(allow_cpu_lane)
    cdef cppbool enabled = bool(lane)
    cdef pair[string, string] result
    with nogil:
        result = router_forms(budget, deref(router), enabled, allow, factor)
    return result.first.decode(errors="replace"), result.second.decode(errors="replace")


cdef tuple _router_sort(CRouter* router, keys):
    # The private import is also the writable export for the in-place sort.
    cdef int64_t[::1] out = np.array(keys, dtype=np.int64, copy=True).reshape(-1)
    cdef int64_t* data = &out[0] if out.shape[0] else NULL
    cdef string backend
    with nogil:
        backend = router_sort_keys(router, data, out.shape[0])
    return np.asarray(out), backend.decode()


cdef tuple _router_scan(CRouter* router, values):
    cdef const int64_t[::1] source = np.ascontiguousarray(values, np.int64)
    source = _aligned_vector(source)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    with nogil:
        out.buffer.exclusive_scan(router, _router_vector(source), source.shape[0])
    return out.export(np.int64)


cdef tuple _router_reduce(CRouter* router, values, kind):
    cdef const int64_t[::1] source = np.ascontiguousarray(values, np.int64)
    cdef CReduceKind which = (CReduceKind.Sum, CReduceKind.Min,
                              CReduceKind.Max)[("sum", "min", "max").index(kind)]
    source = _aligned_vector(source)
    cdef int64_t value
    cdef string backend
    with nogil:
        value = router.reduce(_router_vector(source), source.shape[0], which, &backend)
    return int(value), backend.decode()


cdef tuple _router_segmented(CRouter* router, row_start, column, x, backend):
    offsets = np.ascontiguousarray(row_start, dtype=np.int64)
    cdef const int64_t[::1] starts = offsets
    cdef bint shared_offsets = _graph_may_alias(row_start, offsets)
    if shared_offsets:
        offsets = offsets.view()  # Retain the admitted rank and length across later conversions.
    cdef cppbool fits
    ids = _router_ids(column, False, &fits)
    cdef const uint32_t[::1] columns = ids
    cdef bint shared_ids = _graph_may_alias(column, ids)
    if shared_ids:
        ids = ids.view()
    cdef const int64_t[::1] values = np.ascontiguousarray(x, np.int64)
    cdef bint callback = backend is not None and type(backend) is not str and (shared_offsets or shared_ids)
    starts = _graph_view(offsets, shared_offsets and not callback)
    columns = _graph_view(ids, shared_ids and not callback)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    out.buffer.prepare_segmented(_router_vector(starts), starts.shape[0], _router_vector(columns),
                                 columns.shape[0], values.shape[0], fits)
    cdef string name
    cdef const string* pin = _router_pin(backend, &name)
    # A user-defined __str__ can change previously admitted offsets or indices.
    if callback:
        starts = _graph_view(offsets, shared_offsets)
        columns = _graph_view(ids, shared_ids)
        check_csr(_router_vector(starts), starts.shape[0], _router_vector(columns),
                  columns.shape[0], values.shape[0], fits)
    values = _aligned_vector(values)
    with nogil:
        out.buffer.segmented_sum(router, _router_vector(starts), _router_vector(columns), _router_vector(values), pin)
    return out.export(np.int64)


cdef tuple _router_components(CRouter* router, vertices, pairs, backend):
    cdef cppbool fits
    ids = _router_ids(pairs, True, &fits)
    cdef const uint32_t[::1] edges = ids
    cdef bint shared = _graph_may_alias(pairs, ids)
    cdef int64_t n = int(vertices)
    cdef bint callback = backend is not None and type(backend) is not str and shared
    edges = _graph_view(ids, shared and not callback)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    out.buffer.prepare_components(n, _router_vector(edges), edges.shape[0], fits)
    cdef string name
    cdef const string* pin = _router_pin(backend, &name)
    if callback:
        edges = _graph_view(ids, True)
        check_vertices(n, _router_vector(edges), edges.shape[0], fits)
    with nogil:
        out.buffer.connected_components(router, _router_vector(edges), edges.shape[0], pin)
    return out.export(np.uint32)


cdef tuple _router_window_sum(CRouter* router, grid, window, step):
    cdef const int64_t[:, ::1] cells = np.ascontiguousarray(grid, np.int64)
    cdef CWindowSpec spec = _router_window(cells.shape[0], cells.shape[1], window, step)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    cells = _aligned_matrix(cells)
    with nogil:
        out.buffer.window_sum_2d(router, _router_matrix(cells), spec)
    return out.export(np.int64)


cdef tuple _router_signs(CRouter* router, segments, points):
    cdef const int32_t[:, ::1] s = np.ascontiguousarray(segments, np.int32).reshape(-1, 4)
    cdef const int32_t[:, ::1] p = np.ascontiguousarray(points, np.int32).reshape(-1, 2)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    s = _aligned_matrix(s)
    p = _aligned_matrix(p)
    with nogil:
        out.buffer.orientation_signs(router, _router_matrix(s), s.shape[0], _router_matrix(p), p.shape[0])
    return out.export(np.int8)


cdef tuple _router_argsort(CRouter* router, keys, wide):
    cdef RouterKeys columns
    cdef list owners = []
    cdef const int64_t[:, ::1] table
    cdef const int64_t[::1] one
    if isinstance(keys, np.ndarray) and keys.ndim == 2:
        table = np.ascontiguousarray(keys, np.int64)
        columns.table(_router_matrix(table), table.shape[0], table.shape[1])
    else:
        for key in keys:  # Admit each user-supplied column before consuming the next.
            one = np.ascontiguousarray(key, np.int64).reshape(-1)
            owners.append(one)
            columns.append(_router_vector(one), one.shape[0])
    columns.require_columns()
    cdef cppbool widened = bool(wide)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    with nogil:
        out.buffer.arg_sort(router, columns, widened)
    return out.export(np.int64 if widened else np.uint32)


cdef tuple _router_gemm(CRouter* router, a, b, backend):
    cdef const double[:, ::1] left = np.ascontiguousarray(a, np.float64)
    cdef const double[:, ::1] right = np.ascontiguousarray(b, np.float64)
    cdef _MathResult out = _MathResult.__new__(_MathResult)
    with nogil:
        out.buffer.prepare_gemm(left.shape[0], left.shape[1], right.shape[0], right.shape[1])
    cdef string name
    cdef const string* pin = _router_pin(backend, &name)
    left = _aligned_matrix(left)
    right = _aligned_matrix(right)
    with nogil:
        out.buffer.dense_gemm(router, _router_matrix(left), _router_matrix(right), left.shape[1], pin)
    return out.export(np.float64)


cdef tuple _router_npu_window(grid, window, step):
    cdef const int64_t[:, ::1] cells = np.ascontiguousarray(grid, np.int64)
    cdef CWindowSpec spec = _router_window(cells.shape[0], cells.shape[1], window, step)
    cdef pair[cppbool, cppbool] result
    cells = _aligned_matrix(cells)
    with nogil:
        result = router_npu_exact(_router_matrix(cells), spec)
    return bool(result.first), bool(result.second)
