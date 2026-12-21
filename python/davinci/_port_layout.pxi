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
from cpython.list cimport PyList_New

cdef extern from "hierarchy/opened_layout.hpp" namespace "davinci::hierarchy":
    cdef cppclass OpenedLayout:
        LayoutDatabase& database()
        OwnerToken token() except +

    cdef cppclass LayoutInput:
        string warning
        string error
        @staticmethod
        LayoutInput inspect(const string&) except +
        shared_ptr[OpenedLayout] open(const string&) except +


cdef shared_ptr[OpenedLayout] _open_layout(const string& path, str display):
    cdef LayoutInput source = LayoutInput.inspect(path)
    if not source.warning.empty():
        log_info(("format: " + display + source.warning.decode("ascii")).encode("utf-8"))
    if not source.error.empty():
        raise RuntimeError(display + source.error.decode("ascii"))
    return source.open(path)


cdef extern from "hierarchy/layout_export.hpp" namespace "davinci::hierarchy":
    int export_cell_names(const vector[CellRecord]&, dict, list) except -1
    object accept_top_ids(LayoutDatabase&, object) except +
    void export_classifier_names(const vector[LayerFormDecision]&,
                                 list, list, tuple, tuple)


cdef tuple _form_names = tuple(layer_form_name(<LayerForm>i).decode("ascii")
                               for i in range(3))
cdef tuple _reason_names = tuple(layer_form_reason_name(<LayerFormReason>i).decode("ascii")
                                 for i in range(8))


cdef vector[LayerCountsRow] _classifier_input(list columns, size_t n):
    cdef const uint64_t* spans[5]
    cdef vector[LayerCountsRow] rows
    cdef uint64_t scalar
    cdef int i
    for i in range(5):
        column = columns[i]
        if n and column.ndim != 1:
            # NumPy versions differ on conversion of a one-element subarray.
            # Row shape and dtype are uniform, so the first row decides admission.
            scalar = column[0]
            column = column.reshape(n)
        columns[i] = _np.require(column, requirements=["C", "A"])
        spans[i] = <const uint64_t*><size_t>columns[i].ctypes.data
    rows.resize(n)
    classifier_rows(spans, n, rows.data())
    return rows


cdef dict _classifier_export(object keys, const vector[LayerFormDecision]& decisions):
    cdef size_t n = decisions.size()
    reuse = _np.empty(n, dtype=_np.float64)
    share = _np.empty(n, dtype=_np.float64)
    flat_bytes = _np.empty(n, dtype=_np.float64)
    cdef double[::1] rv = reuse, sv = share, bv = flat_bytes
    if n:
        classifier_metrics(decisions, &rv[0], &sv[0], &bv[0])
    cdef list forms = PyList_New(n)
    cdef list reasons = PyList_New(n)
    export_classifier_names(decisions, forms, reasons, _form_names, _reason_names)
    return {"keys": keys.copy(), "form": forms, "reason": reasons,
            "reuse": reuse, "top_share": share, "flat_bytes": flat_bytes}
