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
from libc.stddef cimport ptrdiff_t


cdef object _geom_bytes(const vector[uint8_t]& values):
    result = np.empty(values.size(), dtype=np.uint8)
    cdef uint8_t[::1] output = result
    if values.size():
        memcpy(&output[0], values.data(), values.size())
    return result


cdef vector[shared_ptr[P8Buffer]] _geom_queries(rows, boxes, own) except *:
    """Keep the native CSR, sorted boxes and inverse alive through the walk."""
    cdef list hold = []
    cdef P8Column r = _p8_column(rows, hold)
    cdef P8Column b = _p8_column(boxes.reshape(-1), hold)
    cdef P8Column bounds = _p8_column(np.asarray(own, dtype=np.int64).reshape(-1), hold)
    with nogil:
        return p8_queries(r, b, bounds)
