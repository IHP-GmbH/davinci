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
"""Native region owners and borrowed ring columns at the Region interface."""


cdef CRegionColumns _region_columns(_RingInputs stream) noexcept:
    cdef CRegionColumns columns
    columns.x = stream.x.data()
    columns.y = stream.y.data()
    columns.sizes = <const int64_t*>stream.sizes.data()
    columns.rings = stream.rings
    columns.vertices = stream.vertices
    columns.narrow = stream.narrow
    return columns


cdef _StreamInput _merged_ring_column(value, StreamBuffer& words):
    # This entry point historically coerces each external column before
    # checking its writable 1-D view, including NumPy's conversion errors.
    cdef int64_t[::1] writable
    cdef _StreamInput source
    if (isinstance(value, _PinnedColumn) or
            (type(value) is np.ndarray and value.ndim == 1 and value.dtype.kind in "iu")):
        source = _stream_input("column", value)
        if source.readonly_i64():
            raise ValueError("buffer source array is read-only")
    else:
        column = np.ascontiguousarray(value, dtype=np.int64)
        writable = column
        source = _stream_input("column", column)
    with nogil:
        words.assign(source.column, 8)
    return source


cdef tuple _export_region_rings(CRingStream& out):
    return _take64(out.x), _take64(out.y), _take64(out.sizes)
