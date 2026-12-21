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
"""Edge table admission and distance options for the edge handle."""


cdef Edges _edges_from_table(uint32_t key, rows):
    cdef _StreamInput source
    if isinstance(rows, _PinnedColumn):
        source = _stream_input("edge rows", rows)
        if source.column.count % 4:
            raise ValueError("edge rows: incomplete packed edge")
    else:
        rows = _integers("edge rows", rows, 2)
        if rows.size and rows.shape[1] != 4:
            raise ValueError(f"edge rows: 4 columns per edge, not {rows.shape[1]}")
        if not rows.size or (not rows.flags.c_contiguous and rows.dtype not in (np.int32, np.int64)):
            # Combine packing and coercion when the external table needs both.
            # Empty foreign dtypes still receive the public int64 conversion.
            rows = np.ascontiguousarray(rows, dtype=np.int64)
        source = _StreamInput.__new__(_StreamInput)
        source.raw = rows.reshape(-1)
        source.bind_array()
        if source.readonly_i64():
            raise ValueError("buffer source array is read-only")
    cdef unique_ptr[CEdgeSet] result
    cdef StreamBuffer coords
    cdef size_t n = source.column.count // 4
    if source.dtype == np.int32:
        with nogil:
            coords.assign(source.column, sizeof(int32_t))
            result = edge_rows_i32(key, <const int32_t*>coords.data(), n, True)
    else:
        with nogil:
            coords.assign(source.column, sizeof(int64_t))
            result = edge_rows_i64(key, <const int64_t*>coords.data(), n, True)
    return Edges.wrap(move(result), key)


cdef CCheckOptions _edge_pair_options(str subject, str partner, bint two_layer, int64_t distance,
                                      str metric, double angle, str zero, int64_t low, int64_t high,
                                      bint whole) except *:
    cdef CCheckOptions options
    options.subject_faces = <CFacingSide><int>_FACING[subject]
    options.partner_faces = <CFacingSide><int>_FACING[partner]
    options.pool = _POOLS["two_layer" if two_layer else "self"]
    options.rule_dbu = <double>distance
    options.different_polygons = two_layer
    options.metric = <CMetric><int>_METRICS[metric]
    options.angle_limit_deg = angle
    options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero]
    options.min_proj_dbu = low
    options.max_proj_dbu = high
    options.with_shielding = False
    options.polygon_shapes = False   # an edge collection has no shapes
    options.whole_edges = whole
    return options
