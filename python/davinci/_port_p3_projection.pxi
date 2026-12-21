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
"""Project native one-point label rows at their coordinate width."""

from ._kernel cimport p3_projection_buffer_v1


ctypedef fused _LabelCoordinate:
    int32_t
    int64_t


cdef tuple _p3_fill_points(PlacementTree tree, const _LabelCoordinate[::1] x,
                           const _LabelCoordinate[::1] y, const int64_t[::1] start,
                           const int64_t[::1] size, const uint32_t[::1] owner):
    if start.shape[0] != size.shape[0] or owner.shape[0] != size.shape[0]:
        raise ValueError("expand: start, size and owner need one entry per ring")
    if y.shape[0] != x.shape[0]:
        raise ValueError(f"expand: x and y hold {x.shape[0]} and {y.shape[0]} vertices")
    cdef LayerRings[_LabelCoordinate] rings
    rings.x = &x[0] if x.shape[0] else NULL
    rings.y = &y[0] if y.shape[0] else NULL
    rings.start = &start[0] if start.shape[0] else NULL
    rings.size = &size[0] if size.shape[0] else NULL
    rings.owner_variant = &owner[0] if owner.shape[0] else NULL
    rings.ring_count, rings.vertex_count = size.shape[0], x.shape[0]
    cdef LayerExpansion[_LabelCoordinate]* expansion
    cdef _LabelCoordinate[::1] out_x, out_y
    cdef vector[int64_t] out_sizes
    cdef _LabelCoordinate* px = NULL
    cdef _LabelCoordinate* py = NULL
    with nogil:
        expansion = new LayerExpansion[_LabelCoordinate](tree._tree[0], rings, NULL, 1)
    try:
        xs = p3_projection_buffer_v1(expansion.vertex_total(), _LabelCoordinate is int64_t)
        ys = p3_projection_buffer_v1(expansion.vertex_total(), _LabelCoordinate is int64_t)
        out_sizes.resize(expansion.ring_total())
        out_x, out_y = xs, ys
        if out_x.shape[0]:
            px, py = &out_x[0], &out_y[0]
        with nogil:
            expansion.fill(px, py, out_sizes.data(), NULL, 1)
        return xs, ys
    finally:
        del expansion


def _p3_project_labels(tree, points):
    """Project label rows into the native buffers consumed by the box command."""
    from ._kernel import _P3Column

    if type(tree) is not PlacementTree:
        columns = tuple(v.export() if isinstance(v, _P3Column) else v for v in points)
        return tree.expand(*columns, host=True, threads=1)[1:3]
    held = (<PlacementTree>tree)._held()
    x, y, start, size, owner = points
    if not (all(isinstance(v, _P3Column) for v in points) and x.dtype == y.dtype and
            start.dtype == size.dtype == _np.int64 and owner.dtype == _np.uint32):
        x, y, start, size, owner = _ring_columns(x, y, start, size, owner, "expand")
    if x.dtype == _np.int32:
        return _p3_fill_points[int32_t](tree, x, y, start, size, owner)
    if x.dtype == _np.int64:
        return _p3_fill_points[int64_t](tree, x, y, start, size, owner)
    raise TypeError(f"expand: coordinates must be int32 or int64, not {x.dtype}")
