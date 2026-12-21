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
"""Native raw-polygon winding checks."""


def is_deep(layer):
    """Whether the source rows have cell context to preserve.

    Returns
    -------
    bool
        True for hierarchical stored or generated rows, regardless of reuse.
    """
    from davinci import flatness

    return layer._layout is not None and not flatness._is_flat_already(layer)


def check(layer):
    """Run the native kernel over source rows, without any merge or placement.

    Returns
    -------
    Layer
        Polygon markers retaining their source cells on a deep receiver.
    """
    from davinci import _kernel
    from davinci.cpproute import _polygon_layer, count_route

    layer._require_kind("polygon")
    count_route("strange_polygon_check")
    if is_deep(layer):
        return _deep(layer)
    x, y, sizes, _offsets = layer._host_row_vertices()
    ox, oy, os, _variants = _kernel.strange_polygon_check(x, y, sizes)
    if layer._layout is None:
        from davinci.layer import Layer

        # The markers' int64 coordinates at the layer's width (narrowed natively, checked).
        return Layer.from_vertices(layer.layer, layer.datatype,
                                   *_kernel.frame_run_width((ox, oy, os), layer.coord_dtype))
    return _polygon_layer(layer, ox, oy, os, clean=False)


def _deep(layer):
    """Check each stored polygon once and attribute its markers in its cell.

    Returns
    -------
    Layer
        Deep-generated markers; reports retain cell context.

    Raises
    ------
    NotImplementedError
        When the rows carry no per-row cell attribution while the layout
        carries hierarchy.
    """
    from davinci import _kernel
    from davinci._native_builders import attributed_columns, deep_owner
    from davinci.placement import host_plan

    rows = attributed_columns(layer, host_plan(layer._layout))
    if rows is None:
        raise NotImplementedError(
            f"strange_polygon_check: layer {layer.layer}/{layer.datatype} "
            f"carries no per-row cell attribution while its layout carries "
            f"hierarchy; rows that cannot be placed have no answer in this "
            f"engine -- flatten the design")
    ox, oy, os, variants = _kernel.strange_polygon_check(*rows)
    # The markers' int64 coordinates at the layer's width (narrowed natively, checked).
    stream = _kernel.frame_run_width((ox, oy, os), layer.coord_dtype)
    return deep_owner(layer, variants, stream, compress=False,
                      orient=False, in_cells=True)
