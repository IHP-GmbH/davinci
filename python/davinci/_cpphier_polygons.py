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
"""Invariant polygon questions on audited stored rings, with native ring walks.

The crossing rule closes the dirty set under every touch and twin. Thus
clean ring images and the flat part's merged polygons are disjoint, and
per-polygon marker answers can be concatenated without another merge.
"""

import numpy as np

from davinci import _cpphier as hier, _kernel
from davinci.cpproute import CppLayer, count_route, pair_layer


def _refuse(name, reason, layer=None):
    """Record why a command retains the flat route.

    Parameters
    ----------
    name, reason : str
        The command and the failed exactness condition.
    layer : Layer, optional
        The receiver; its flatten log line then names this reason.
    """
    hier._REFUSED[f"{name}: {reason}"] += 1
    if layer is not None:
        from davinci import _flatlog

        _flatlog.note(layer, f"{name}: {reason}")


def _usable(layer, name):
    """Whether the partial hierarchy switch and the audited view are usable.

    Returns
    -------
    bool
        False records the refusal before the caller uses the route.
    """
    if layer._hier_usable() and hier._PARTIAL[0]:
        return True
    _refuse(name, "hierarchy or partial switch off", layer)
    return False


def _pairs(layer, name, pairs, args):
    """Combine clean-row markers with the disjoint flat part's own answer.

    Returns
    -------
    Layer
        Marker edge pairs in the product's clockwise convention.
    """
    first, second = pairs[:, :4], pairs[:, 4:]
    if layer._hpart is not None:
        first, second = hier._with_pairs(first, second, getattr(layer._hpart, name)(*args))
    hier._ANSWERED[name] += 1
    count_route(name)
    return pair_layer(layer, first, second)


def ongrid(layer, grid):
    """Test stored vertices once when every placement preserves both grids.

    Returns
    -------
    Layer
        Off-grid point markers, or the route's answer on a refused grid.
    """
    from davinci import _kernel, _cpphier_tables
    from davinci._cppops import _number
    from davinci._port_p3_cmds import window

    parsed = None
    if _usable(layer, "ongrid") and 1 <= len(grid) <= 2 and all(_number(g) for g in grid):  # loop-ok: two grids
        parsed = tuple(int(window((g,), layer._dbu(), 1)[0])
                       for g in (grid[0], grid[-1]))  # loop-ok: two grid parameters
    if parsed is None or min(parsed) <= 0:
        _refuse("ongrid", "unsupported grid", layer)
        return CppLayer.ongrid(layer, *grid)
    core = layer._hbase._layout
    placements = _cpphier_tables.placement_columns(core, _cpphier_tables.variant_codes(core))
    if placements is None:
        _refuse("ongrid", "placements not taken", layer)
        return CppLayer.ongrid(layer, *grid)
    values = [placements[k] for k in ("s_x", "s_y", "a_x", "a_y", "a_cx", "a_cy", "a_rx", "a_ry")
              if k in placements]  # loop-ok: fixed placement column handles
    if not _kernel.port_p3_grids_aligned(values, parsed[0], parsed[1]):
        _refuse("ongrid", "a placement off the grid", layer)
        return CppLayer.ongrid(layer, *grid)
    try:
        pairs = layer._haudit.impl.polygon_markers(layer._hier_present(), grid=True, gx=parsed[0], gy=parsed[1])
    except (ValueError, RuntimeError, OverflowError):
        _refuse("ongrid", "native marker pass refused", layer)
        return CppLayer.ongrid(layer, *grid)
    return _pairs(layer, "ongrid", pairs, grid)


def ratio(layer, name, bounds, negate, which):
    """Select invariant ratios, leaving comparisons near bounds to the route.

    Returns
    -------
    Layer
        A hierarchical subset beside the flat part's filtered polygons.
    """
    from davinci import _kernel
    from davinci._cppops import ratio_window

    if not _usable(layer, name):
        return CppLayer._cpp_ratio(layer, name, bounds, negate, which)
    window = ratio_window(bounds, negate)
    if window is None or (negate and which == "area" and len(bounds) != 2):
        _refuse(name, "unsupported ratio window", layer)
        return CppLayer._cpp_ratio(layer, name, bounds, negate, which)
    lo, hi, empty, whole = window
    selected = np.asarray(_kernel.port_p3_audited_ratio(
        layer._haudit.impl, layer._hier_rows(), which == "area", lo, hi, empty, whole, negate))
    if len(selected) and selected[0] == -1:
        _refuse(name, "a row at a bound", layer)
        return CppLayer._cpp_ratio(layer, name, bounds, negate, which)
    hier._ANSWERED[name] += 1
    return layer._hier_subset(selected, layer._hier_part(name, *bounds))


def angle(layer, name, args, negate):
    """Select corners natively in each stored frame, then place only markers.

    Returns
    -------
    Layer
        Clockwise marker pairs equal to the route's corner filter.
    """
    from davinci._cppops import _kind, corner_window

    if not _usable(layer, name) or _kind(layer) != "polygon":
        return CppLayer._cpp_angle(layer, name, args, negate)
    window = corner_window(args)
    if window is None or not np.all(np.isfinite(window)) or not 0 <= window[0] <= window[1] <= 360:
        _refuse(name, "unsupported corner window", layer)
        return CppLayer._cpp_angle(layer, name, args, negate)
    try:
        pairs = layer._haudit.impl.polygon_markers(layer._hier_present(), lo=window[0], hi=window[1], negate=negate)
    except (ValueError, RuntimeError, OverflowError):
        _refuse(name, "native marker pass refused", layer)
        return CppLayer._cpp_angle(layer, name, args, negate)
    return _pairs(layer, name, pairs, args)


def sizes(layer):
    """Expose uniform vertex counts without changing any polygon row numbering.

    Returns
    -------
    numpy.ndarray
        Counts in flat row order; uniform counts are independent of order.
    """
    if not (layer._hier_usable() and hier._PARTIAL[0]) or layer._hjoin is not None \
            or hier._HANDLE_SLOT.__get__(layer, CppLayer) is not None:
        return CppLayer.sizes.fget(layer)
    counts = layer._haudit.impl.polygon_vertex_counts(layer._hier_present())
    if layer._hpart is not None:
        counts = _kernel.p7_concat((counts, layer._hpart._cpp_region().rings()[2]))
    if not _kernel.p7_all_equal(counts, int(counts[0]) if counts.size else 0):
        _refuse("sizes", "mixed vertex counts require route row order", layer)
        return CppLayer.sizes.fget(layer)
    hier._ANSWERED["sizes"] += 1
    return _kernel.facade_sequence(layer.size, value=int(counts[0]) if counts.size else 0)


def select(layer, rows):
    """Keep all-or-none selections hierarchical, validating with the route's checker.

    Returns
    -------
    Layer
        A hierarchical view or a selection with the route's row numbering.
    """
    from davinci import _kernel

    if layer._hier_usable() and hier._PARTIAL[0] and layer._hjoin is None \
            and isinstance(rows, (np.ndarray, list, tuple)):
        checked = _kernel.port_p3_checked(layer.size, rows)
        if len(checked) == 0:
            hier._ANSWERED["select"] += 1
            return layer._hier_subset(checked, None)
        if len(checked) == layer.size:
            hier._ANSWERED["select"] += 1
            return layer._hier_subset(layer._hier_rows(), layer._hpart)
        _refuse("select", "selection depends on placed row order", layer)
    return CppLayer.select(layer, rows)
