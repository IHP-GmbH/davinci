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
"""The hierarchical read merge on the C++ route -- behind a switch that is OFF.

WHAT IT IS FOR. The route's read merge projects every stored ring of a layer
flat and unions all of it: on a 6 x 5 mm digital chip's Metal1, 53,513 stored
polygons become 13.56 M flat rings (735 MiB) before the union. Merging per
CELL and resolving only what touches across an instance boundary keeps the
repeated part once per cell.

WHAT IT DOES (``src/kernel/hier/hier_merge.hpp``): every cell's own rows
merged in the cell's frame; per cell, the merged polygons that touch or
overlap a polygon of another placed instance found -- own polygons against
the members they touch, members against members, an array against itself by
member offset -- each box hit refined exactly inside the common box, a
repeated constellation (two children and their relative transform) searched
once and replayed for every member pair that repeats it. The touching pieces
form CLUSTERS in the lowest cell where they meet, each unioned once there
and reused by every instance of the cell. :func:`flat_view` places every
cell occurrence's final polygons: the flat merge's polygons, polygon for
polygon (a point touch in the merge's one form: material touching at a point
joined, each empty region it encloses a hole), EXCEPT where sloped edges of
two placements cross between grid points. Such a crossing is rounded to the
grid once, in the frame of the cell where the two meet, and that cell's
union is then placed by its instances' transforms; the flat merge rounds it
in the top's frame. The two can differ by 1 dbu there, which is how KLayout
0.30.9's deep merge differs from its flat one: on a random hierarchy of
boxes and right triangles in all eight orientations, a crossing the
hierarchical merge places at (693, 110) the flat merge places at (692, 110),
and KLayout's deep and flat merges answer those two points.

THE SWITCH (:func:`set_enabled`) is off. Switched on, the route's read
(``_cppcmds._bridged_region``) takes :func:`merged_region` for a deep read:
the flat view held as a merged region, with no union over it.
"""

import numpy as np

#: Whether the route may take the hierarchical read merge (off).
_ENABLED = [False]


def set_enabled(flag):
    """Switch the hierarchical read merge on or off.

    Parameters
    ----------
    flag : bool
        True: the route may take it where it applies.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _ENABLED[0]
    _ENABLED[0] = bool(flag)
    return was


def enabled():
    """Whether the hierarchical read merge is switched on.

    Returns
    -------
    bool
        The switch.
    """
    return _ENABLED[0]


def hier_merge(read, key, threads=None):
    """Merge a deep polygon read per cell and search its interactions.

    Parameters
    ----------
    read : Layer
        A product polygon layer read from the layout (rows in their cells'
        frames).
    key : int
        Its flat-engine layer key (``layer << 16 | datatype``).
    threads : int, optional
        OpenMP threads; the run's setting when omitted.

    Returns
    -------
    davinci._kernel.HierMerge or None
        None when the hierarchy is not one the index takes: no single top,
        a magnified or non-orthogonal placement, or a row in a variant
        frame.
    """
    from davinci import _cppheld, _kernel, _cpphier_tables
    from davinci.settings import settings

    core = read._layout
    codes = _cpphier_tables.variant_codes(core)
    hier = _cpphier_tables.placement_columns(core, codes)
    if hier is None or len(hier["tops"]) != 1:
        return None
    rows = _cpphier_tables.driver_rows(read, "deep", codes, int(hier["tops"][0]))
    if rows is None:
        return None
    if threads is None:
        threads = int(settings.threads) if settings.threads is not None else 0
    _cpphier_tables.level_check(core)
    return _kernel.HierMerge(hier, rows, int(key), threads=int(threads),
                             placements=_cpphier_tables.placement_table(core, hier),
                             memo_bytes=_cppheld.HIER_MERGE_MEMO_BUDGET)


def merged_region(layer, key):
    """A deep polygon read merged hierarchically, as the route's flat region.

    Parameters
    ----------
    layer : Layer
        A product polygon layer.
    key : int
        Its flat-engine layer key.

    Returns
    -------
    davinci._kernel.Region or None
        The merged region -- the clusters' flat view held straight from the
        merge, with no ring stream between and no union over it
        (``HierMerge.region``): the flat merge's polygons, but for a
        crossing of two placements' sloped edges between grid points,
        rounded in the cell where they meet (up to 1 dbu off; see the
        module's notes). None
        when the layer is not a deep read the index takes (the caller
        merges it flat).
    """
    from davinci import _cpphier_tables

    if _cpphier_tables.layer_kind(layer) != "deep":
        return None
    merge = hier_merge(layer, key)
    if merge is None:
        return None
    return merge.region()


def flat_view(merge, mode="clusters"):
    """The flat merge's polygons from a hierarchical merge.

    Parameters
    ----------
    merge : davinci._kernel.HierMerge
        The merge.
    mode : str, optional
        ``"clusters"`` (the answer: clusters resolved where they meet),
        ``"top_pool"`` (every touching polygon merged at the top) or
        ``"resident"`` (nothing merged: deliberately wrong).

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)`` int64, per polygon its hull clockwise then its
        holes counter-clockwise -- the ring form ``Region.hull_and_hole_rings``
        gives of the flat merge.
    """
    x, y, sizes = merge.flat_view(mode)
    return np.asarray(x), np.asarray(y), np.asarray(sizes)
