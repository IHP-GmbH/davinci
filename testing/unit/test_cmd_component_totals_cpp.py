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
"""A deep antenna's per-net totals, merged by the C++ core.

The native sweep (``_port_p5_cmds.swept_totals``, compiled
``_kernel.component_totals``) answers each Manhattan copy component's
merged area and perimeter. What is pinned, against KLayout 0.30.9: the
perimeter counts a stretch the merge's rings walk twice (a 1 dbu shared
edge, a point touch's spike) as no boundary; a box with a small box
abutting any side answers the union's area and perimeter; and a frame
around a hole, crossed by boxes, answers the whole merge's totals.
"""

import numpy as np
import pytest


def _swept_boxes(boxes, comp):
    """The native sweep's totals (``_port_p5_cmds.swept_totals``, compiled
    ``_kernel.component_totals``) of axis boxes ``(x0, y0, x1, y1)``, one
    component each as ``comp`` says."""
    from davinci import _port_p5_cmds as P5

    x = np.array([v for a, _b, c, _d in boxes for v in (a, c, c, a)], dtype=np.int64)
    y = np.array([v for _a, b, _c, d in boxes for v in (b, b, d, d)], dtype=np.int64)
    sizes = np.full(len(boxes), 4, dtype=np.int64)
    comp = np.asarray(comp, dtype=np.int64)
    got = P5.swept_totals(x, y, sizes, comp, int(comp.max()) + 1, True)
    assert got is not None, "the sweep answers Manhattan copies"
    return np.asarray(got[0]).tolist(), np.asarray(got[1]).tolist()


def test_a_point_touch_spike_adds_no_perimeter():
    """A box whose corner touches a strip's end: the merge's ring export
    can walk out and back one dbu there; the perimeter is KLayout 0.30.9's
    (area 3137, perimeter 394 for this component), not 2 dbu more."""
    boxes = [(862, 1263, 907, 1298)] * 4 + [(865, 1248, 886, 1281),
                                            (815, 1291, 861, 1314),
                                            (835, 1257, 862, 1264)]
    area, perimeter = _swept_boxes(boxes, [0] * len(boxes))
    assert (area[0], perimeter[0]) == (3137, 394)


def _boxes_totals(boxes, comp):
    """The native totals of axis boxes, one component each as ``comp`` says."""
    return _swept_boxes(boxes, comp)


def test_a_one_dbu_shared_edge_is_not_counted_twice():
    """A 1 dbu high box abutting a box's right side below its top corner
    (the merge answers two rings sharing that edge) and two boxes bridged
    by a 1 dbu box: KLayout 0.30.9's totals, 101 / 42 and 201 / 80."""
    assert _boxes_totals([(0, 0, 10, 10), (10, 4, 11, 5)], [0, 0]) == (
        [101], [42])
    assert _boxes_totals([(0, 0, 10, 10), (11, 0, 21, 10), (10, 4, 11, 5)],
                         [0, 0, 0]) == ([201], [80])


@pytest.mark.parametrize("side", ["left", "right", "bottom", "top"])
def test_an_abutting_box_on_any_side_equals_the_union(side):
    """A box with a small box abutting one side, every width 1-3, height
    1-3 and position along the side, each its own component, all in one
    sweep: the native totals equal the union's -- KLayout 0.30.9's merged
    area and perimeter per component."""
    import klayout.db as kdb

    rings = []
    for w in range(1, 4):                             # loop-ok: fixed sweep
        for h in range(1, 4):                         # loop-ok: fixed sweep
            for at in (0, 4, 10 - w):                 # loop-ok: fixed sweep
                tab = {"right": (10, at, 10 + h, at + w),
                       "left": (-h, at, 0, at + w),
                       "top": (at, 10, at + w, 10 + h),
                       "bottom": (at, -h, at + w, 0)}[side]
                rings += [(0, 0, 10, 10), tab]
    comp = [i // 2 for i in range(len(rings))]        # loop-ok: fixed
    want_area, want_perimeter = [], []
    for c in range(len(rings) // 2):                  # loop-ok: components
        union = kdb.Region([kdb.Box(*rings[2 * c]), kdb.Box(*rings[2 * c + 1])]).merged()
        want_area.append(union.area())
        want_perimeter.append(union.perimeter())
    assert _swept_boxes(rings, comp) == (want_area, want_perimeter)


def test_strips_cut_through_shapes_and_holes():
    """A frame around a hole, with boxes crossing it and one inside the
    hole touching its edge: the totals are the whole merge's, 117 / 78
    (KLayout 0.30.9's)."""
    boxes = [(0, 0, 9, 3), (0, 6, 9, 9), (0, 3, 3, 6), (6, 3, 9, 6),
             (8, 1, 14, 8), (12, -2, 13, 11), (-3, 4, 1, 5),
             (4, 3, 5, 4)]
    whole = _boxes_totals(boxes, [0] * len(boxes))
    assert whole == ([117], [78])
