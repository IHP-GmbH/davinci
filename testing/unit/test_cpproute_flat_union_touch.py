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
"""The geometry core's own union and booleans join a vertex resting inside another polygon's edge.

``Region.merged_tiled()`` and ``Region.boolean_tiled()`` run the geometry
core's own tiled union and booleans (the product's merges and booleans run
the exact union). Their answer is a merged view: polygons touching at a point
are joined into one, as KLayout's merged region holds them. They were joined
only when two paths shared a vertex; a touch drawn as a vertex lying INSIDE
another path's edge -- where the union keeps no vertex, the point being
collinear on that edge -- stayed apart: the hexagon with a box resting by one
corner on the middle of each sloped side was 7 polygons, KLayout's merge 1;
and the same for a triangle whose apex rests inside a box's vertical or
horizontal side. ``hexagon_apart`` (one box 1 dbu off the side) must stay
two polygons.

The oracles are KLayout 0.30.9's answers, stored: per scene and operation,
the doubled area and hole count of every polygon of the merged answer --
``scene.merged()``, and ``(scene OP box).merged()`` for ``or`` / ``xor`` /
``not`` with a 5 dbu box far away and ``and`` with a box covering the scene.
Nothing below is derived from this engine's own output.
"""

import numpy as np
import pytest

from davinci import _kernel

# THE ROUTE IS THE HOST: these are the C++ core's own operations.
pytestmark = pytest.mark.host

KEY = 1 << 16

FAR = [(5_000_000, 5_000_000), (5_000_005, 5_000_000), (5_000_005, 5_000_005), (5_000_000, 5_000_005)]
COVER = [(-3_000_000, -3_000_000), (3_000_000, -3_000_000), (3_000_000, 3_000_000), (-3_000_000, 3_000_000)]

# A convex counter-clockwise hexagon with sides of slope 1/3, 3, -1, 1/3, 3, -1, and on each side a 100 dbu box
# outside it whose corner is the side's midpoint -- the only point the box shares with the body.
HEXAGON = [(0, 0), (3000, 1000), (4000, 4000), (2000, 6000), (-1000, 5000), (-2000, 2000)]
SIDE_BOXES = [(1500, 400, 1600, 500), (3500, 2400, 3600, 2500), (3000, 5000, 3100, 5100), (400, 5500, 500, 5600),
              (-1600, 3500, -1500, 3600), (-1100, 900, -1000, 1000)]

# counter-clockwise rings
SCENES = {
    "hexagon": [HEXAGON] + [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, y0, x1, y1 in SIDE_BOXES],
    # the first side's box 1 dbu below the side: no touch
    "hexagon_apart": [HEXAGON, [(1500, 399), (1600, 399), (1600, 499), (1500, 499)]],
    # a 45-degree body whose collinear vertices an arm's and a flag's corners rest on
    "wedge": [[(3105, 35), (3120, 50), (3170, 100), (3175, 105), (3175, 35)],
              [(3000, 50), (3000, 60), (3120, 60), (3120, 50)],
              [(3150, 100), (3150, 105), (3170, 105), (3170, 100)]],
    "apex_on_vertical_side": [[(0, 0), (10, 0), (10, 10), (0, 10)], [(10, 4), (20, 0), (20, 8)]],
    "apex_on_horizontal_side": [[(0, 0), (10, 0), (10, 10), (0, 10)], [(4, 10), (8, 20), (0, 20)]],
    "corner_on_sloped_side": [[(0, 0), (30, 10), (0, 10)], [(15, 5), (20, 0), (25, 5), (20, 6)]],
    "apex_on_sloped_side": [[(0, 0), (40, 20), (0, 30)], [(20, 10), (30, 0), (40, 5)]],
}

# KLayout 0.30.9: sorted (doubled area, holes) of every polygon of the merged answer
KLAYOUT = {
    "apex_on_horizontal_side": {"and_cover": [(280, 0)], "merge": [(280, 0)], "not_far": [(280, 0)],
                                "or_far": [(50, 0), (280, 0)], "xor_far": [(50, 0), (280, 0)]},
    "apex_on_sloped_side": {"and_cover": [(1350, 0)], "merge": [(1350, 0)], "not_far": [(1350, 0)],
                            "or_far": [(50, 0), (1350, 0)], "xor_far": [(50, 0), (1350, 0)]},
    "apex_on_vertical_side": {"and_cover": [(280, 0)], "merge": [(280, 0)], "not_far": [(280, 0)],
                              "or_far": [(50, 0), (280, 0)], "xor_far": [(50, 0), (280, 0)]},
    "corner_on_sloped_side": {"and_cover": [(360, 0)], "merge": [(360, 0)], "not_far": [(360, 0)],
                              "or_far": [(50, 0), (360, 0)], "xor_far": [(50, 0), (360, 0)]},
    "hexagon": {"and_cover": [(48120000, 0)], "merge": [(48120000, 0)], "not_far": [(48120000, 0)],
                "or_far": [(50, 0), (48120000, 0)], "xor_far": [(50, 0), (48120000, 0)]},
    "hexagon_apart": {"and_cover": [(20000, 0), (48000000, 0)], "merge": [(20000, 0), (48000000, 0)],
                      "not_far": [(20000, 0), (48000000, 0)], "or_far": [(50, 0), (20000, 0), (48000000, 0)],
                      "xor_far": [(50, 0), (20000, 0), (48000000, 0)]},
    "wedge": {"and_cover": [(7500, 0)], "merge": [(7500, 0)], "not_far": [(7500, 0)],
              "or_far": [(50, 0), (7500, 0)], "xor_far": [(50, 0), (7500, 0)]},
}

OPERATIONS = ["merge", "or_self", "or_far", "xor_far", "and_cover", "not_far"]


def _unmerged(rings):
    """A region holding each counter-clockwise ring as its own polygon (the product stream is clockwise)."""
    x = np.array([p[0] for r in rings for p in reversed(r)], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in reversed(r)], dtype=np.int64)
    s = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, x, y, s, merge=False)


def _form(region):
    """Sorted (doubled area, holes) per polygon: a hull ring (clockwise) opens a polygon, its holes follow."""
    x, y, sizes = region.hull_and_hole_rings()
    polygons, at = [], 0
    for n in sizes.tolist():
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        at += n
        area2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]))
        if area2 < 0:
            polygons.append([-area2, 0])
        else:
            polygons[-1][0] -= area2
            polygons[-1][1] += 1
    return sorted(tuple(p) for p in polygons)


def _answer(name, operation):
    """The geometry core's answer for one scene and operation, as a merged view."""
    scene = _unmerged(SCENES[name])
    if operation == "merge":
        return scene.merged_tiled()
    if operation == "or_self":
        return scene.boolean_tiled(_unmerged(SCENES[name]), "or")
    op, box = operation.split("_")
    answer = scene.boolean_tiled(_unmerged([COVER if box == "cover" else FAR]), op)
    # an `or` of operands whose boxes do not overlap is their raw concatenation, as KLayout's is; a merged-semantics
    # reader merges it on reading
    return answer.merged_tiled() if op == "or" else answer


def _cases():
    """Every scene and operation is a strict geometry assertion."""
    for name in sorted(SCENES):
        for operation in OPERATIONS:
            yield name, operation


@pytest.mark.parametrize(("name", "operation"), list(_cases()))
def test_touching_polygons_are_one(name, operation):
    """Every polygon of the answer as KLayout's merged answer: its area and holes, so the touches are joined."""
    # the union of a scene with itself is the scene's merge (KLayout: (scene | scene).merged() == scene.merged())
    expected = KLAYOUT[name]["merge" if operation == "or_self" else operation]
    assert _form(_answer(name, operation)) == expected
