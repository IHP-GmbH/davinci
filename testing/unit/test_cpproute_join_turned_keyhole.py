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
"""Two stored keyhole rings merged together in each of the eight orientations: no slit, every time.

A GDS file stores a polygon with a hole as one ring running in along a cut,
round the hole and back; KLayout 0.30.9's writer cuts along the row of the
hole's lowest-leftmost vertex, so a cut can lie on the hole's own top edge.
STORED_A below is such a ring (cut along y = 28706, over its hole's top edge
x 7681..7949); STORED_B is the polygon grown by 70 dbu and cut by boxes, as
one ring. Merged TOGETHER after a turn by 90 degrees or a mirror about the
diagonal -- where A's cut is vertical -- the union came back with the cut's
stretch run down and up again: a zero-width slit. The merge mended a stretch
traced twice on a row only; it now mends columns too.

Seen as ``a.join(b).width(0.15)`` on the hierarchical pass (a join's flat
part is its operands' rows, merged together on first use): one pair of
facing edges 0 dbu apart that KLayout does not have, at 90 degrees and at
the mirror about the diagonal; the flat route merged the operands apart and
answered right.

The oracles are KLayout 0.30.9's answers, stored: the merge of the two
polygons (hull and hole), which a rotation or mirror carries exactly, and per
orientation the pairs of ``(A + B).width_check(150)`` on the layout below
(cell C holding STORED_A on 1/0 and STORED_B on 2/0, placed once in TOP),
read flat. Nothing below is derived from this engine's own output.
"""

import numpy as np
import pytest

import _gdsgen as g

import davinci
from davinci import _cpphier, _kernel
from davinci.settings import settings

# THE ROUTE IS THE HOST: the merge and the join's width read here are the C++ route's.
pytestmark = pytest.mark.host

KEY = 1 << 16

# the two polygons as KLayout 0.30.9's GDS writer stores them: one ring each
STORED_A = [(8633, 26851), (8633, 27344), (8502, 27344), (8502, 27524), (8633, 27524), (8633, 27716), (8746, 27716),
            (8746, 27524), (8755, 27524), (8755, 28706), (7949, 28706), (7949, 28295), (7681, 28295), (7681, 28706),
            (8924, 28706), (8924, 27653), (8851, 27653), (8851, 27524), (9950, 27524), (9950, 27746), (9888, 27746),
            (9888, 28504), (9950, 28504), (9950, 28684), (9334, 28684), (9334, 28706), (7681, 28706), (7681, 29691),
            (7949, 29691), (7949, 28925), (9334, 28925), (9334, 28941), (9738, 28941), (9738, 29832), (9510, 29832),
            (9510, 30070), (11000, 30070), (11000, 29832), (9902, 29832), (9902, 28941), (10672, 28941),
            (10672, 28982), (11000, 28982), (11000, 28884), (10948, 28884), (10948, 28684), (10229, 28684),
            (10229, 27524), (10569, 27524), (10569, 27344), (8851, 27344), (8851, 26856), (8755, 26856),
            (8755, 27344), (8746, 27344), (8746, 26851)]
STORED_B = [(8563, 26781), (8563, 27274), (8432, 27274), (8432, 27594), (8563, 27594), (8563, 27786), (8685, 27786),
            (8685, 28636), (8994, 28636), (8994, 27594), (9880, 27594), (9880, 27676), (9818, 27676), (9818, 28574),
            (9880, 28574), (9880, 28614), (9264, 28614), (9264, 28636), (8067, 28636), (8067, 28825), (7611, 28825),
            (7611, 29761), (7832, 29761), (7832, 29406), (8019, 29406), (8019, 28995), (9264, 28995), (9264, 29011),
            (9668, 29011), (9668, 29762), (9440, 29762), (9440, 30140), (11000, 30140), (11000, 29762),
            (9972, 29762), (9972, 29011), (10602, 29011), (10602, 29052), (11000, 29052), (11000, 28614),
            (10299, 28614), (10299, 28420), (10014, 28420), (10014, 27791), (10299, 27791), (10299, 27594),
            (10639, 27594), (10639, 27274), (8921, 27274), (8921, 26824), (8708, 26824), (8708, 26781)]

# KLayout 0.30.9: (A + B).merged() -- one polygon, its hull and its hole
HULL = [(8563, 26781), (8563, 27274), (8432, 27274), (8432, 27594), (8563, 27594), (8563, 27786), (8685, 27786),
        (8685, 28636), (8067, 28636), (8067, 28706), (7949, 28706), (7949, 28295), (7681, 28295), (7681, 28825),
        (7611, 28825), (7611, 29761), (7832, 29761), (7832, 29691), (7949, 29691), (7949, 29406), (8019, 29406),
        (8019, 28995), (9264, 28995), (9264, 29011), (9668, 29011), (9668, 29762), (9440, 29762), (9440, 30140),
        (11000, 30140), (11000, 29762), (9972, 29762), (9972, 29011), (10602, 29011), (10602, 29052),
        (11000, 29052), (11000, 28614), (10299, 28614), (10299, 28420), (10229, 28420), (10229, 27791),
        (10299, 27791), (10299, 27594), (10639, 27594), (10639, 27274), (8921, 27274), (8921, 26824),
        (8708, 26824), (8708, 26781)]
HOLE = [(8994, 27594), (9880, 27594), (9880, 27676), (9818, 27676), (9818, 28574), (9880, 28574), (9880, 28614),
        (9264, 28614), (9264, 28636), (8994, 28636)]
MERGED_AREA = 4124310

# (angle, reflect) as a GDS placement states it -- mirror about x, then turn
# -- and the linear map it applies to a point
ORIENTATIONS = {
    (0, False): ((1, 0), (0, 1)),
    (90, False): ((0, -1), (1, 0)),
    (180, False): ((-1, 0), (0, -1)),
    (270, False): ((0, 1), (-1, 0)),
    (0, True): ((1, 0), (0, -1)),
    (90, True): ((0, 1), (1, 0)),
    (180, True): ((-1, 0), (0, 1)),
    (270, True): ((0, -1), (-1, 0)),
}
ORIGIN = (100000, 50000)

# KLayout 0.30.9 on the placed layout, A + B read flat: width_check(150), euclidean;
# each pair as its two edges (x1, y1, x2, y2), the two in sorted order
KLAYOUT = {
    (0, False): [((108563, 76781, 108563, 76862), (108708, 76824, 108708, 76781))],
    (90, False): [((73176, 58708, 73219, 58708), (73219, 58563, 73138, 58563))],
    (180, False): [((91292, 23176, 91292, 23219), (91437, 23219, 91437, 23138))],
    (270, False): [((126781, 41437, 126862, 41437), (126824, 41292, 126781, 41292))],
    (0, True): [((108563, 23138, 108563, 23219), (108708, 23219, 108708, 23176))],
    (90, True): [((126781, 58708, 126824, 58708), (126862, 58563, 126781, 58563))],
    (180, True): [((91292, 76781, 91292, 76824), (91437, 76862, 91437, 76781))],
    (270, True): [((73138, 41437, 73219, 41437), (73219, 41292, 73176, 41292))],
}

IDS = {"ids": lambda o: f"{o[0]}{'m' if o[1] else ''}"}


def _turned(points, orientation):
    """``points`` under the linear map of ``orientation`` (no translation)."""
    (a, b), (c, d) = ORIENTATIONS[orientation]
    return [(a * x + b * y, c * x + d * y) for x, y in points]  # loop-ok: a few vertices


@pytest.mark.parametrize("b_first", [False, True], ids=["a_first", "b_first"])
@pytest.mark.parametrize("orientation", list(ORIENTATIONS), **IDS)
def test_the_two_rings_merge_to_klayouts_polygon(orientation, b_first):
    """The two stored rings merged together in each orientation: KLayout's hull and hole, no slit.

    At 90 degrees and mirrored about the diagonal the union answered the hull
    with A's cut still traced down and up again (a ring of 50 vertices, not 48).
    """
    rings = [_turned(STORED_A, orientation), _turned(STORED_B, orientation)]
    if b_first:
        rings.reverse()
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: a few vertices
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: a few vertices
    sizes = np.array([len(r) for r in rings], dtype=np.int64)  # loop-ok: two rings
    region = _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)
    rx, ry, got_sizes = region.hull_and_hole_rings()
    assert sorted(got_sizes.tolist()) == [len(HOLE), len(HULL)]
    got, at = [], 0
    for n in got_sizes.tolist():  # loop-ok: two rings
        got.append(set(zip(rx[at:at + n].tolist(), ry[at:at + n].tolist())))
        at += n
    assert sorted(got, key=len, reverse=True) == [set(_turned(HULL, orientation)), set(_turned(HOLE, orientation))]
    assert region.exact_area() == MERGED_AREA


@pytest.fixture(name="cpp")
def fixture_cpp(monkeypatch):
    """The C++ route on the host, the hierarchical pass free to take one placement."""
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = (_cpphier.set_enabled(True), _cpphier.set_distance_enabled(True))
    yield
    _cpphier.set_distance_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _pairs(answer):
    """An edge-pair answer as the sorted list of its pairs, each its two edges in sorted order."""
    a = answer.edge_pair_array
    cols = [np.asarray(c).tolist()
            for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)]  # loop-ok: eight
    return sorted(tuple(sorted((tuple(r[:4]), tuple(r[4:])))) for r in zip(*cols))  # loop-ok: a few pairs


@pytest.mark.parametrize("route", ["hierarchical", "flat"])
@pytest.mark.parametrize("orientation", list(ORIENTATIONS), **IDS)
def test_the_width_of_the_join_is_klayouts(tmp_path, cpp, orientation, route):
    """Every orientation, both routes: ``a.join(b).width(0.15)`` is KLayout's one pair, no slit pair."""
    angle, reflect = orientation
    cell = g.structure("C", g.boundary(1, 0, STORED_A) + g.boundary(2, 0, STORED_B))
    top = g.structure("TOP", g.sref("C", ORIGIN[0], ORIGIN[1], reflect=reflect,
                                    angle=float(angle) if angle else None))
    path = tmp_path / f"join_{angle}_{int(reflect)}.gds"
    path.write_bytes(g.library(cell + top))
    was = _cpphier.set_enabled(route == "hierarchical")
    try:
        layout = davinci.Layout(str(path))
        nothing = layout.read_layer(39, 0)
        joined = (layout.read_layer(1, 0) - nothing).join(layout.read_layer(2, 0) - nothing)
        width = _pairs(joined.width(0.15, metric=davinci.euclidean))
    finally:
        _cpphier.set_enabled(was)
    assert width == KLAYOUT[orientation]
