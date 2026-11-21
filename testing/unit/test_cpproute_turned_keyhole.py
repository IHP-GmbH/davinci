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
"""A keyhole ring merged in each of the eight orientations: hull and hole, every time.

A GDS file has no hole record: a polygon with a hole is stored as one ring
running in along a cut, round the hole and back. KLayout 0.30.9 writes the
cut along the row of the hole's leftmost-lowest vertex, so a cut can lie on
the hole's own top edge. KEYHOLE below is five boxes merged and stored that
way: its cut runs along y = 1210, out from the hull to x = 730 and back to
x = 50, over the hole's top edges at x 340..520 and 730..960.

Clipper2 2.0.1's union answered that ring, turned by 180 degrees, as ONE
path still running out and back along the cut (the pass that pairs the
answer's horizontal runs paired the cut's long run both with the run back
and with the hole's top edge); in the seven other orientations it answers
the hull and the hole. A space check then reported the cut's two runs as a
pair of facing edges 0 dbu apart -- on random scenes of ~900 merged boxes in
one cell placed at 180 degrees, 1 to 27 surplus pairs of every ~1,400 on
both the flat route and the hierarchical pass, while the other seven
orientations agreed with KLayout pair for pair. The merge now cancels a row
traced out and back and walks the boundary again.

The oracles are KLayout 0.30.9's answers, stored: the merged polygon (hull
and hole) of the ring as drawn, which a rotation or mirror carries exactly;
and, per orientation, the pairs of ``space_check`` and ``width_check`` on
the layout below (cell C holding KEYHOLE, placed once in TOP), read flat and
merged -- ``notch_check`` gives the same pairs as ``space_check`` here, one
polygon. Nothing below is derived from this engine's own output.
"""

import numpy as np
import pytest

import _gdsgen as g

import davinci
from davinci import _cpphier, _kernel
from davinci.settings import settings

# THE ROUTE IS THE HOST: the merge and the checks read here are the C++ route's.
pytestmark = pytest.mark.host

KEY = 1 << 16

# five boxes merged, as KLayout 0.30.9's GDS writer stores them: one ring, the
# hole joined by a cut along y = 1210
KEYHOLE = [(80, 640), (80, 680), (70, 680), (70, 830), (80, 830), (80, 1210), (730, 1210),
           (730, 1090), (520, 1090), (520, 1210), (340, 1210), (340, 830), (960, 830),
           (960, 1210), (50, 1210), (50, 1400), (80, 1400), (80, 1810), (340, 1810),
           (340, 1400), (520, 1400), (520, 1740), (730, 1740), (730, 1400), (960, 1400),
           (960, 1440), (1070, 1440), (1070, 1400), (1220, 1400), (1220, 1210), (1070, 1210),
           (1070, 720), (990, 720), (990, 680), (340, 680), (340, 640)]

# KLayout's merge of KEYHOLE: one polygon, its hull and its hole
HULL = [(80, 640), (80, 680), (70, 680), (70, 830), (80, 830), (80, 1210), (50, 1210),
        (50, 1400), (80, 1400), (80, 1810), (340, 1810), (340, 1400), (520, 1400),
        (520, 1740), (730, 1740), (730, 1400), (960, 1400), (960, 1440), (1070, 1440),
        (1070, 1400), (1220, 1400), (1220, 1210), (1070, 1210), (1070, 720), (990, 720),
        (990, 680), (340, 680), (340, 640)]
HOLE = [(340, 830), (960, 830), (960, 1210), (730, 1210), (730, 1090), (520, 1090),
        (520, 1210), (340, 1210)]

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

# KLayout 0.30.9 on the placed layout, read flat and merged: space_check(250)
# (= notch_check(250)) and width_check(150), euclidean; each pair as its two
# edges (x1, y1, x2, y2), the two in sorted order
KLAYOUT = {
    (0, False): {
        "space": [((100340, 51210, 100340, 50917), (100520, 51090, 100520, 51210)),
                  ((100340, 51810, 100340, 51400), (100520, 51400, 100520, 51740)),
                  ((100730, 51210, 100730, 51090), (100960, 50992, 100960, 51210)),
                  ((100730, 51538, 100730, 51400), (100960, 51400, 100960, 51440))],
        "width": [((100888, 50830, 100960, 50830), (101062, 50720, 100990, 50720)),
                  ((100960, 50830, 100960, 50867), (100990, 50720, 100990, 50683)),
                  ((100960, 50830, 100960, 51210), (101070, 51210, 101070, 50728)),
                  ((100960, 51400, 100960, 51440), (101070, 51440, 101070, 51400))],
    },
    (90, False): {
        "space": [((98190, 50340, 98600, 50340), (98600, 50520, 98260, 50520)),
                  ((98462, 50730, 98600, 50730), (98600, 50960, 98560, 50960)),
                  ((98790, 50340, 99083, 50340), (98910, 50520, 98790, 50520)),
                  ((98790, 50730, 98910, 50730), (99008, 50960, 98790, 50960))],
        "width": [((98560, 51070, 98600, 51070), (98600, 50960, 98560, 50960)),
                  ((98790, 51070, 99272, 51070), (99170, 50960, 98790, 50960)),
                  ((99170, 50888, 99170, 50960), (99280, 51062, 99280, 50990)),
                  ((99170, 50960, 99133, 50960), (99280, 50990, 99317, 50990))],
    },
    (180, False): {
        "space": [((99040, 48600, 99040, 48560), (99270, 48462, 99270, 48600)),
                  ((99040, 49008, 99040, 48790), (99270, 48790, 99270, 48910)),
                  ((99480, 48600, 99480, 48260), (99660, 48190, 99660, 48600)),
                  ((99480, 48910, 99480, 48790), (99660, 48790, 99660, 49083))],
        "width": [((98930, 48560, 98930, 48600), (99040, 48600, 99040, 48560)),
                  ((98930, 48790, 98930, 49272), (99040, 49170, 99040, 48790)),
                  ((98938, 49280, 99010, 49280), (99112, 49170, 99040, 49170)),
                  ((99010, 49280, 99010, 49317), (99040, 49170, 99040, 49133))],
    },
    (270, False): {
        "space": [((100992, 49040, 101210, 49040), (101210, 49270, 101090, 49270)),
                  ((101090, 49480, 101210, 49480), (101210, 49660, 100917, 49660)),
                  ((101400, 49040, 101440, 49040), (101538, 49270, 101400, 49270)),
                  ((101400, 49480, 101740, 49480), (101810, 49660, 101400, 49660))],
        "width": [((100720, 48938, 100720, 49010), (100830, 49112, 100830, 49040)),
                  ((100720, 49010, 100683, 49010), (100830, 49040, 100867, 49040)),
                  ((100830, 49040, 101210, 49040), (101210, 48930, 100728, 48930)),
                  ((101400, 49040, 101440, 49040), (101440, 48930, 101400, 48930))],
    },
    (0, True): {
        "space": [((100340, 48600, 100340, 48190), (100520, 48260, 100520, 48600)),
                  ((100340, 49083, 100340, 48790), (100520, 48790, 100520, 48910)),
                  ((100730, 48600, 100730, 48462), (100960, 48560, 100960, 48600)),
                  ((100730, 48910, 100730, 48790), (100960, 48790, 100960, 49008))],
        "width": [((100960, 48560, 100960, 48600), (101070, 48600, 101070, 48560)),
                  ((100960, 48790, 100960, 49170), (101070, 49272, 101070, 48790)),
                  ((100960, 49133, 100960, 49170), (100990, 49317, 100990, 49280)),
                  ((100960, 49170, 100888, 49170), (100990, 49280, 101062, 49280))],
    },
    (90, True): {
        "space": [((100917, 50340, 101210, 50340), (101210, 50520, 101090, 50520)),
                  ((101090, 50730, 101210, 50730), (101210, 50960, 100992, 50960)),
                  ((101400, 50340, 101810, 50340), (101740, 50520, 101400, 50520)),
                  ((101400, 50730, 101538, 50730), (101440, 50960, 101400, 50960))],
        "width": [((100683, 50990, 100720, 50990), (100867, 50960, 100830, 50960)),
                  ((100720, 50990, 100720, 51062), (100830, 50960, 100830, 50888)),
                  ((100728, 51070, 101210, 51070), (101210, 50960, 100830, 50960)),
                  ((101400, 51070, 101440, 51070), (101440, 50960, 101400, 50960))],
    },
    (180, True): {
        "space": [((99040, 51210, 99040, 50992), (99270, 51090, 99270, 51210)),
                  ((99040, 51440, 99040, 51400), (99270, 51400, 99270, 51538)),
                  ((99480, 51210, 99480, 51090), (99660, 50917, 99660, 51210)),
                  ((99480, 51740, 99480, 51400), (99660, 51400, 99660, 51810))],
        "width": [((98930, 50728, 98930, 51210), (99040, 51210, 99040, 50830)),
                  ((98930, 51400, 98930, 51440), (99040, 51440, 99040, 51400)),
                  ((99010, 50683, 99010, 50720), (99040, 50867, 99040, 50830)),
                  ((99010, 50720, 98938, 50720), (99040, 50830, 99112, 50830))],
    },
    (270, True): {
        "space": [((98260, 49480, 98600, 49480), (98600, 49660, 98190, 49660)),
                  ((98560, 49040, 98600, 49040), (98600, 49270, 98462, 49270)),
                  ((98790, 49040, 99008, 49040), (98910, 49270, 98790, 49270)),
                  ((98790, 49480, 98910, 49480), (99083, 49660, 98790, 49660))],
        "width": [((98560, 49040, 98600, 49040), (98600, 48930, 98560, 48930)),
                  ((98790, 49040, 99170, 49040), (99272, 48930, 98790, 48930)),
                  ((99133, 49040, 99170, 49040), (99317, 49010, 99280, 49010)),
                  ((99170, 49040, 99170, 49112), (99280, 49010, 99280, 48938))],
    },
}


def _turned(points, orientation):
    """``points`` under the linear map of ``orientation`` (no translation)."""
    (a, b), (c, d) = ORIENTATIONS[orientation]
    return [(a * x + b * y, c * x + d * y) for x, y in points]  # loop-ok: a few vertices


@pytest.mark.parametrize("read", ["from_rings", "from_spans"])
@pytest.mark.parametrize("orientation", list(ORIENTATIONS), ids=lambda o: f"{o[0]}{'m' if o[1] else ''}")
def test_the_merge_answers_the_hull_and_its_hole(orientation, read):
    """The ring merged in each orientation is KLayout's polygon carried there: one hull, one hole.

    Turned by 180 degrees the union answered one 36-vertex ring that still
    ran out and back along the cut; the hull and hole are 28 and 8 vertices.
    Both merges of a ring stream are held: the stored rows' (``from_rings``)
    and the route's read (``from_spans``, each ring's winding decided).
    """
    ring = _turned(KEYHOLE, orientation)
    x = np.array([p[0] for p in ring], dtype=np.int64)  # loop-ok: a few vertices
    y = np.array([p[1] for p in ring], dtype=np.int64)  # loop-ok: a few vertices
    sizes = np.array([len(ring)], dtype=np.int64)
    if read == "from_rings":
        region = _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)
    else:
        region = _kernel.Region.from_spans(KEY, x, y, sizes, clockwise=False)
    rx, ry, sizes = region.hull_and_hole_rings()
    assert sorted(sizes.tolist()) == [8, 28], "a hull and its hole, the cut gone"
    at = 0
    got = []
    for n in sizes.tolist():  # loop-ok: two rings
        got.append(set(zip(rx[at:at + n].tolist(), ry[at:at + n].tolist())))
        at += n
    want = [set(_turned(HULL, orientation)), set(_turned(HOLE, orientation))]
    assert sorted(got, key=len, reverse=True) == want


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


def _placed(tmp_path, orientation):
    """Cell C holding KEYHOLE as one boundary, placed once in TOP in ``orientation``."""
    angle, reflect = orientation
    cell = g.structure("C", g.boundary(1, 0, KEYHOLE))
    top = g.structure("TOP", g.sref("C", ORIGIN[0], ORIGIN[1], reflect=reflect,
                                    angle=float(angle) if angle else None))
    path = tmp_path / f"keyhole_{angle}_{int(reflect)}.gds"
    path.write_bytes(g.library(cell + top))
    return str(path)


def _pairs(answer):
    """An edge-pair answer as the sorted list of its pairs, each its two edges in sorted order."""
    a = answer.edge_pair_array
    cols = [np.asarray(c).tolist()
            for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)]  # loop-ok: eight
    return sorted(tuple(sorted((tuple(r[:4]), tuple(r[4:])))) for r in zip(*cols))  # loop-ok: a few pairs


@pytest.mark.parametrize("route", ["hierarchical", "flat"])
@pytest.mark.parametrize("orientation", list(ORIENTATIONS), ids=lambda o: f"{o[0]}{'m' if o[1] else ''}")
def test_space_notch_and_width_are_klayouts_pair_for_pair(tmp_path, cpp, orientation, route):
    """Every orientation, both routes: KLayout's pairs, no pair 0 dbu apart along the cut.

    The merged operand of ``read - nothing`` is what the C++ route's checks
    read; on the hierarchical route the placement's space is answered by
    the hierarchical pass (counted), on the flat route the cell is flattened
    first.
    """
    path = _placed(tmp_path, orientation)
    hierarchical = route == "hierarchical"
    was = _cpphier.set_enabled(hierarchical)
    try:
        layout = davinci.Layout(path)
        layer = layout.read_layer(1, 0) - layout.read_layer(39, 0)
        before = _cpphier.route_counts()["hier"].get("space", 0)
        space = _pairs(layer.space(0.25, metric=davinci.euclidean))
        after = _cpphier.route_counts()["hier"].get("space", 0)
        notch = _pairs(layer.notch(0.25, metric=davinci.euclidean))
        width = _pairs(layer.width(0.15, metric=davinci.euclidean))
    finally:
        _cpphier.set_enabled(was)
    assert (after == before + 1) == hierarchical, "the route the test names answered the space"
    want = KLAYOUT[orientation]
    assert space == want["space"]
    assert notch == want["space"]
    assert width == want["width"]
