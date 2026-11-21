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
"""``sized`` against the reference, LIVE, on the specification's twins.

THE CASES are the sizing specification's worked shapes -- the L, the
45-degree and the acute triangle, a box, a donut, a dumbbell, two boxes
kissing at a corner, a V-notch -- plus the shapes that pinned a
convention: a crack whose apex turns 179.9 degrees (no run-on), a hexagon
shrunk by an odd amount (crossings of the rounded moved edges), a house
whose roof edges cross at an exact half (rounded down), a box shrunk past
half its width (no stacked shortcut may bring it back) and a sliver
triangle in the L's notch (its shrink strip leaves it and must not cut
the L, which a diamond corner keeps within |d| of its notch), and two
near-straight roofs and a valley on either side of the straight band.
A slit bar next to the int32 maximum holds the route's coordinate budget.
Box layers (``BOX_CASES``) hold the sizer's box path: a merged box is sized
as a box -- in a shrink always, in a growth only where that is exact -- and
its neighbours, near or touching after growth, decide when it is not.

THE SIZINGS are every corner mode, growth and shrink, and the
anisotropic forms with sloped edges and with a zero axis. Each answer is
held to the reference's MERGED answer the way the gate holds it: the same
merged polygon count, and an XOR in which nothing survives once the
slivers at most one dbu wide are waived (doubled grid, opened by one).
THEY HOLD THE C++ ROUTE'S OWN SIZER (``bridge/sizer.cpp``).
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import settings

MODES = ["diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit"]


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


CASES = {
    "L": [[(0, 0), (0, 600), (200, 600), (200, 200), (600, 200), (600, 0)]],
    "tri45": [[(0, 0), (0, 1000), (1000, 0)]],
    "acute": [[(0, 0), (2000, 0), (0, 700)]],
    "box": [_box(0, 0, 1000, 500)],
    "kiss": [_box(0, 0, 100, 100), _box(100, 100, 200, 200)],
    "donut": [[(0, 0), (0, 1000), (1000, 1000), (1000, 0), (0, 0),
               (300, 300), (700, 300), (700, 700), (300, 700), (300, 300)]],
    "dumbbell": [[(0, 0), (0, 400), (400, 400), (400, 250), (600, 250),
                  (600, 400), (1000, 400), (1000, 0), (600, 0), (600, 150),
                  (400, 150), (400, 0)]],
    "vnotch": [[(0, 0), (0, 1000), (400, 1000), (500, 600), (600, 1000),
                (1000, 1000), (1000, 0)]],
    "crack": [[(0, 0), (0, 2000), (1000, 2000), (1000, 1145), (1002, 2000),
               (3000, 2000), (3000, 0)]],
    "hexagon": [[(-665, -2925), (-2866, -887), (-2201, 2039), (665, 2925),
                 (2866, 887), (2201, -2039)]],
    "house": [[(0, 0), (10000, 0), (10000, 10000), (6000, 12000),
               (4000, 12000), (0, 10000)]],
    "two_boxes": [_box(0, 0, 500, 500), _box(600, 0, 1100, 500)],
    "notch_sliver": [[(0, 0), (0, 600), (200, 600), (200, 200), (600, 200),
                      (600, 0)], [(201, 201), (204, 201), (201, 204)]],
    # NEAR-STRAIGHT JOINTS on long edges: a roof whose ridge turns by a
    # sine of 0.0096 (inside the straight band, below 0.01), one of 0.0104
    # (outside it) and a valley of 0.0096 -- the band's two sides, convex
    # and concave, for the anisotropic forms above all.
    "roof_in": [[(0, 0), (0, 1000), (5000, 1024), (10000, 1000), (10000, 0)]],
    "roof_out": [[(0, 0), (0, 1000), (5000, 1026), (10000, 1000), (10000, 0)]],
    "valley_in": [[(0, 0), (0, 1000), (5000, 976), (10000, 1000), (10000, 0)]],
}

ISOTROPIC = [(d, mode) for mode in MODES for d in (100, -50, 37, -37)] + [
    (-300, "square_limit"), (-4900, "square_limit"), (-250, "square_limit")]
ANISOTROPIC = [(100, 40), (100, 0), (0, -45), (-60, -25), (40, 100)]


# THE ROUTE IS THE HOST: the C++ sizer has no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpp():
    """The C++ route on a CPU run for each test, the session's afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    THE DEVICE IS PINNED TOO, as ``test_cpproute.py`` pins it: these are
    the route's cases, and a GPU run answers them on the host the same way
    (``test_cpproute_device.py``).
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _layer(tmp_path, name):
    """One case written as a GDS and read back, with its merged region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        The case.

    Returns
    -------
    tuple
        ``(layer, region)``: the product's layer 1/0 and the reference's
        merged input.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    region = kdb.Region()
    for points in CASES[name]:
        polygon = kdb.Polygon([kdb.Point(*p) for p in points])
        top.shapes(ly.layer(1, 0)).insert(polygon)
        region.insert(polygon)
    path = str(tmp_path / f"{name}.gds")
    ly.write(path)
    return davinci.Layout(path).read_layer(1, 0), region.merged()


def _rows(layer):
    """A result layer's RAW rows, unmerged, in the layer's order.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    list of klayout.db.Polygon
        One polygon per row, its vertices as the row exports them (a row
        with holes is its stitched keyhole ring).
    """
    x, y, sizes, _ = layer.row_vertices()
    x, y = np.asarray(x).tolist(), np.asarray(y).tolist()
    rows, at = [], 0
    for n in np.asarray(sizes).tolist():
        rows.append(kdb.Polygon([kdb.Point(x[i], y[i])
                                 for i in range(at, at + n)]))
        at += n
    return rows


def _region(layer):
    """A result layer's rows as the reference's merged region.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    klayout.db.Region
        Its polygons, merged.
    """
    return kdb.Region(_rows(layer)).merged()


def _off(got, want):
    """The area of ``got ^ want`` that survives once the slivers at most one
    dbu wide are waived (doubled grid, opened by one); 0 when held."""
    xor = got ^ want
    return xor.transformed(kdb.ICplxTrans(2)).sized(-1).area()


def _held(got, want, label):
    """The gate's test: same merged count, nothing off beyond one dbu."""
    assert got.count() == want.count(), label
    assert _off(got, want) == 0, \
        f"{label}: {(got ^ want).area()} dbu^2 off beyond one dbu"


def _rows_held(rows, want, label):
    """The product's RAW rows, one to one with the reference's polygons.

    Parameters
    ----------
    rows : list of klayout.db.Polygon
        The product's rows, unmerged (``_rows``).
    want : klayout.db.Region
        The reference's answer merged with touching corners kept apart
        (``merged(True, 0)``): the product keeps two rows that kiss at a
        point as two rows, by design, and every other contact as one.
    label : str
        What the assertion messages name.

    Notes
    -----
    WHAT A MERGED COMPARISON CANNOT SEE: a grown box kept as its own row
    where it overlaps or abuts a neighbour's answer merges into the same
    region as the fused row, so ``_held`` passes it. Here the row count is
    the reference's, every row is one reference polygon within the gate's
    one dbu, and a row that is a box is that polygon exactly -- its four
    vertices, which is what the sizer's box path writes. O(rows^2) area
    tests; the cases hold at most a few dozen rows.
    """
    assert len(rows) == want.count(), \
        f"{label}: {len(rows)} rows, the reference {want.count()} polygons"
    unmatched = list(want.each())
    for i, row in enumerate(rows):
        got = kdb.Region(row).merged(True, 0)
        match = next((p for p in unmatched if p.bbox().overlaps(row.bbox())
                      and _off(got, kdb.Region(p)) == 0), None)
        assert match is not None, f"{label}: row {i} {row} is no polygon of the reference"
        if row.is_box():
            assert match.is_box() and match.bbox() == row.bbox(), \
                f"{label}: box row {i} {row} is not the reference's {match}"
        unmatched.remove(match)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("d,mode", ISOTROPIC, ids=lambda v: str(v))
def test_isotropic_every_mode(tmp_path, name, d, mode):
    """``sized(d, mode)`` is the reference's on every twin."""
    layer, region = _layer(tmp_path, name)
    got = _region(layer.sized(d / 1000.0, mode))
    want = region.sized(d, MODES.index(mode)).merged()
    _held(got, want, f"{name} {d} {mode}")


def test_a_growth_that_fuses_a_whole_grid(tmp_path):
    """4,900 octagons grown into ONE polygon with thousands of holes.

    The big-union paths of the route's sizer: a cluster this size is merged
    in bands across the threads and its answer's holes are placed from the
    flat union (no tree); the answer is still the reference's.
    """
    rings = []
    for i in range(70):  # loop-ok: fixed grid
        for j in range(70):  # loop-ok: fixed grid
            cx, cy, w, c = 260 * i, 260 * j, 100, 30
            rings.append([(cx - w + c, cy - w), (cx + w - c, cy - w),
                          (cx + w, cy - w + c), (cx + w, cy + w - c),
                          (cx + w - c, cy + w), (cx - w + c, cy + w),
                          (cx - w, cy + w - c), (cx - w, cy - w + c)])
    CASES["octagon_grid"] = rings
    try:
        layer, region = _layer(tmp_path, "octagon_grid")
    finally:
        del CASES["octagon_grid"]
    got = _region(layer.sized(0.04))
    want = region.sized(40).merged()
    assert want.count() == 1 and list(want.each())[0].holes() > 4000
    _held(got, want, "octagon grid +40")


@pytest.mark.parametrize("name", ["tri45", "acute", "L", "vnotch",
                                  "hexagon", "donut", "roof_in", "roof_out",
                                  "valley_in"])
@pytest.mark.parametrize("dx,dy", ANISOTROPIC, ids=lambda v: str(v))
def test_anisotropic_on_sloped_edges(tmp_path, name, dx, dy):
    """``sized(dx, dy)`` -- elliptic offsets and a zero axis included."""
    layer, region = _layer(tmp_path, name)
    got = _region(layer.sized(dx / 1000.0, dy / 1000.0))
    want = region.sized(dx, dy, 2).merged()
    _held(got, want, f"{name} ({dx}, {dy})")


#: BOXES, which the route's sizer sizes as boxes (no swept ring, no union)
#: wherever that is exact: a grid whose gaps a growth of 120 closes exactly
#: (one polygon), 119 leaves open by 2 and 121 overlaps; boxes kissing at a
#: corner and one a dbu from them; a box in a donut's hole; boxes beside an L
#: (whose reach keeps the near ones on the union's path); thin boxes that a
#: shrink closes in one axis; and a box of one dbu.
BOX_CASES = {
    "box_grid": [_box(400 * i, 400 * j, 400 * i + 160, 400 * j + 160)
                 for i in range(4) for j in range(4)],  # loop-ok: fixture
    "box_kiss": [_box(0, 0, 100, 100), _box(100, 100, 200, 200), _box(201, 0, 300, 99)],
    "box_in_hole": CASES["donut"] + [_box(400, 400, 600, 600)],
    "box_by_L": CASES["L"] + [_box(650, 0, 700, 50), _box(1100, 0, 1200, 100),
                              _box(6000, 0, 6100, 100)],
    "box_thin": [_box(0, 0, 1000, 60), _box(2000, 0, 2060, 1000), _box(3000, 0, 3001, 1000),
                 _box(4000, 0, 4001, 1)],
}

BOX_SIZINGS = [(d, d, mode) for mode in MODES for d in (119, 120, 121, -29, -30, -31, -79, -80, -81, 1000)] + [
    (dx, dy, "square_limit") for dx, dy in ((100, 40), (40, 100), (100, 0), (0, 100), (120, 0), (0, -45),
                                            (-60, -25), (-80, 0), (-30, -500))]


@pytest.mark.parametrize("name", sorted(BOX_CASES))
@pytest.mark.parametrize("dx,dy,mode", BOX_SIZINGS, ids=lambda v: str(v))
def test_boxes(tmp_path, name, dx, dy, mode):
    """``sized`` of box layers -- every mode, growth and shrink -- is the reference's.

    Held twice: merged, as the gate holds it, and row by row (``_rows_held``),
    which alone sees a grown box answered as its own row where it should
    have fused with a neighbour.
    """
    CASES[name] = BOX_CASES[name]
    try:
        layer, region = _layer(tmp_path, name)
    finally:
        del CASES[name]
    if dx == dy:
        rows = _rows(layer.sized(dx / 1000.0, mode))
        want = region.sized(dx, MODES.index(mode))
    else:
        rows = _rows(layer.sized(dx / 1000.0, dy / 1000.0))
        want = region.sized(dx, dy, 2)
    label = f"{name} ({dx}, {dy}) {mode}"
    _held(kdb.Region(rows).merged(), want.merged(), label)
    # A FRESH region: one the reference already holds as merged (a sizing's
    # answer) need not be merged again with corners kept apart.
    _rows_held(rows, kdb.Region(list(want.each())).merged(True, 0), label)


#: A bar with a slit cut into it from the left, its tip 50 dbu inside the
#: bar's right edge: the tip is a concave vertex turning by ~176 degrees,
#: whose shrink corner runs on about ten offsets INTO the material -- past
#: the right edge. ``right`` is the bar's right edge.
def _slit_bar(right):
    return [[(right - 3000, 0), (right - 3000, 900), (right - 50, 1000),
             (right - 3000, 1100), (right - 3000, 2000), (right, 2000),
             (right, 0)]]


_INT32_MAX = (1 << 31) - 1


@pytest.mark.parametrize("gap,routed", [(20, True), (1101, True),
                                        (1102, True), (2000, True)],
                         ids=["at_the_limit", "one_short", "just_inside",
                              "inside"])
def test_a_shrink_near_the_int32_limit(tmp_path, gap, routed):
    """Native sizing admits the slit bar throughout the int32 boundary band.

    The slit bar, its right edge ``gap`` dbu below the int32 maximum, shrunk
    by 100 dbu under ``no_limit``: the slit tip's corner is built about a
    thousand dbu to its right, beyond the maximum when the gap is small.
    The direct kernel retains its int32 budget. The public native route
    additionally admits a proven wider arithmetic range, so every bar here
    stays native, agrees with the translated reference, and counts no refusal.

    THE REFERENCE IS TAKEN AWAY FROM THE LIMIT and moved there: a sizing
    does not depend on where the shape lies, and the reference itself
    stops with an internal error on the bar 20 dbu from the maximum.
    """
    from davinci import cpproute
    from davinci._cppfilters import SIZE_REFUSALS

    right = _INT32_MAX - gap
    CASES["slit_bar"] = _slit_bar(right)
    try:
        layer = _layer(tmp_path, "slit_bar")[0]
    finally:
        del CASES["slit_bar"]
    away = kdb.Region()
    for points in _slit_bar(10000):
        away.insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    want = away.merged().sized(-100, 4).moved(right - 10000, 0).merged()
    refused = SIZE_REFUSALS["coordinate_range"]
    before = cpproute.route_counts()["cpp"].get("sized", 0)
    got = layer.sized(-0.1, "no_limit")
    assert isinstance(got, cpproute.CppLayer) is routed
    assert cpproute.route_counts()["cpp"].get("sized", 0) == before + routed
    assert SIZE_REFUSALS["coordinate_range"] == refused + (not routed)
    _held(_region(got), want, f"slit bar {gap} dbu from the limit")
