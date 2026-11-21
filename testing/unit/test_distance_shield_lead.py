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
"""Shielding decided in a fixed order of the marker's parts, not in the order the pipeline met them.

A shield that meets both connectors of a marker at ONE grid point is judged
by the corner rule, which names the connectors from the order of the
marker's two parts -- so swapping the parts can flip the verdict. The
pipeline met each pair in subject-edge order, an accident of polygon and
edge numbering. KLayout 0.30.9's answers settle it as follows, and the C++
route now does the same:

- two edges of ONE polygon: while the subject's scan set (its own edges plus
  the neighbours' edges that touch its box grown by d) has at most 100
  edges, the earlier edge leads (the outer contour, then the holes by edge
  count and lowest vertex, each contour from its lowest vertex); above 100,
  the edge whose box starts further right leads. Both are read in the TOP
  frame, so a cell answered in its own frame orders its pairs in the frame
  of its placement;
- two polygons: the marker is dropped only when some shield hides it with
  one polygon's part first and some shield -- maybe another one -- with the
  other's part first.

The case that found it: a photonic-crystal plate (12,000 sloped holes) where
``space 0.3 um`` lost 212 of KLayout's 488,103 pairs -- each one corner
pair between two neighbouring holes whose partner's next edge meets the
marker's connectors 0.5 dbu from the shared vertex, rounding to it. Two of
those holes (``HOLE_A``, ``HOLE_B``) are the plate scene here, in all eight
orientations, through the flat route and through the hierarchical pass:
bare (30 edges), padded past 100 edges by far holes or a neighbour, on the
100 / 101 boundary, and placed as a cell. The small scenes are random convex
holes and islands on which an order rule gave a different answer from
KLayout (both ways: pairs dropped that KLayout keeps, and kept that it
drops). Every answer is KLayout's, computed here.
"""

import collections

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

# Two neighbouring holes of the plate, shifted by (-132000, -71000) dbu.
HOLE_A = [(222, 340), (180, 364), (156, 406), (156, 454), (180, 495), (222, 519), (270, 519), (277, 515),
          (311, 495), (335, 454), (335, 406), (311, 364), (277, 344), (270, 340)]
HOLE_B = [(214, 41), (159, 73), (127, 128), (127, 191), (159, 246), (214, 278), (277, 278), (333, 246),
          (364, 191), (364, 128), (333, 73), (277, 41)]
PLATE_SPACE = 300
# The pair the old order dropped: hole A's part, hole B's part (KLayout reports B's first).
CORNER_PAIR = tuple(sorted(((190, 500, 180, 495), (337, 239, 333, 246))))
SLAB = (-1000, -1000, 1500, 1500)
VIA, SEAL = (1, 0), (39, 0)

# (name, kind, d, angle limit, convex polygons): random scenes on which the old order disagreed
# with KLayout 0.30.9 under shielding while agreeing transparent.
SCENES = [
    ("holes 155", "holes", 18, 180.0, [
        [(71, 56), (60, 73), (85, 97)],
        [(108, -5), (77, 5), (76, 27), (78, 43), (128, 34), (127, -3)],
        [(-13, 56), (-23, 81), (-21, 95), (11, 89), (5, 62)],
        [(109, 84), (90, 112), (100, 131), (130, 110)],
    ]),
    ("holes 321", "holes", 31, 180.0, [
        [(55, 14), (41, 32), (35, 45), (47, 35), (58, 15)],
        [(139, 57), (110, 69), (97, 82), (81, 103), (113, 112), (139, 111)],
        [(31, 49), (33, 57), (42, 89), (70, 76), (40, 49)],
    ]),
    ("holes 1002", "holes", 56, 90.0, [
        [(55, 31), (54, 63), (83, 62)],
        [(7, 61), (-4, 74), (17, 95), (31, 62)],
        [(107, 61), (85, 73), (116, 103), (114, 85)],
    ]),
    ("holes 518", "holes", 27, 90.0, [
        [(72, 31), (51, 66), (85, 72)],
        [(55, 81), (48, 95), (43, 128), (79, 107), (64, 85)],
        [(101, 34), (94, 58), (102, 52)],
    ]),
    ("islands 37", "islands", 15, 180.0, [
        [(70, 9), (49, 21), (53, 24), (89, 34), (94, 34), (87, 13)],
        [(81, 49), (56, 55), (79, 103), (87, 70)],
        [(15, 40), (22, 67), (40, 45)],
        [(29, 75), (65, 120), (76, 108), (61, 77)],
    ]),
    ("islands 268", "islands", 20, 90.0, [
        [(94, 17), (87, 21), (91, 36)],
        [(93, 52), (84, 54), (71, 88), (85, 99), (116, 57)],
        [(41, 30), (24, 73), (70, 56), (74, 37)],
        [(105, 20), (122, 51), (122, 21)],
    ]),
    # Split shields: a marker of two islands that one shield hides with one island's part first
    # and ANOTHER shield with the other's first -- KLayout drops it; a per-shield verdict kept it.
    ("islands 1903", "islands", 32, 180.0, [
        [(91, -6), (64, 39), (74, 48), (112, 36), (121, 24)],
        [(96, 69), (78, 80), (72, 91), (89, 125), (97, 119), (100, 72)],
    ]),
    ("islands 2356", "islands", 29, 90.0, [
        [(46, 67), (53, 80), (57, 81), (75, 72)],
        [(14, 29), (-1, 52), (27, 47)],
    ]),
    ("islands 3774", "islands", 35, 90.0, [
        [(62, 1), (49, 47), (60, 30)],
        [(58, 61), (54, 109), (59, 110), (89, 75), (86, 66)],
        [(-9, 58), (-16, 62), (-16, 66), (-15, 78), (14, 93)],
    ]),
    ("islands 5239", "islands", 46, 180.0, [
        [(46, -8), (19, 5), (27, 13), (63, 28), (73, 5)],
        [(1, 5), (-18, 36), (10, 44), (24, 46)],
        [(58, 73), (44, 106), (49, 119), (70, 122), (69, 88), (66, 82), (62, 75)],
    ]),
    ("islands 5779", "islands", 23, 180.0, [
        [(66, 53), (59, 88), (79, 99), (95, 88)],
        [(29, 33), (-1, 34), (11, 86), (50, 62)],
        [(71, -9), (37, -8), (21, 6), (38, 36), (70, 32), (72, 23)],
        [(103, 51), (94, 82), (127, 82), (135, 74)],
    ]),
    ("islands 8070", "islands", 44, 90.0, [
        [(108, 39), (80, 40), (67, 47), (70, 54), (86, 56), (114, 53)],
        [(12, 45), (15, 51), (24, 50)],
        [(8, 67), (-10, 110), (9, 113), (37, 68)],
        [(58, 63), (66, 87), (102, 82), (67, 63)],
    ]),
]


def _edge(e):
    """A KLayout edge as (x1, y1, x2, y2)."""
    return (e.p1.x, e.p1.y, e.p2.x, e.p2.y)


def _pair(first, second):
    """A space pair with its two edges in order (space is symmetric)."""
    return tuple(sorted((tuple(first), tuple(second))))


def _rings_region(polygons, key):
    """A merged kernel region of the polygons, each ring made clockwise."""
    rings = []
    for points in polygons:                                # loop-ok: fixture
        twice = sum(points[i][0] * points[i - 1][1] - points[i - 1][0] * points[i][1]
                    for i in range(len(points)))           # loop-ok: fixture
        rings.append(points if twice >= 0 else points[::-1])
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)        # loop-ok: fixture
    return _kernel.Region.from_rings(key, xs, ys, sizes)


def _scene_regions(kind, polygons):
    """The scene as (our kernel region, KLayout's merged region): islands, or holes in a slab."""
    drawn = kdb.Region([kdb.Polygon([kdb.Point(*p) for p in points]) for points in polygons])  # loop-ok: fixture
    if kind == "islands":
        return _rings_region(polygons, 1 << 16), drawn.merged()
    slab = drawn.bbox().enlarged(240, 240)
    corners = [(slab.left, slab.bottom), (slab.left, slab.top), (slab.right, slab.top), (slab.right, slab.bottom)]
    ours = _rings_region([corners], 1 << 16).boolean(_rings_region(polygons, 2 << 16), "not")
    return ours, (kdb.Region(slab) - drawn).merged()


def _kernel_pairs(region, d, angle, shielded):
    """The C++ kernels' space pairs (euclidean) as a multiset."""
    cols = region.distance_pairs(None, "empty", "empty", "self", d, False, False, "euclidian", angle, "touching",
                                 0, -1, shielded, False, False)
    return collections.Counter(_pair(r[:4], r[4:]) for r in cols.T.tolist())  # loop-ok: fixture


def _klayout_pairs(region, d, angle, shielded):
    """KLayout 0.30.9's space pairs (euclidean) as a multiset."""
    got = region.space_check(d, False, kdb.Metrics.Euclidian, angle if angle != 90.0 else None, None, None,
                             shielded)
    return collections.Counter(_pair(_edge(p.first), _edge(p.second)) for p in got.each())  # loop-ok: fixture


@pytest.mark.parametrize("name, kind, d, angle, polygons", SCENES, ids=[s[0] for s in SCENES])
def test_a_corner_shield_is_judged_in_the_reference_order(name, kind, d, angle, polygons):
    ours, theirs = _scene_regions(kind, polygons)
    assert _kernel_pairs(ours, d, angle, False) == _klayout_pairs(theirs, d, angle, False), \
        "the scene must agree transparent: this module is about shielding"
    want = _klayout_pairs(theirs, d, angle, True)
    got = _kernel_pairs(ours, d, angle, True)
    assert got == want, f"KLayout only {sorted((want - got).elements())}, ours only {sorted((got - want).elements())}"


@pytest.fixture
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off, the pass on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = _cpphier.set_enabled(True)
    was_distance = _cpphier.set_distance_enabled(True)
    yield
    _cpphier.set_distance_enabled(was_distance)
    _cpphier.set_enabled(was)
    settings.device = before


def _trans(turn):
    """KLayout's transformation of code ``turn`` (0..3 rotations, 4..7 the same after a mirror)."""
    return kdb.Trans(turn, False, 0, 0) if turn < 4 else kdb.Trans(turn - 4, True, 0, 0)


def _padding(squares, triangles):
    """Far holes for the plate's slab: 40 dbu squares (4 edges each), then small right triangles (3 each).

    They lie 1.5 um and more above the two plate holes, in a slab grown to hold them, so they
    neither pair with nor shield the plate holes' pairs: they only grow the slab's edge count.
    """
    holes = []
    for k in range(squares + triangles):                   # loop-ok: fixture
        r, c = divmod(k, 3)
        x, y = -600 + 700 * c, 2000 + 480 * r
        holes.append([(x, y), (x, y + 40), (x + 40, y + 40), (x + 40, y)] if k < squares
                     else [(x, y), (x, y + 40), (x + 40, y)])
    return holes


# The comb: a neighbour below the slab, within the space distance of it, with 168 edges.
COMB = [(-1000, -1400), (-1000, -1350)] + [p for k in range(40)    # loop-ok: fixture
                                           for p in ((-990 + 60 * k, -1350), (-990 + 60 * k, -1100),
                                                     (-960 + 60 * k, -1100), (-960 + 60 * k, -1350))] \
    + [(1500, -1350), (1500, -1400)]


def _plate_cell(layout, cell, padding=(), neighbours=()):
    """The slab with the two plate holes (and `padding` holes) in `cell`; `neighbours` beside it on the slab layer."""
    slab = SLAB if not padding else (SLAB[0], SLAB[1], SLAB[2], 6000)
    cell.shapes(layout.layer(*VIA)).insert(kdb.Box(*slab))
    for hole in [HOLE_A, HOLE_B] + list(padding):          # loop-ok: fixture
        cell.shapes(layout.layer(*SEAL)).insert(kdb.Polygon([kdb.Point(*p) for p in hole]))
    for points in neighbours:                              # loop-ok: fixture
        cell.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(*p) for p in points]))


def _write_plate(path, turn, padding=(), neighbours=(), placed=None):
    """The plate (via - seal, as decks spell it) in the orientation ``turn``, beside placed vias.

    Parameters
    ----------
    path : str
        The GDS file to write.
    turn : int
        A KLayout transformation code applied to the plate (0..7).
    padding, neighbours : sequence of point lists
        Extra holes in the slab, and extra polygons beside it (see `_plate_cell`).
    placed : sequence of int or None
        None: the plate drawn in the top cell, transformed. Otherwise the plate is drawn once
        in a cell of its own and placed in the top cell once per code given, 20 um apart.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    via = layout.create_cell("V")
    via.shapes(layout.layer(*VIA)).insert(kdb.Box(0, 0, 190, 190))
    if placed is None:
        drawn = layout.create_cell("DRAWN")
        _plate_cell(layout, drawn, padding, neighbours)
        for layer in (VIA, SEAL):                          # loop-ok: two
            for shape in drawn.shapes(layout.layer(*layer)).each():  # loop-ok: fixture
                top.shapes(layout.layer(*layer)).insert(shape.polygon.transformed(_trans(turn)))
        layout.delete_cell(drawn.cell_index())
    else:
        plate = layout.create_cell("PLATE")
        _plate_cell(layout, plate, padding, neighbours)
        for k, code in enumerate(placed):                  # loop-ok: fixture
            at = kdb.Trans(kdb.Vector(20000 * k, -20000)) * _trans(code)
            top.insert(kdb.CellInstArray(plate.cell_index(), at))
    for k in range(4):                                     # loop-ok: four
        top.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(20000 + 600 * k, 20000)))
    layout.write(path)


def _plate_klayout(path):
    """KLayout 0.30.9's flat answer on via - seal, as a sorted pair list."""
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    slab = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA))) - kdb.Region(top.begin_shapes_rec(layout.layer(*SEAL)))
    return sorted(_pair(_edge(p.first), _edge(p.second)) for p in slab.merged().space_check(PLATE_SPACE).each())


def _plate_ours(path):
    """Our ``space`` on via - seal, as a sorted pair list."""
    layout = davinci.Layout(path)
    answer = (layout.read_layer(*VIA) - layout.read_layer(*SEAL)).space(PLATE_SPACE / 1000, metric=davinci.euclidean)
    a = answer.edge_pair_array
    cols = [np.asarray(c).tolist() for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2,  # loop-ok: eight
                                             a.b_x1, a.b_y1, a.b_x2, a.b_y2)]
    return sorted(_pair(r[:4], r[4:]) for r in zip(*cols))  # loop-ok: fixture


def _both_routes(path, pass_answers=True):
    """Our pairs on the pass and on the flat route; asserts whether the pass answered."""
    before = _cpphier.route_counts()["hier"].get("space", 0)
    got_pass = _plate_ours(path)
    answered = _cpphier.route_counts()["hier"].get("space", 0) == before + 1
    if pass_answers is not None:
        assert answered == pass_answers, _cpphier.route_counts()["refused"]
    _cpphier.set_distance_enabled(False)
    got_flat = _plate_ours(path)
    _cpphier.set_distance_enabled(True)
    return got_pass, got_flat


def _plate_hole_pairs(pairs, turn):
    """The pairs between and within the two plate holes (the padding's own pairs left out)."""
    box = kdb.Box(0, 0, 500, 600).transformed(_trans(turn))
    return [p for p in pairs                               # loop-ok: fixture
            if all(box.contains(kdb.Point(e[0], e[1])) and box.contains(kdb.Point(e[2], e[3])) for e in p)]


@pytest.mark.parametrize("turn", range(8))
def test_the_plate_corner_pair_on_both_routes(tmp_path, _cpp_route, turn):
    """The two plate holes: the pass and the flat route both give KLayout's pairs, in every orientation."""
    path = str(tmp_path / "plate.gds")
    _write_plate(path, turn)
    want = _plate_klayout(path)
    if turn == 0:
        assert CORNER_PAIR in want, "the fixture holds the corner pair the old order dropped"
    got_pass, got_flat = _both_routes(path)
    assert got_flat == want
    assert got_pass == want


# Past 100 edges in the scan set, the part whose source edge's box starts further right leads.
# The padded plates: 30 edges of their own plus 72 in 18 far square holes (102), or the bare
# plate beside a 168-edge comb within the space distance (a neighbour's edges count too).
LARGE_SCAN_SETS = {"holes18": dict(padding=_padding(18, 0)), "comb": dict(neighbours=[COMB])}


@pytest.mark.parametrize("variant", sorted(LARGE_SCAN_SETS))
@pytest.mark.parametrize("turn", range(8))
def test_the_plate_in_a_large_scan_set_on_both_routes(tmp_path, _cpp_route, variant, turn):
    path = str(tmp_path / "plate.gds")
    _write_plate(path, turn, **LARGE_SCAN_SETS[variant])
    want = _plate_klayout(path)
    got_pass, got_flat = _both_routes(path)
    assert got_flat == want, f"KLayout only {sorted(set(want) - set(got_flat))}, ours only {sorted(set(got_flat) - set(want))}"
    assert got_pass == want


@pytest.mark.parametrize("edges", [100, 101])
@pytest.mark.parametrize("turn", range(8))
def test_the_scan_set_boundary(tmp_path, _cpp_route, edges, turn):
    """Exactly 100 edges keep the polygon's order, 101 take the box order: 30 + 64 + 6, 30 + 68 + 3."""
    squares, triangles = (16, 2) if edges == 100 else (17, 1)
    path = str(tmp_path / "plate.gds")
    _write_plate(path, turn, padding=_padding(squares, triangles))
    want = _plate_klayout(path)
    got_pass, got_flat = _both_routes(path)
    assert got_flat == want
    assert got_pass == want
    # the fixture is on the boundary: rotated by 180 degrees, the corner pair stays at 100, goes at 101
    if turn == 2:
        assert len(_plate_hole_pairs(want, turn)) == (81 if edges == 100 else 80)


PLACEMENTS = {"r180": [2], "m90": [5], "r0+r180": [0, 2], "r90+r270": [1, 3], "r0+m0": [0, 4]}


@pytest.mark.parametrize("placed", list(PLACEMENTS.values()), ids=list(PLACEMENTS))
def test_a_placed_plate_is_ordered_in_the_top_frame(tmp_path, _cpp_route, placed):
    """The padded plate as a cell, placed: the pass orders its parts in the placement's frame.

    The pass answers in the cell's frame and must decide the order in the top frame, as a
    flat run does: rotated by 180 degrees the corner pair goes, as drawn it stays. Placed in
    two orientations, each orientation is answered on its own (the reader keeps one variant
    of the cell per placement orientation); were one answer placed in orientations that
    disagree, the pass would refuse and the flat route answer.
    """
    path = str(tmp_path / "plate.gds")
    _write_plate(path, 0, padding=_padding(18, 0), placed=placed)
    want = _plate_klayout(path)
    got_pass, got_flat = _both_routes(path, pass_answers=None if len(placed) > 1 else True)
    assert got_flat == want
    assert got_pass == want
