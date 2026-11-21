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
"""A two-layer check of a merged layer reads only its polygons near the partner's EDGES.

The IHP sealring table checks all of ``activ_drw`` against the seal ring
(``activ.separation(metal & edgeseal, 4.9 um)``, nine times): one polygon
round the whole die, whose BOX covers every polygon of activ. The kernels
read every edge of their receiver, so each call collected the edges of the
whole layer for a partner whose edges lie along the die's border. On the
C++ route the merged receiver is cut down first to the polygons whose box
meets the box of a partner EDGE grown by the reach
(``Region.near_partner_edges``), copied whole: a pair needs its receiver
edge within reach of a partner edge, as does every edge shielding it, and
a polygon kept whole keeps every edge the merge gave it.

Held here, against the whole receiver and against KLayout 0.30.9: a seal
ring with 45-degree corners and its die-sized hole; receiver polygons
inside the hole near its inner edge and far from it, outside near the
outer edge, touching the ring along an edge and overlapping it, a merged
polygon of several rows that crosses the reach band's border (kept whole,
not clipped at the band), one with a hole, and octagons along the cut
corners; separation in the three metrics, with whole edges and with a
projection window, enclosed, enclosing and overlap -- every pair the whole
receiver's. Which polygons are kept, by an independent count; the bounds
that answer "the whole receiver"; and on the route, the deck's line
answers KLayout's markers from the selection, never the whole layer.
"""

import json
import math

import numpy as np
import pytest

import davinci
from davinci import _cppchecks, _kernel
from davinci.settings import settings

KEY = 1 << 16

#: The seal ring's space rule, dbu (Seal.b: 4.9 um).
D = 4900

#: The die (400 um): the seal ring's centre, outer half-width, corner cut and
#: width. Large enough that the band along the ring holds a minority of the
#: receiver, as on a chip: the route reads the whole receiver past a quarter.
CX = CY = 200000
OUTER, CUT, WIDTH = 200000, 30000, 3000


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (45-degree edges)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _framed(box, hole):
    """A box with a hole as one keyhole ring: out round the box, in along a cut, back round the hole."""
    x0, y0, x1, y1 = box
    hx0, hy0, hx1, hy1 = hole
    return [(hx0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0), (hx0, y0),
            (hx0, hy0), (hx0, hy1), (hx1, hy1), (hx1, hy0), (hx0, hy0)]


def _region(rings, merge=True):
    """A flat-engine region over plain rings (keyhole rings for holes)."""
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=merge)


def _seal_ring():
    """The seal ring as one keyhole ring: the outer octagon, a cut, the inner one back."""
    outer = _octagon(CX, CY, OUTER, CUT)
    inner = _octagon(CX, CY, OUTER - WIDTH, CUT)
    # cut at the bottom edge's middle: out along the outer ring, in along the inner one reversed
    start = (CX, CY - OUTER)
    istart = (CX, CY - OUTER + WIDTH)
    ring = [start] + outer[1:] + outer[:1] + [start, istart]
    ring += [inner[0]] + inner[1:][::-1] + [istart]
    # the keyhole's two cut edges coincide; the merge removes them
    return [ring]


#: The receiver polygons placed on purpose, by what they test.
PLACED = {
    # inside the hole, 2,000 dbu off the inner bottom edge (y 3,000): a pair
    "inside_near": [_rect(100000, 5000, 102000, 7000)],
    # inside the hole, far from every inner edge: no pair, dropped
    "inside_far": [_rect(150000, 150000, 152000, 152000), _rect(150000, 250000, 152000, 252000)],
    # outside the ring, 3,000 off its outer right edge (x 400,000): a pair
    "outside_near": [_rect(403000, 150000, 404000, 170000)],
    # touching the ring's inner left edge (x 3,000) along an edge
    "touching": [_rect(3000, 150000, 4000, 152000)],
    # overlapping the ring's inner top edge (y 397,000)
    "overlapping": [_rect(250000, 396000, 252000, 398000)],
    # three rows merged into one polygon that crosses the band's border:
    # from 1,000 off the inner right edge (x 397,000) to the die's centre
    "crossing": [_rect(205000, 100000, 396000, 101000), _rect(205000, 100000, 206000, 200000),
                 _rect(200000, 199000, 206000, 200000)],
    # a frame with a hole, 2,500 off the inner top edge: kept with its hole
    "holed": [_framed((100000, 386000, 106000, 394500), (102000, 388000, 104000, 392000))],
    # octagons 2,121 off the inner cut corners' 45-degree edges (x + y = 36,000 / 764,000)
    "corner": [_octagon(19500, 19500, 1200, 400), _octagon(380500, 380500, 1200, 400)],
}


def _receiver_rings(seed):
    """The placed polygons and a scatter of boxes over the die and past it."""
    rnd = np.random.default_rng(seed)
    rings = [ring for group in PLACED.values() for ring in group]
    for _ in range(800):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(-6000, 406000, 2))
        rings.append(_rect(x, y, x + int(rnd.integers(200, 2500)), y + int(rnd.integers(200, 2500))))
    return rings


def _sorted_columns(columns):
    """The marker columns ``(8, n)`` as a sorted list of rows."""
    return sorted(map(tuple, np.asarray(columns).T.tolist()))


def _hull_boxes(region):
    """Each polygon's box (hull order), from its rings as the region exports them."""
    x, y, sizes = region.rings()
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    return np.stack((np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
                     np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts)), axis=1)


def _grown_edge_boxes(partner, reach, sloped_reach):
    """The partner's edges' boxes, grown by the reach (a sloped edge's by its own), by hand."""
    x, y, sizes = partner.rings()
    boxes, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        for v in range(n):  # loop-ok: test oracle
            p = (int(x[at + v]), int(y[at + v]))
            q = (int(x[at + (v + 1) % n]), int(y[at + (v + 1) % n]))
            if p == q:
                continue
            g = reach if p[0] == q[0] or p[1] == q[1] else sloped_reach
            boxes.append((min(p[0], q[0]) - g, min(p[1], q[1]) - g, max(p[0], q[0]) + g, max(p[1], q[1]) + g))
        at += n
    return np.array(boxes, dtype=np.int64)


def _options(subject_faces, partner_faces, d, metric, whole_edges=False, max_projection=-1):
    """``distance_pairs``' positional options for a plain two-layer check."""
    return (subject_faces, partner_faces, "two_layer", d, False, True, metric, 90.0, "never", 0,
            max_projection, True, whole_edges, False)


class TestTheSelectionIsTheReach:
    """Which polygons ``near_partner_edges`` keeps, and that it keeps them whole."""

    def test_the_polygons_whose_box_meets_a_grown_edge_box(self):
        a = _region(_receiver_rings(3))
        b = _region(_seal_ring())
        near = a.near_partner_edges(b, D + 1)
        assert near is not None
        boxes = _hull_boxes(a)
        zone = _grown_edge_boxes(b, D + 1, D + 1)
        meets = ((boxes[:, None, 0] <= zone[None, :, 2]) & (zone[None, :, 0] <= boxes[:, None, 2])
                 & (boxes[:, None, 1] <= zone[None, :, 3]) & (zone[None, :, 1] <= boxes[:, None, 3])).any(axis=1)
        want = a.select(np.nonzero(meets)[0])
        assert 0 < near.count() == int(meets.sum()) < a.count()
        # the same polygons, path for path, in the receiver's order
        for got, exp in zip(near.rings(), want.rings()):  # loop-ok: three columns
            assert np.array_equal(got, exp)

    def test_the_placed_polygons_go_where_they_must(self):
        a = _region([ring for group in PLACED.values() for ring in group])
        b = _region(_seal_ring())
        near = a.near_partner_edges(b, D + 1)
        kept = {tuple(box) for box in _hull_boxes(near).tolist()}
        for name, rings in PLACED.items():  # loop-ok: test oracle
            # each ring is a polygon of its own, but the crossing rows merge into one
            for polygon in [rings] if name == "crossing" else [[ring] for ring in rings]:  # loop-ok: oracle
                box = tuple(_hull_boxes(_region(polygon)).tolist()[0])
                assert (box in kept) == (name != "inside_far"), name
        # the crossing polygon is the three rows' merge, whole: not clipped at the band
        crossing = _region(PLACED["crossing"])
        assert crossing.count() == 1
        at = [k for k in range(near.count()) if tuple(_hull_boxes(near.select([k])).tolist()[0])
              == tuple(_hull_boxes(crossing).tolist()[0])]
        assert len(at) == 1 and near.select(at).exact_area() == crossing.exact_area()
        # the holed polygon keeps its hole
        holed = _region(PLACED["holed"])
        assert round(float(holed.exact_area())) == 6000 * 8500 - 2000 * 4000

    def test_the_scene_is_a_ring_round_a_hole(self):
        b = _region(_seal_ring())
        assert b.count() == 1

        def area(r, c):
            return (2 * r) ** 2 - 2 * c * c

        assert round(float(b.exact_area())) == area(OUTER, CUT) - area(OUTER - WIDTH, CUT)

    def test_the_bounds_answer_none(self):
        a = _region(_receiver_rings(3))
        b = _region(_seal_ring())
        assert a.near_partner_edges(b, D + 1, most_vertices=0) is None
        near = a.near_partner_edges(b, D + 1)
        assert a.near_partner_edges(b, D + 1, most_vertices=near.vertex_count()) is not None
        with pytest.raises(ValueError):
            a.near_partner_edges(b, -1)

    def test_an_empty_receiver_decides_nothing(self):
        assert _kernel.Region.empty(KEY).near_partner_edges(_region(_seal_ring()), D + 1) is None


class TestThePairsAreTheWholeReceivers:
    """Every check over the selection answers, pair for pair, what the whole receiver answers."""

    @pytest.mark.parametrize("seed", [3, 17])
    @pytest.mark.parametrize("check", [
        ("empty", "empty", D, "euclidian", False, -1),
        ("empty", "empty", D, "square", False, -1),
        ("empty", "empty", D, "projection", False, -1),
        ("empty", "empty", D, "euclidian", True, -1),
        ("empty", "empty", D, "euclidian", False, 3000),
        ("empty", "material", D, "euclidian", False, -1),
        ("material", "empty", D, "euclidian", False, -1),
        ("material", "material", 1500, "euclidian", False, -1),
    ], ids=["separation", "square", "projection", "whole-edges", "projection-window", "enclosed",
            "enclosing", "overlap"])
    def test_the_pairs(self, seed, check):
        subject_faces, partner_faces, d, metric, whole_edges, max_projection = check
        a = _region(_receiver_rings(seed))
        b = _region(_seal_ring())
        sloped = math.isqrt(2 * d * d) + 2 if metric == "square" else d + 1
        near = a.near_partner_edges(b, d + 1, sloped)
        assert near is not None and near.count() < a.count()
        options = _options(subject_faces, partner_faces, d, metric, whole_edges,
                           -1 if max_projection < 0 else max_projection + 1)
        want = _sorted_columns(a.distance_pairs(b, *options))
        assert len(want) > 0
        assert _sorted_columns(near.distance_pairs(b, *options)) == want

    def test_the_route_helper_answers_the_receiver_past_its_bounds(self):
        a = _region(_receiver_rings(3))
        b = _region(_seal_ring())
        # a partner of as many edges as the receiver's: the receiver itself
        assert _cppchecks._near_partner(a, a, D + 1, D + 1) is a
        near = _cppchecks._near_partner(a, b, D + 1, D + 1)
        assert near is not a and near.count() < a.count()


# ---------------------------------------------------------------- the deck's line, on the route

ACTIV, EDGESEAL = (1, 0), (39, 0)


def _seal_layout(path):
    """Write the twin: the receiver in a cell placed twice (upright, mirrored), the seal ring at top."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top, cell = layout.create_cell("TOP"), layout.create_cell("ACT")
    rings = _receiver_rings(11)
    # half of them in the cell, placed upright and mirrored about y = 40,000
    for k, ring in enumerate(rings):  # loop-ok: fixture
        shapes = cell.shapes(layout.layer(*ACTIV)) if k % 2 else top.shapes(layout.layer(*ACTIV))
        shapes.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 2 * CY)))
    seal = kdb.Polygon([kdb.Point(x, y) for x, y in _octagon(CX, CY, OUTER, CUT)])
    seal.insert_hole([kdb.Point(x, y) for x, y in _octagon(CX, CY, OUTER - WIDTH, CUT)])
    top.shapes(layout.layer(*EDGESEAL)).insert(seal)
    layout.write(path)


def _klayout_pairs(path):
    """KLayout 0.30.9's ``activ.separation(edgeseal, 4.9)`` (euclidian, deck defaults)."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()

    def region(layer):
        return kdb.Region(top.begin_shapes_rec(layout.layer(*layer)))

    pairs = region(ACTIV).merged().separation_check(region(EDGESEAL).merged(), D)
    rows = []
    for ep in pairs.each():  # loop-ok: fixture
        a, b = ep.first, ep.second
        rows.append([a.p1.x, a.p1.y, a.p2.x, a.p2.y, "|" if ep.symmetric else "/",
                     b.p1.x, b.p1.y, b.p2.x, b.p2.y])
    return sorted(rows, key=json.dumps)


def _davinci_pairs(path):
    """The deck's line on the session's route: ``activ.separation(activ & edgeseal ...)``'s shape."""
    import _cmdpairs as cp

    layout = davinci.Layout(path)
    activ, edgeseal = (layout.read_layer(*layer) for layer in (ACTIV, EDGESEAL))  # loop-ok: two
    return cp.pairs_of(activ.separation(edgeseal, D / 1000.0, metric=davinci.euclidean))


class TestTheSealRingTwin:
    """Seal.b's shape of check against KLayout 0.30.9, the C++ route reading the selection."""

    @pytest.fixture(name="route")
    def _route(self):
        before = settings.mode
        yield settings
        settings.mode = before

    def test_the_markers_are_klayouts(self, tmp_path, monkeypatch, route):
        path = str(tmp_path / "seal.gds")
        _seal_layout(path)
        want = _klayout_pairs(path)
        assert len(want) >= 6
        seen = []
        chosen = _cppchecks._near_partner

        def recording(region, partner, reach, sloped_reach):
            out = chosen(region, partner, reach, sloped_reach)
            seen.append((region.count(), out.count()))
            return out

        monkeypatch.setattr(_cppchecks, "_near_partner", recording)
        assert _davinci_pairs(path) == want
        # the check read a selection of the merged activ, not all of it
        assert any(kept < whole for whole, kept in seen), seen

    def test_the_whole_receiver_answers_the_same(self, tmp_path, monkeypatch, route):
        """The negative control: the selection switched off, the same markers."""
        path = str(tmp_path / "seal.gds")
        _seal_layout(path)
        selected = _davinci_pairs(path)
        monkeypatch.setattr(_cppchecks, "_near_partner", lambda region, *_: region)
        assert _davinci_pairs(path) == selected == _klayout_pairs(path)
