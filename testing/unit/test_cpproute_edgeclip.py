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
"""Edges cut at a region on the C++ route: ``inside_part``, ``outside_part``,
edges ``&`` polygons and edges ``-`` polygons.

The route's clip (``src/kernel/bridge/edge_clip.cpp``) cuts each edge at
the region vertices inside it and at transversal crossings rounded to the
grid, and sorts the pieces by one boundary rule, reading only the region
rings whose box meets the edge. The oracle is KLayout 0.30.9:

* its own ``Edges`` clip of the same layouts, row for row, on layouts
  whose region is one polygon or a few apart: an edge along a region edge
  from either side, equal polygons, collinear partial overlaps, through a
  region vertex, a region vertex on an edge, corners touching, holes, an
  island in a hole, sloped and off-grid crossings, a region ring of more
  than 64 edges (its edge index), gate stripes over active, an empty
  region and a region placed by an array;
* on regions of overlapping polygons, where the engines cut an edge lying
  inside the region at different points (KLayout at every unmerged region
  edge, this route at none), the covered edges -- the pieces joined where
  they abut -- and the deck's chain ``inside_part(...).width(...)``, whose
  pairs are KLayout's;
* where an edge is cut at a region vertex with material on both sides:
  the route's width of the pieces reads them as merged edges (one edge
  again), so its pairs are KLayout's.
"""

import math
import random
from math import gcd

import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the clip runs on the CPU.
pytestmark = pytest.mark.host

OPS = ("inside_part", "outside_part", "and", "not")
CLIP_COMMANDS = ("inside_part", "outside_part", "__and__", "__sub__", "width")


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (sloped edges)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _diamond(cx, cy, r):
    """A square turned 45 degrees."""
    return [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]


def _comb(x0, y0, teeth, w, gap, h):
    """A comb of ``teeth`` upright teeth on a spine: 4 * teeth + 2 vertices."""
    x = x0 + teeth * (w + gap) - gap
    pts = [(x0, y0), (x, y0)]
    for t in range(teeth - 1, -1, -1):  # loop-ok: fixture
        left = x0 + t * (w + gap)
        pts += [(left + w, y0 + 10 + h), (left, y0 + 10 + h)]
        if t:
            pts += [(left, y0 + 10), (left - gap, y0 + 10)]
    return pts


def _frame(x0, y0, x1, y1, t):
    """A square frame as its four bars: merged, one polygon with a hole."""
    return [_rect(x0, y0, x1, y0 + t), _rect(x0, y1 - t, x1, y1),
            _rect(x0, y0 + t, x0 + t, y1 - t), _rect(x1 - t, y0 + t, x1, y1 - t)]


def _random_field(seed, n):
    """Random boxes and octagons on both layers, overlapping freely."""
    rnd = random.Random(seed)
    a, b = [], []
    for _ in range(n):  # loop-ok: fixture
        x, y = rnd.randint(0, 2000), rnd.randint(0, 2000)
        if rnd.random() < 0.3:
            a.append(_octagon(x, y, rnd.randint(20, 90), rnd.randint(3, 15)))
        else:
            a.append(_rect(x, y, x + rnd.randint(5, 150), y + rnd.randint(5, 150)))
    for _ in range(n // 2):  # loop-ok: fixture
        x, y = rnd.randint(0, 2000), rnd.randint(0, 2000)
        if rnd.random() < 0.3:
            b.append(_octagon(x, y, rnd.randint(30, 200), rnd.randint(5, 40)))
        elif rnd.random() < 0.2:
            b.append(_diamond(x, y, rnd.randint(30, 150)))
        else:
            b.append(_rect(x, y, x + rnd.randint(20, 300), y + rnd.randint(20, 300)))
    return a, b


def _turned(rings, quarters):
    """``rings`` turned by ``quarters`` quarter turns about the origin."""
    out = []
    for ring in rings:  # loop-ok: fixture
        pts = []
        for x, y in ring:  # loop-ok: fixture
            for _ in range(quarters):  # loop-ok: fixture
                x, y = -y, x
            pts.append((x, y))
        out.append(pts)
    return out


def _comb_bars():
    """Bars across the teeth of ``_comb(0, 0, 40, 15, 10, 50)``: short ones low
    and high in a tooth (so the tooth's shortest ray from a piece runs down
    from some and up from others), and one sloped bar over every tooth, clear
    of the short ones, whose crossings fall off the grid."""
    bars = [[(-5, 27), (1000, 40), (1000, 44), (-5, 31)]]
    for t in range(0, 40, 3):  # loop-ok: fixture
        bars += [_rect(25 * t + 5, 15, 25 * t + 20, 22), _rect(25 * t + 5, 46, 25 * t + 20, 53)]
    return bars


def _row_strips():
    """A standard-cell-like region and bars across it: 100 strips 6,000 long and 12 tall (rows of active), among
    10,000 small 4 x 4 boxes; vertical bars across every strip, and short horizontal bars between two of them,
    along a strip's top edge and over a box -- the bars apart from each other, as every case here.

    The region's ring grid (about one cell per ring: ~49 dbu cells) cannot stamp a strip -- it covers over 120
    cells -- so all 100 go to its wide list, which is long enough to get a grid of its own; each query then
    reads the strips that grid finds instead of all of them (``bridge/box_grid.hpp``)."""
    strips = [_rect(0, 40 * j, 6000, 40 * j + 12) for j in range(100)]  # loop-ok: fixture
    boxes = [_rect(60 * i + 30, 40 * j + 20, 60 * i + 34, 40 * j + 24)
             for i in range(100) for j in range(100)]  # loop-ok: fixture
    bars = [_rect(25 + 97 * i, -20, 35 + 97 * i, 4000) for i in range(60)]  # loop-ok: fixture
    bars += [_rect(40 + 97 * k, 40 * j + 6, 115 + 97 * k, 40 * j + 22)
             for j in range(0, 100, 9) for k in range(0, 59, 7)]  # loop-ok: fixture
    return bars, strips + boxes


#: (id, layer-1 rings, layer-2 rings, layer 2 placed by an array or None).
_CASES = [
    ("row-strips",) + _row_strips() + (None,),
    ("along-inside", [_rect(0, 0, 100, 50)], [_rect(0, 0, 200, 100)], None),
    ("along-outside", [_rect(0, 100, 100, 150)], [_rect(0, 0, 200, 100)], None),
    ("equal", [_rect(0, 0, 100, 100)], [_rect(0, 0, 100, 100)], None),
    ("collinear-partial", [_rect(50, -40, 250, 0)], [_rect(0, 0, 200, 100), _rect(220, 0, 300, 80)], None),
    ("through-vertex", [_diamond(100, 100, 100)], [_rect(100, 100, 300, 300)], None),
    ("vertex-on-edge", [_rect(0, 0, 200, 100)], [_diamond(100, 150, 50), _diamond(300, 50, 100)], None),
    ("corner-touch", [_rect(0, 0, 100, 100)], [_rect(100, 100, 200, 200), _rect(-50, 100, 0, 150)], None),
    ("hole-inside", [_rect(130, 130, 160, 160)], _frame(100, 100, 200, 200, 20), None),
    ("hole-across", [_rect(110, 140, 150, 160), _rect(140, 90, 160, 130)], _frame(100, 100, 200, 200, 20), None),
    ("hole-along", [_rect(120, 120, 180, 180)], _frame(100, 100, 200, 200, 20), None),
    ("island-in-hole", [_rect(90, 140, 210, 160)],
     _frame(100, 100, 200, 200, 20) + [_rect(140, 140, 160, 160)], None),
    ("sloped-cross", [_octagon(100, 100, 80, 30), _rect(0, 37, 300, 63)],
     [_rect(60, 0, 140, 300), _diamond(200, 50, 70)], None),
    ("sloped-offgrid", [[(0, 0), (1000, 300), (1000, 310), (0, 10)]], [_rect(777, -50, 900, 400)], None),
    # long 45-degree strips crossed by long horizontal bars: each strip side reaches a bar along about one unit
    # only, while its box spans most of the bar's pieces (the walk selects by reach, not by box)
    ("mesh45", [_rect(-10, y, 900, y + 3) for y in (100, 201, 302)],  # loop-ok: fixture
     [[(20 * i, 0), (20 * i + 8, 0), (20 * i + 408, 400), (20 * i + 400, 400)] for i in range(20)], None),
    ("comb-region", [_rect(0, 30, 2000, 45), _rect(5, -20, 18, 300)], [_comb(0, 0, 40, 15, 10, 50)], None),
    ("gate-stripes", [_rect(10 + 40 * i, -30, 23 + 40 * i, 130) for i in range(20)],  # loop-ok: fixture
     [_rect(0, 0, 800, 100), _rect(0, 120, 800, 160)], None),
    ("empty-region", [_rect(0, 0, 100, 100)], [], None),
    ("array-region", [_rect(5 + 30 * i, -10, 15 + 30 * i, 500) for i in range(12)],  # loop-ok: fixture
     [_rect(0, 0, 50, 40)], (6, 8, 60, 55)),
] + [(f"comb-turned{q}", _turned(_comb_bars(), q), _turned([_comb(0, 0, 40, 15, 10, 50)], q), None)
     for q in range(4)]  # loop-ok: fixture

#: Regions of overlapping polygons (where the engines' cut granularity differs).
_FIELDS = [(f"random{seed}",) + _random_field(seed, 120) + (None,) for seed in (1, 2, 3)]  # loop-ok: fixture


def _write(case, path):
    """The case as a GDS: layer 1 in TOP, layer 2 in TOP or in an arrayed cell."""
    import _gdsgen as g
    import _layoutgen

    _name, a, b, arr = case
    body = b"".join(g.boundary(1, 0, r) for r in a)  # loop-ok: fixture
    cells = b""
    if arr is None:
        body += b"".join(g.boundary(2, 0, r) for r in b)  # loop-ok: fixture
    else:
        cols, rows, cs, rs = arr
        cells = g.structure("LEAF", b"".join(g.boundary(2, 0, r) for r in b))  # loop-ok: fixture
        body += g.aref("LEAF", 0, 0, cols, rows, cs, rs)
    return _layoutgen.write(path, g.library(cells + g.structure("TOP", body)))


def _rows(layer):
    """An edge layer's edges as sorted ``(x1, y1, x2, y2)`` rows."""
    ea = layer.edge_array
    cols = [c.tolist() for c in (ea.x1, ea.y1, ea.x2, ea.y2)]  # loop-ok: four
    return sorted(zip(*cols))


def _pairs(layer):
    """An edge-pair layer as sorted pairs, each pair's two edges sorted."""
    ep = layer.edge_pair_array
    cols = [c.tolist() for c in (ep.a_x1, ep.a_y1, ep.a_x2, ep.a_y2,  # loop-ok: eight
                                 ep.b_x1, ep.b_y1, ep.b_x2, ep.b_y2)]
    return sorted(tuple(sorted((r[:4], r[4:]))) for r in zip(*cols))  # loop-ok: rows


def _joined(rows):
    """Collinear pieces of one direction that abut, joined: the edges they cover."""
    lines = {}
    for x1, y1, x2, y2 in rows:  # loop-ok: fixture
        k = gcd(abs(x2 - x1), abs(y2 - y1)) or 1
        ux, uy = (x2 - x1) // k, (y2 - y1) // k
        lines.setdefault((ux, uy, ux * y1 - uy * x1), []).append(
            (ux * x1 + uy * y1, ux * x2 + uy * y2, (x1, y1), (x2, y2)))
    out = []
    for parts in lines.values():  # loop-ok: fixture
        parts.sort()
        lo, hi, start, end = parts[0]
        for p in parts[1:]:  # loop-ok: fixture
            if p[0] <= hi:
                if p[1] > hi:
                    hi, end = p[1], p[3]
            else:
                out.append(start + end)
                lo, hi, start, end = p
        out.append(start + end)
    return sorted(out)


def _ours(path):
    """Every clip's rows and the width chain's pairs on the route, and the clip fallbacks it took."""
    before = cpproute.route_counts()["fallback"]
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    e = a.to_edges()
    got = {"inside_part": _rows(e.inside_part(b)), "outside_part": _rows(e.outside_part(b)),
           "and": _rows(e & b), "not": _rows(e - b),
           "width": _pairs(e.inside_part(b).width(0.03, metric=davinci.euclidean)),
           "plain-width": _pairs(e.width(0.03, metric=davinci.euclidean))}
    after = cpproute.route_counts()["fallback"]
    return got, sum(after.get(k, 0) - before.get(k, 0) for k in CLIP_COMMANDS)  # loop-ok: four


def _klayouts(path):
    """KLayout 0.30.9's own answers to the same clips and width chain."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    ra = kdb.Region(top.begin_shapes_rec(ly.layer(1, 0)))
    rb = kdb.Region(top.begin_shapes_rec(ly.layer(2, 0)))
    e = ra.edges()
    got = {}
    for op, r in (("inside_part", e.inside_part(rb)), ("outside_part", e.outside_part(rb)),  # loop-ok: four
                  ("and", e & rb), ("not", e - rb)):
        got[op] = sorted((x.p1.x, x.p1.y, x.p2.x, x.p2.y) for x in r.each())
    for name, edges in (("width", e.inside_part(rb)), ("plain-width", e)):  # loop-ok: two
        w = edges.width_check(30, False, kdb.Metrics.Euclidian)
        got[name] = sorted(tuple(sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                                         (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
                           for p in w.each())  # loop-ok: rows
    return got


@pytest.fixture(scope="module")
def _layouts(tmp_path_factory):
    """Every case written once: ``{id: path}``."""
    root = tmp_path_factory.mktemp("edgeclip")
    return {c[0]: _write(c, str(root / f"{c[0]}.gds")) for c in _CASES + _FIELDS}  # loop-ok: fixture


class TestTheClipIsKLayouts:
    """One polygon or a few apart: the route's pieces are KLayout's, row for row."""

    @pytest.mark.parametrize("case", [c[0] for c in _CASES])
    def test_every_clip(self, _layouts, case):
        _have, fell = _ours(_layouts[case])
        assert fell == 0

    @pytest.mark.parametrize("case", [c[0] for c in _CASES])
    def test_klayout_cuts_and_sorts_the_same(self, _layouts, case):
        have, _ = _ours(_layouts[case])
        assert have == _klayouts(_layouts[case])

    def test_the_cases_cut(self, _layouts):
        """The fixture is not vacuous: edges are cut, kept and dropped, and pairs are found."""
        have, _ = _ours(_layouts["comb-region"])
        assert len(have["inside_part"]) > 40 and len(have["outside_part"]) > 40
        assert len(have["width"]) > 40

    def test_the_row_strips_fill_a_wide_list(self, _layouts):
        """``row-strips`` reaches the wide list's own grid: its ring grid (the cell counts of
        ``bridge/box_grid.hpp``) leaves more than 64 strips unstamped, and the bars are cut at every strip."""
        _bars, region = _row_strips()
        n = len(region)
        span_x, span_y = 6000, 40 * 99 + 24  # the region's extent, from (0, 0)
        cols = min(max(math.ceil(math.sqrt(n * (span_x + 1) / (span_y + 1))), 1), n)
        rows = min(max(math.ceil(n / cols), 1), n)
        cell_w, cell_h = span_x // cols + 1, span_y // rows + 1
        covered = [(r[1][0] // cell_w - r[0][0] // cell_w + 1) * (r[2][1] // cell_h - r[0][1] // cell_h + 1)
                   for r in region]  # loop-ok: fixture
        assert sum(1 for c in covered if c > 64) == 100  # loop-ok: fixture
        have, _ = _ours(_layouts["row-strips"])
        assert len(have["inside_part"]) > 60 * 100 and len(have["outside_part"]) > 60 * 100

    def test_the_wide_list_grid_answers_as_its_scan(self, _layouts):
        """The wide strips read through their own grid or by the plain scan of the list: the same pieces and pairs."""
        before = _kernel._box_grid_wide_index(False)
        try:
            scanned, _ = _ours(_layouts["row-strips"])
        finally:
            _kernel._box_grid_wide_index(before)
        assert before is True
        indexed, _ = _ours(_layouts["row-strips"])
        assert indexed == scanned


class TestOverlappingRegions:
    """Overlapping region polygons: the engines cut inside the region at different points.

    KLayout cuts an edge where it crosses any UNMERGED region edge, this
    route at none -- so the rows differ while the edges they cover do not,
    and the deck's chain ``inside_part(...).width(...)`` -- whose reference
    merges the pieces before it measures -- answers KLayout's pairs on this
    route.
    """

    @pytest.mark.parametrize("case", [c[0] for c in _FIELDS])
    def test_the_covered_edges_are_everyones(self, _layouts, case):
        have, fell = _ours(_layouts[case])
        ref = _klayouts(_layouts[case])
        assert fell == 0
        for op in OPS:  # loop-ok: four
            assert _joined(have[op]) == _joined(ref[op]), op
            assert len(have[op]) > 100

    @pytest.mark.parametrize("case", [c[0] for c in _FIELDS])
    def test_the_width_chain_is_klayouts(self, _layouts, case):
        have, _ = _ours(_layouts[case])
        ref = _klayouts(_layouts[case])
        assert have["width"] == ref["width"]
        assert have["plain-width"] == ref["plain-width"]
        assert len(have["width"]) > 10

    def test_no_cut_on_a_stitched_cut_line(self, _layouts):
        """A hole's cut line is not region outline: the route's edge crosses it uncut."""
        have, _ = _ours(_layouts["random1"])
        assert (1114, 1494, 1114, 1522) in have["inside_part"]


#: An edge cut at a region vertex with region material on BOTH sides of the
#: vertex: both pieces are inside, and a width of the pieces must read them as
#: one edge again (merged edges), as the reference does. (id, layer-1 rings,
#: layer-2 rings, None).
_SPLIT_CASES = [
    # a reflex vertex of the region lies on the bar's lower edge
    ("reflex-split", [_rect(20, 90, 180, 100)], [[(0, 0), (200, 0), (200, 200), (100, 100), (0, 200)]], None),
    # reflex vertices on both of the bar's long edges
    ("reflex-split2", [_rect(20, 90, 180, 100)],
     [[(0, -100), (100, 90), (200, -100), (200, 200), (100, 100), (0, 200)]], None),
    # a sloped bar through an L's reflex corner
    ("reflex-diag", [[(50, 150), (150, 50), (157, 57), (57, 157)]],
     [[(0, 0), (200, 0), (200, 100), (100, 100), (100, 200), (0, 200)]], None),
    # a sloped bar through the common corner of two squares
    ("pinch-diag", [[(0, 20), (10, 10), (190, 190), (180, 200)]],
     [_rect(0, 0, 100, 100), _rect(100, 100, 200, 200)], None),
]

_METRICS = (("euclidean", "Euclidian"), ("projection", "Projection"), ("square", "Square"))


def _width_chains(path):
    """The clip rows and ``inside_part(b).width(30 dbu)`` per metric, on the route."""
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    pieces = a.to_edges().inside_part(b)
    got = {"inside_part": _rows(pieces)}
    for ours, _theirs in _METRICS:  # loop-ok: three
        got[ours] = _pairs(pieces.width(0.03, metric=getattr(davinci, ours)))
    return got


def _klayout_width_chains(path):
    """KLayout 0.30.9's answers to :func:`_width_chains`."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    ra = kdb.Region(top.begin_shapes_rec(ly.layer(1, 0)))
    rb = kdb.Region(top.begin_shapes_rec(ly.layer(2, 0)))
    pieces = ra.edges().inside_part(rb)
    got = {"inside_part": sorted((x.p1.x, x.p1.y, x.p2.x, x.p2.y) for x in pieces.each())}
    for ours, theirs in _METRICS:  # loop-ok: three
        w = pieces.width_check(30, False, getattr(kdb.Metrics, theirs))
        got[ours] = sorted(tuple(sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                                         (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
                           for p in w.each())  # loop-ok: rows
    return got


@pytest.fixture(scope="module")
def _split_layouts(tmp_path_factory):
    """Every split case written once: ``{id: path}``."""
    root = tmp_path_factory.mktemp("edgesplit")
    return {c[0]: _write(c, str(root / f"{c[0]}.gds")) for c in _SPLIT_CASES}  # loop-ok: fixture


class TestAnEdgeWidthReadsMergedEdges:
    """Pieces split at a region vertex inside the region count as one edge in a width."""

    @pytest.mark.parametrize("case", [c[0] for c in _SPLIT_CASES])
    def test_the_split_and_the_width_are_klayouts(self, _split_layouts, case):
        have = _width_chains(_split_layouts[case])
        ref = _klayout_width_chains(_split_layouts[case])
        assert have == ref
        assert len(have["euclidean"]) >= 1

    @pytest.mark.parametrize("case", [c[0] for c in _SPLIT_CASES])
    def test_the_edge_is_split(self, _split_layouts, case):
        """The fixture is not vacuous: the clip itself keeps the split, collinear pieces."""
        rows = _width_chains(_split_layouts[case])["inside_part"]
        assert len(_joined(rows)) < len(rows)


#: Edge collections on shared lines, given straight to the width: (id, rows).
#: The reference reads a collection as a signed cover of each line -- an edge
#: and its reverse cancel where they overlap, a zero-length edge on a merged
#: stretch is nothing --
#: and the C++ route's width reads it the same way. ``_FACES_UP`` and
#: ``_FACES_DOWN`` are partners within 30 dbu of y = 0 on either side.
_FACES_UP = (150, -20, 0, -20)
_FACES_DOWN = (0, 20, 150, 20)
_COVER_CASES = [
    ("anti-exact", [(0, 0, 100, 0), (100, 0, 0, 0), _FACES_UP, _FACES_DOWN]),
    ("anti-overlap", [(0, 0, 100, 0), (150, 0, 50, 0), _FACES_UP, _FACES_DOWN]),
    ("anti-inside", [(0, 0, 150, 0), (100, 0, 50, 0), _FACES_UP, _FACES_DOWN]),
    ("anti-no-partner", [(0, 0, 100, 0), (150, 0, 50, 0)]),
    ("anti-heads-touch", [(0, 0, 100, 0), (200, 0, 100, 0), (200, -20, 0, -20), (0, 20, 200, 20)]),
    ("anti-twice", [(0, 0, 100, 0), (0, 0, 100, 0), (100, 0, 0, 0), _FACES_UP, _FACES_DOWN]),
    ("slope-anti", [(0, 0, 60, 120), (100, 200, 30, 60), (118, 191, 18, -9)]),
    ("vertical-mixed", [(0, 0, 0, 100), (0, 100, 0, 50), (0, 100, 0, 200), (-20, 200, -20, 0), (20, 0, 20, 200)]),
    ("zero-length", [(0, 0, 100, 0), (50, 0, 50, 0), (100, 0, 150, 0), _FACES_UP]),
    ("same-overlap", [(0, 0, 100, 0), (50, 0, 150, 0), _FACES_UP]),
    ("same-gap", [(0, 0, 100, 0), (101, 0, 150, 0), _FACES_UP]),
    ("chain-unsorted", [(100, 0, 150, 0), (0, 0, 50, 0), (50, 0, 100, 0), _FACES_UP]),
]

#: Zero-length edges no merged stretch holds: (id, rows). The reference pairs
#: each as a point, and the C++ route preserves its exact markers.
_LONE_DOT_CASES = [
    ("lone-dot", [(50, 0, 50, 0), _FACES_UP]),
    ("lone-dot-between", [(50, 0, 50, 0), _FACES_UP, _FACES_DOWN]),
    ("dot-past-an-end", [(0, 0, 100, 0), (120, 0, 120, 0), _FACES_UP, _FACES_DOWN]),
    ("dot-on-a-cancelled-stretch", [(0, 0, 100, 0), (100, 0, 0, 0), (50, 0, 50, 0), _FACES_UP, _FACES_DOWN]),
    ("dot-near-a-slope", [(40, 10, 40, 10), (0, 0, 100, 40)]),
]


@pytest.fixture(scope="module")
def _an_edge_layer(tmp_path_factory):
    """A registered edge layer to build edge collections like (any layout)."""
    path = _write(("one", [_rect(0, 0, 10, 10)], [], None), str(tmp_path_factory.mktemp("cover") / "one.gds"))
    return davinci.Layout(path).read_layer(1, 0).to_edges()


class TestAnEdgeCollectionIsASignedCover:
    """The width of an edge collection reads each line's signed cover, as the reference does."""

    @pytest.mark.parametrize("case", [c[0] for c in _COVER_CASES])
    def test_the_width_is_klayouts(self, _an_edge_layer, case):
        import klayout.db as kdb
        import numpy as np

        rows = dict(_COVER_CASES)[case]
        edges = kdb.Edges()
        for r in rows:  # loop-ok: fixture
            edges.insert(kdb.Edge(*r))
        before = sum(cpproute.route_counts()["fallback"].values())
        for ours, theirs in _METRICS:  # loop-ok: three
            layer = cpproute._edge_layer(_an_edge_layer, np.array(rows, np.int64).reshape(-1, 4))
            have = _pairs(layer.width(0.03, metric=getattr(davinci, ours)))
            ref = sorted(tuple(sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                                       (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
                         for p in edges.width_check(30, False, getattr(kdb.Metrics, theirs)).each())  # loop-ok: rows
            assert have == ref, ours
        assert sum(cpproute.route_counts()["fallback"].values()) == before

    @pytest.mark.parametrize("case", [c[0] for c in _LONE_DOT_CASES])
    def test_a_lone_dot_matches_the_reference(self, _an_edge_layer, case):
        """Lone point edges survive the signed cover and pair in every metric."""
        import klayout.db as kdb
        import numpy as np

        rows = dict(_LONE_DOT_CASES)[case]
        dots = {r for r in rows if r[:2] == r[2:]}
        edges = kdb.Edges()
        for r in rows:  # loop-ok: fixture
            edges.insert(kdb.Edge(*r))
        dotted = 0
        for ours, theirs in _METRICS:  # loop-ok: three
            layer = cpproute._edge_layer(_an_edge_layer, np.array(rows, np.int64).reshape(-1, 4))
            have = _pairs(layer.width(0.03, metric=getattr(davinci, ours)))
            ref = sorted(tuple(sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                                       (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
                         for p in edges.width_check(30, False, getattr(kdb.Metrics, theirs)).each())  # loop-ok: rows
            without = [p for p in ref if not dots.intersection(p)]
            dotted += len(ref) - len(without)
            assert have == ref, ours
        assert dotted > 0, "the reference no longer pairs the dot"


@pytest.fixture
def box_limit():
    """The box-grid limit, restored afterwards.

    Yields
    ------
    callable
        ``set(n)``: the most boxes one grid may hold until the test ends.
    """
    before = _kernel._box_grid_limit()
    yield _kernel._box_grid_limit
    _kernel._box_grid_limit(before)


class TestFallbacks:
    """What the route does not take: a slower path or a refusal."""

    @pytest.mark.parametrize("limit", [0, 100], ids=["no-ring", "few-edges"])
    def test_a_region_past_the_box_grid(self, _layouts, box_limit, limit):
        """An unavailable optional index uses the native scan and keeps exact pieces."""
        want = _klayouts(_layouts["comb-region"])
        box_limit(limit)
        have, fell = _ours(_layouts["comb-region"])
        assert fell == 0
        assert {k: have[k] for k in OPS} == {k: want[k] for k in OPS}  # loop-ok: four

    def test_the_region_must_be_polygons(self, _layouts):
        layout = davinci.Layout(_layouts["equal"])
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        with pytest.raises(TypeError):
            a.to_edges().inside_part(b.to_edges())

    def test_the_receiver_must_be_edges(self, _layouts):
        layout = davinci.Layout(_layouts["equal"])
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        with pytest.raises(TypeError):
            a.inside_part(b)

    @pytest.mark.parametrize("marker", ["shielded", "transparent", "negative"])
    def test_an_edge_width_option_the_body_refuses(self, _layouts, marker):
        """Shielding and negative output on an edge receiver: refused."""
        layout = davinci.Layout(_layouts["gate-stripes"])
        edges = layout.read_layer(1, 0).to_edges()
        with pytest.raises((TypeError, ValueError)):
            edges.width(0.03, getattr(davinci, marker))

    def test_an_unknown_choice_is_refused(self):
        region = _kernel.Region.empty(1 << 16)
        edges = region.to_edges()
        with pytest.raises(ValueError):
            region.clip_edges(edges, "inside")
