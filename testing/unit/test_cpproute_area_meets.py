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
"""The C++ route's ``not_outside`` / ``outside``, ``merged`` and ``join``.

A deep layout -- one cell placed plain, rotated, mirrored and as an array,
plus partners drawn in the top cell that meet only some placed copies --
holds every case the area test separates: overlap, a touch along an edge,
a touch at a corner, containment, two abutting receiver boxes that are ONE
merged polygon, and two abutting partner boxes that overlap it across the
seam. Each command runs on the C++ route, held to the count and the area
(dbu^2) KLayout 0.30.9 answers for the same file and the same calls
(``_KLAYOUT``).

The ``route`` fixture never flattens by ratio
(``flat_ratio_force_flattening = 0``); the C++ route also answers the deep
layers at the session's threshold (``TestTheRouteAnswersADeepLayer``).
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

#: KLayout 0.30.9 on ``_write``'s file: ``(flatten.count, area in dbu^2)``,
#: the same in deep and flat mode except ``join_minus``, which deep mode
#: answers as 42 pieces cut per cell over the same 44,470,000 dbu^2 (flat
#: mode: 36, the pieces both routes answer).
_KLAYOUT = {
    "not_outside": (23, 30000000),
    "outside": (20, 20000000),
    "merged": (43, 50000000),
    "merged_interacting": (37, 44000000),
    "join_minus": (36, 44470000),
    "not_outside_and": (24, 9030000),
    # `_write_giant`'s file (one cell): the holed grid and the kissing chain
    # are one polygon each
    "giant_merged": (2, 133178000000),
    "giant_holes": (3922, 3922000000),
}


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


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test on the C++ route, deep, the session's mode afterwards.

    Yields
    ------
    str
        The route.
    """
    before = (settings.mode, settings.flat_ratio_force_flattening)
    settings.mode = "deep"
    settings.flat_ratio_force_flattening = 0.0
    yield request.param
    settings.mode, settings.flat_ratio_force_flattening = before


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _cell():
    """The placed cell: receivers on 1/0, partners on 2/0, a mask on 3/0.

    Returns
    -------
    bytes
        Its elements.
    """
    return b"".join((
        # two abutting receiver boxes, one merged polygon, and two abutting
        # partner boxes overlapping it across the seam
        _box(1, 0, 0, 1000, 1000), _box(1, 1000, 0, 2000, 1000),
        _box(2, 900, 200, 1000, 300), _box(2, 1000, 200, 1100, 300),
        # an overlap, a touch along an edge, a touch at a corner, containment
        _box(1, 3000, 0, 4000, 1000), _box(2, 3500, 500, 4500, 1500),
        _box(1, 5000, 0, 6000, 1000), _box(2, 6000, 0, 6500, 1000),
        _box(1, 7000, 0, 8000, 1000), _box(2, 8000, 1000, 8500, 1500),
        _box(1, 9000, 0, 10000, 1000), _box(2, 8900, -100, 10100, 1100),
        # a receiver no partner reaches, and the mask a join adds
        _box(1, 11000, 0, 12000, 1000), _box(3, 11500, 0, 12500, 1000),
    ))


def _write(path):
    """Write the layout: the cell placed four ways, partners in the top.

    Parameters
    ----------
    path : str
        The GDS file.

    Returns
    -------
    str
        ``path``.
    """
    top = b"".join((
        g.sref("A", 0, 0),
        g.sref("A", 40000, 0, angle=90.0),
        g.sref("A", 0, 20000, reflect=True),
        g.aref("A", 0, 40000, 2, 2, 20000, 5000),
        # the rotated copy's edge-touching receiver (5000..6000 x 0..1000
        # -> 39000..40000 x 5000..6000) overlapped from the top, and its
        # unreached one (11000..12000 -> 39000..40000 x 11000..12000)
        # touched along an edge only
        _box(2, 39400, 5400, 39600, 5600),
        _box(2, 40000, 11000, 40500, 12000),
        # a receiver of the top's own, overlapped by two partners
        _box(1, 60000, 60000, 61000, 61000),
        _box(2, 60900, 60000, 61500, 60500), _box(2, 59500, 60500, 60100, 61000),
    ))
    return _layoutgen.write(path, g.library(
        g.structure("A", _cell()) + g.structure("TOP", top)))


def _count_area(layer):
    """``(polygons, area)`` of a layer's flat projection.

    Returns
    -------
    tuple of int
        The flat rows' count and the area in dbu^2: what KLayout's
        ``flatten.count`` and ``area`` state, whichever route kept the
        answer in the cells.
    """
    flat = layer.as_flat()
    return int(flat.size), int(layer.area().value) if flat.size else 0


def _layers(tmp_path):
    """The layout's three layers, read on the current route.

    Returns
    -------
    tuple of Layer
        Receivers, partners, mask.
    """
    layout = davinci.Layout(_write(str(tmp_path / "meets.gds")))
    return layout.read_layer(1, 0), layout.read_layer(2, 0), \
        layout.read_layer(3, 0)


class TestTheAreaMeets:
    """``not_outside`` and ``outside`` read area, merged."""

    def test_not_outside(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        before = cpproute.route_counts()["cpp"].get("not_outside", 0)
        got = rec.not_outside(part)
        assert _count_area(got) == _KLAYOUT["not_outside"]
        routed = cpproute.route_counts()["cpp"].get("not_outside", 0) - before
        assert routed == 1

    def test_outside(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(rec.outside(part)) == _KLAYOUT["outside"]

    def test_the_two_split_every_merged_polygon(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(rec.not_outside(part))[0] \
            + _count_area(rec.outside(part))[0] == _KLAYOUT["merged"][0]

    def test_a_boolean_of_the_selection(self, route, tmp_path):
        # pSD.c1's shape: the selection is read by the next routed command
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(rec.not_outside(part) & part) \
            == _KLAYOUT["not_outside_and"]

    def test_overlapping_is_not_outside(self, route, tmp_path):
        # one set: KLayout's not_outside answer
        rec, part, _mask = _layers(tmp_path)
        before = cpproute.route_counts()["cpp"].get("overlapping", 0)
        assert _count_area(rec.overlapping(part)) == _KLAYOUT["not_outside"]
        routed = cpproute.route_counts()["cpp"].get("overlapping", 0) - before
        assert routed == 1

    def test_not_overlapping_is_outside(self, route, tmp_path):
        # a neighbour touching along an edge or at a corner is kept
        rec, part, _mask = _layers(tmp_path)
        before = cpproute.route_counts()["cpp"].get("not_overlapping", 0)
        assert _count_area(rec.not_overlapping(part)) == _KLAYOUT["outside"]
        routed = cpproute.route_counts()["cpp"].get("not_overlapping", 0) - before
        assert routed == 1

    def test_overlapping_on_edges_is_refused_by_the_native_interface(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        edges = rec.to_edges()
        before = cpproute.route_counts()["fallback"].get("overlapping", 0)
        with pytest.raises(TypeError):
            edges.overlapping(part)
        fallen = cpproute.route_counts()["fallback"].get("overlapping", 0)
        assert fallen == before

    def test_an_edge_receiver_is_native(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        edges = rec.to_edges()
        before = cpproute.route_counts()["fallback"].get("not_outside", 0)
        edges.not_outside(part)
        fallen = cpproute.route_counts()["fallback"].get("not_outside", 0)
        assert fallen == before


def _rows_built(layer):
    """Whether a layer holds its row columns (no read of them builds them).

    Returns
    -------
    bool
        True once the layer's ``sizes`` column is set.
    """
    try:
        object.__getattribute__(layer, "_sizes")
    except AttributeError:
        return False
    return True


class TestTheMerge:
    """``merged()`` of a read: the region for routed commands, rows later."""

    def test_merged(self, route, tmp_path):
        rec, _part, _mask = _layers(tmp_path)
        assert _count_area(rec.merged()) == _KLAYOUT["merged"]

    def test_the_view_is_kept(self, route, tmp_path):
        rec, _part, _mask = _layers(tmp_path)
        assert rec.merged() is rec.merged()

    def test_the_view_survives_a_selection(self, route, tmp_path):
        # a routed selection between two calls once replaced the kept view
        # with its own reference owner: the second call held other rows
        rec, part, _mask = _layers(tmp_path)
        view = rec.merged()
        rec.interacting(part)
        assert rec.merged() is view

    def test_selections_name_the_same_rows_in_any_order(self, route,
                                                        tmp_path):
        # before the view, after it, and of the view: one stored-row array
        rec, part, _mask = _layers(tmp_path)
        first = rec.interacting(part)
        view = rec.merged()
        later = rec.interacting(part)
        of_view = view.interacting(part)
        keys = {layer._row_identity()[0]  # loop-ok: three layers
                for layer in (first, later, of_view)}
        assert len(keys) == 1

    def test_the_view_then_a_selection_names_one_array(self, route,
                                                       tmp_path):
        rec, part, _mask = _layers(tmp_path)
        view = rec.merged()
        of_receiver = rec.interacting(part)
        of_view = view.interacting(part)
        assert of_receiver._row_identity()[0] \
            == of_view._row_identity()[0]
        assert rec.merged() is view

    def test_the_pad_exit_shape(self, route, tmp_path):
        # Pad.fR's shape: the merged metal, then a routed selection; on the
        # C++ route the merge's rows are never built
        rec, part, _mask = _layers(tmp_path)
        view = rec.merged()
        assert _count_area(view.interacting(part)) \
            == _KLAYOUT["merged_interacting"]
        assert not _rows_built(view)

    def test_the_rows_are_klayouts(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        view = rec.merged()
        view.interacting(part)
        assert (int(view.size), int(view.area().value)) \
            == _KLAYOUT["merged"]
        assert _rows_built(view) or view._cpp_hollow()

    def test_an_overlap_count_is_the_and(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(rec.join(part).merged(2))[1] \
            == _count_area(rec & part)[1]

    def test_forgetting_the_merge_keeps_the_receiver(self, route, tmp_path):
        rec, part, _mask = _layers(tmp_path)
        both = rec & part
        want = _count_area(both)
        both.merged().forget()
        assert _count_area(both) == want


class TestTheRouteAnswersADeepLayer:
    """At the default threshold the C++ route answers the deep reads."""

    @pytest.fixture(autouse=True)
    def _the_cpp_route(self):
        """Deep, at the session's flattening threshold.

        Yields
        ------
        None
            Nothing.
        """
        before = settings.mode
        settings.mode = "deep"
        yield
        settings.mode = before

    @pytest.mark.parametrize("name", ["not_outside", "outside"])
    def test_the_area_meets(self, tmp_path, name):
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(getattr(rec, name)(part)) == _KLAYOUT[name]

    def test_the_merge_read_by_a_routed_command(self, tmp_path):
        # a routed consumer reads the merge's region and never asks for
        # its rows
        rec, part, _mask = _layers(tmp_path)
        assert _count_area(rec.merged().interacting(part)) \
            == _KLAYOUT["merged_interacting"]


def _write_giant(path):
    """Write two clusters too big for one merge call: they merge in bands.

    Parameters
    ----------
    path : str
        The GDS file.

    Returns
    -------
    str
        ``path``: on 1/0 a 370 x 370 grid of abutting 1,000 dbu boxes with
        3,922 isolated boxes left out (3,922 holes, some on the bands'
        seams) -- 132,978 rings in one cluster, past the span merge's
        131,072-ring band threshold -- and beside it a diagonal chain of
        20,000 boxes touching only at corners, merged as one cluster.
    """
    grid = [_box(1, 1000 * i, 1000 * j, 1000 * i + 1000, 1000 * j + 1000)
            for i in range(370) for j in range(370)
            if not (0 < i < 369 and 0 < j < 369 and i % 7 == 3 and j % 5 == 2)]
    chain = [_box(1, 400000 + 100 * k, 100 * k, 400100 + 100 * k, 100 * k + 100)
             for k in range(20000)]
    return _layoutgen.write(path, g.library(
        g.structure("TOP", b"".join(grid + chain))))


class TestAGiantClusterMergesInBands:
    """The route's read merge of a cluster past 131,072 rings, in bands."""

    @pytest.mark.parametrize("compute", ["cpp"])
    def test_the_merge(self, tmp_path, compute):
        layout = davinci.Layout(_write_giant(str(tmp_path / "giant.gds")))
        rec = layout.read_layer(1, 0)
        # a routed consumer on the C++ route: less an absent layer, the
        # answer is the merged region itself
        got = rec - layout.read_layer(9, 0)
        assert _count_area(got) == _KLAYOUT["giant_merged"]
        assert _count_area(got.holes()) == _KLAYOUT["giant_holes"]


#: A ring that crosses itself at (5075, 1022.5): a small lobe left of the
#: crossing, a big one right of it. Its signed area is the big lobe's, so
#: oriented by it the small lobe winds -1.
_FIGURE_8 = [(5000, 1000), (5300, 1090), (5300, 1000), (5000, 1030)]


def _write_figure_8(path, chain, cover=True):
    """Write the figure-8 and a rectangle over its small lobe, on 1/0.

    Parameters
    ----------
    path : str
        The GDS file.
    chain : int
        How many abutting 1,000 dbu boxes run under them (the figure-8
        sits on the chain's top edge): 0 for a cluster of the two rings,
        140,000 for one past the band threshold, where the rectangle --
        reaching to x = 100,000,000 -- is ordered into a band far right of
        the figure-8's.
    cover : bool, optional
        False writes the figure-8 alone (with no chain: a cluster of one).

    Returns
    -------
    str
        ``path``.
    """
    right = 100000000 if chain else 6000
    elements = [_box(1, 1000 * i, 0, 1000 * i + 1000, 1000)
                for i in range(chain)]
    elements.append(g.boundary(1, 0, _FIGURE_8))
    if cover:
        elements.append(_box(1, 4990, 1000, right, 1040))
    return _layoutgen.write(path, g.library(
        g.structure("TOP", b"".join(elements))))


#: A keyhole as a layout writer emits a polygon with a hole: the outer
#: contour counter-clockwise, a cut line up to the hole, the hole
#: clockwise, and back down the cut -- a ring that only TOUCHES itself.
_KEYHOLE = [(0, 0), (500, 0), (500, 400), (400, 400), (400, 600), (600, 600),
            (600, 400), (500, 400), (500, 0), (1000, 0), (1000, 1000),
            (0, 1000)]


class TestARingThatMeetsItself:
    """A figure-8 merged with a ring that covers its negative lobe.

    KLayout fills each polygon by itself, so the lobe is covered twice and
    the answer has no hole. A single union of the two rings sums their
    windings, -1 + 1 = 0 over the lobe, and opened a false hole there; in
    bands the two rings were unioned apart and the hole was not there -- the
    same geometry answered two ways around the band threshold. The C++
    route resolves a ring that crosses itself by itself first.
    """

    #: KLayout 0.30.9 (deep and flat) on ``_write_figure_8``'s files:
    #: ``(polygons, area in dbu^2, holes)``; "alone" without the cover.
    _KLAYOUT = {0: (1, 44575, 0), 140000: (1, 143999804575, 0),
                "alone": (1, 11250, 0)}

    #: How far this answer's area may lie from KLayout's: the crossing is
    #: off the grid, and the C++ route rounds it to a vertex before the
    #: union with the rectangle, which moves the big lobe's upper edge by
    #: under a dbu where it leaves the rectangle.
    _ROUNDING = 100

    @pytest.mark.parametrize("chain", [0, 140000])
    def test_no_false_hole(self, tmp_path, chain):
        layout = davinci.Layout(
            _write_figure_8(str(tmp_path / "figure8.gds"), chain))
        got = layout.read_layer(1, 0) - layout.read_layer(9, 0)
        count, area = _count_area(got)
        holes = int(got.holes().as_flat().size)
        want_count, want_area, want_holes = self._KLAYOUT[chain]
        assert (count, holes) == (want_count, want_holes)
        assert abs(area - want_area) <= self._ROUNDING

    def test_alone(self, tmp_path):
        # a cluster of one: not tested, its cluster's union is its own
        layout = davinci.Layout(_write_figure_8(
            str(tmp_path / "figure8.gds"), 0, cover=False))
        got = layout.read_layer(1, 0) - layout.read_layer(9, 0)
        count, area = _count_area(got)
        holes = int(got.holes().as_flat().size)
        assert (count, area, holes) == self._KLAYOUT["alone"]

    @pytest.mark.parametrize("compute", ["cpp"])
    def test_a_keyhole_beside_another_ring(self, tmp_path, compute):
        # touches itself only, so it enters the union as it is; the ring
        # abutting it on the right makes a cluster of two
        layout = davinci.Layout(_layoutgen.write(
            str(tmp_path / "keyhole.gds"), g.library(g.structure(
                "TOP", g.boundary(1, 0, _KEYHOLE)
                + _box(1, 1000, 0, 1500, 1000)))))
        got = layout.read_layer(1, 0) - layout.read_layer(9, 0)
        count, area = _count_area(got)
        holes = got.holes()
        hole_count, hole_area = _count_area(holes)
        assert (count, area) == (1, 1500 * 1000 - 200 * 200)
        assert (hole_count, hole_area) == (1, 200 * 200)


def _winds_one_way(ring):
    """Whether a ring winds 0 or s (one sign) around every sample off it.

    Exact winding numbers at off-lattice points (3 x 3 per unit cell of a
    small grid, one per cell of a larger one), with the ring scaled by
    1,009 so no sample lands on a vertex; a sample on an edge is skipped.

    Parameters
    ----------
    ring : list of (int, int)
        Small non-negative coordinates (below 1,000).

    Returns
    -------
    bool
        False when some sample winds 2 or more, or samples wind both ways.
    """
    scale = 1009
    pts = np.asarray(ring, dtype=np.int64)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    steps = 3 if (x1 - x0) * (y1 - y0) <= 400 else 1
    gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
    offsets = [(131 + 337 * a, 97 + 331 * b)
               for a in range(steps) for b in range(steps)]
    sx = np.concatenate([gx.ravel() * scale + ox for ox, _ in offsets])
    sy = np.concatenate([gy.ravel() * scale + oy for _, oy in offsets])
    winding = np.zeros(sx.shape, dtype=np.int64)
    on_edge = np.zeros(sx.shape, dtype=bool)
    scaled = pts * scale
    for (ax, ay), (bx, by) in zip(scaled, np.roll(scaled, -1, axis=0)):
        cross = (bx - ax) * (sy - ay) - (by - ay) * (sx - ax)
        on_edge |= ((cross == 0) & (np.minimum(ax, bx) <= sx)
                    & (sx <= np.maximum(ax, bx)) & (np.minimum(ay, by) <= sy)
                    & (sy <= np.maximum(ay, by)))
        winding += (ay <= sy) & (by > sy) & (cross > 0)
        winding -= (ay > sy) & (by <= sy) & (cross < 0)
    winding = winding[~on_edge]
    return bool(np.abs(winding).max(initial=0) <= 1
                and not ((winding > 0).any() and (winding < 0).any()))


def _random_rings(seed, count):
    """Rings that meet themselves in every way, ``count`` of each family.

    Families: points on a 6 x 6 grid (touches and crossings everywhere);
    rectilinear walks (spikes, back-tracks, keyhole-like cuts); grid rings
    with points added inside their edges (overlaps whose ends do not
    align); a small ring traced twice, or forward and then back; and
    ``_KEYHOLE`` started at every vertex, either way round.

    Yields
    ------
    tuple
        ``(family, ring)``.
    """
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n = int(rng.integers(4, 15))
        yield "grid", [tuple(p) for p in rng.integers(0, 6, (n, 2)).tolist()]
        x = y = 0
        walk = []
        for k in range(n - 1):
            walk.append((x, y))
            step = int(rng.integers(-3, 4))
            x, y = (x + step, y) if k % 2 == 0 else (x, y + step)
        walk.append((x, 0))
        lowest = min(min(p) for p in walk)
        yield "walk", [(px - lowest, py - lowest) for px, py in walk]
        grid = (2 * rng.integers(0, 5, (n, 2))).tolist()
        subdivided = []
        for k, (px, py) in enumerate(grid):
            qx, qy = grid[(k + 1) % n]
            subdivided.append((px, py))
            if rng.integers(0, 2):
                subdivided.append(((px + qx) // 2, (py + qy) // 2))
        yield "subdivided", subdivided
        base = [tuple(p) for p in rng.integers(0, 8, (int(rng.integers(3, 7)), 2)).tolist()]
        yield "twice", base + (base if rng.integers(0, 2) else base[::-1])
    for start in range(len(_KEYHOLE)):
        for ring in (_KEYHOLE, _KEYHOLE[::-1]):
            yield "keyhole", [(px // 100, py // 100)
                              for px, py in ring[start:] + ring[:start]]


class TestTheSelfCrossingTest:
    """The merge's test of which rings to resolve by their own union.

    It must report every ring whose winding can leave {0, s} (the merge is
    exact only then), and it should not report a ring that merely touches
    itself: a keyhole's resolution changes no answer and costs a union of
    the ring by itself (measured on a photonics layer: 0.17 % of the rings,
    66 % of the vertices, every one a keyhole).
    """

    @staticmethod
    def _crosses(ring):
        pts = np.asarray(ring, dtype=np.int64)
        return _kernel._ring_crosses_itself(pts[:, 0], pts[:, 1])

    @pytest.mark.parametrize("name, ring, crosses", [
        ("figure_8", _FIGURE_8, True),
        ("bowtie", [(0, 0), (100, 100), (100, 0), (0, 100)], True),
        # through one vertex, the lobes on opposite sides
        ("vertex_crossing", [(0, 0), (10, 10), (30, 30), (30, -10), (10, 10),
                             (0, 20)], True),
        ("traced_twice", [(0, 0), (10, 0), (10, 10), (0, 10)] * 2, True),
        ("pentagram", [(0, 0), (60, 40), (-20, 40), (40, 0), (20, 60)], True),
        ("keyhole", _KEYHOLE, False),
        ("keyhole_reversed", _KEYHOLE[::-1], False),
        # two lobes sharing a corner, the same way round
        ("vertex_touch", [(0, 0), (100, 0), (100, 100), (200, 100),
                          (200, 200), (100, 200), (100, 100), (0, 100)],
         False),
        # a vertex resting on the ring's own edge, from one side
        ("pinched", [(0, 0), (10, 0), (10, 10), (6, 10), (5, 0), (4, 10),
                     (0, 10)], False),
        ("spike_out", [(0, 0), (100, 0), (100, 50), (150, 50), (100, 50),
                       (100, 100), (0, 100)], False),
        ("spike_in", [(0, 0), (100, 0), (100, 50), (50, 50), (100, 50),
                      (100, 100), (0, 100)], False),
        ("back_track", [(0, 0), (200, 0), (100, 0), (100, 100), (0, 100)],
         False),
        ("collinear_points", [(0, 0), (50, 0), (100, 0), (100, 50),
                              (100, 100), (0, 100)], False),
        ("closing_point_repeated", [(0, 0), (10, 0), (10, 10), (0, 0)],
         False),
    ])
    def test_a_case(self, name, ring, crosses):
        assert self._crosses(ring) is crosses, name

    def test_a_ring_not_reported_winds_one_way(self):
        reported, keyholes_reported = {}, 0
        for family, ring in _random_rings(16, 300):
            crosses = self._crosses(ring)
            reported[family] = reported.get(family, 0) + int(crosses)
            keyholes_reported += int(crosses and family == "keyhole")
            if not crosses:
                assert _winds_one_way(ring), (family, ring)
        assert keyholes_reported == 0
        # the families do reach the cases that need resolving
        families = ("grid", "walk", "subdivided", "twice")
        assert all(reported[f] > 30 for f in families), reported


class TestTheJoinsView:
    """A join of two route layers is read merged from their regions."""

    def test_join_minus(self, route, tmp_path):
        # Cnt.c's shape: a read joined with a small mask, then a boolean
        rec, part, mask = _layers(tmp_path)
        assert _count_area(rec.join(mask) - part) == _KLAYOUT["join_minus"]

    def test_the_view_is_the_union(self, route, tmp_path):
        rec, part, mask = _layers(tmp_path)
        joined = rec.join(mask)
        assert _count_area(joined - part) == _count_area((rec | mask) - part)


def _square_rings(boxes):
    """A ring stream of clockwise boxes, ``(x0, y0, x1, y1)`` each.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64.
    """
    x = [v for x0, _, x1, _ in boxes for v in (x0, x0, x1, x1)]
    y = [v for _, y0, _, y1 in boxes for v in (y0, y1, y1, y0)]
    return (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64),
            np.full(len(boxes), 4, dtype=np.int64))


def _merged_region(key, boxes):
    """The merged region of ``boxes``.

    Returns
    -------
    davinci._kernel.Region
        Their union, by the read merge.
    """
    return _kernel.Region.from_rings(key, *_square_rings(boxes), merge=True)


class TestAUnionAnswersFarPiecesOutright:
    """``A | B`` keeps each polygon of A that B comes nowhere near as it is.

    The answer is held to the read merge of both operands' boxes together --
    another algorithm (a span merge, not clusters) -- by an empty XOR and an
    equal area once merged; the merged view, where the union returns one,
    the same. (The pieces' own ``area()`` can read more than their merge:
    20,496 against 20,398 dbu^2 for seed 0, and the same before this sort
    existed.)
    """

    @staticmethod
    def _held_to_the_merge(a_boxes, b_boxes):
        a = _merged_region(1, a_boxes)
        b = _merged_region(2, b_boxes)
        expected = _merged_region(1, a_boxes + b_boxes)
        pieces, merged = a.boolean_split(b, "or")
        for answer in (pieces, merged if merged is not None else pieces):
            assert answer.boolean(expected, "xor").count() == 0
            assert answer.merged().area() == expected.area()
        return pieces

    def test_each_way_a_piece_can_meet_b(self):
        far = [(1000 + 30 * k, 0, 1010 + 30 * k, 10) for k in range(50)]
        near = [(0, 0, 10, 10),        # overlapped by B
                (20, 0, 30, 10),       # B touches its right edge
                (40, 40, 50, 50),      # B touches its corner
                (62, 2, 66, 6),        # inside B
                (100, 0, 110, 10)]     # its box meets B's box, B misses it
        frame = [(200, 0, 260, 10), (200, 50, 260, 60), (200, 0, 210, 60),
                 (250, 0, 260, 60)]    # a holed piece, B in its hole
        b = [(5, 5, 20, 8), (30, 2, 35, 8), (50, 50, 55, 55), (60, 0, 70, 10),
             (95, 15, 120, 40), (115, 0, 120, 15), (220, 20, 240, 40)]
        pieces = self._held_to_the_merge(far + near + frame, b)
        # every far square comes back on its own, as it was
        boxes = {(int(x.min()), int(y.min()), int(x.max()), int(y.max()))
                 for x, y in _split_rings(pieces.rings())}
        assert set(far) <= boxes

    def test_b_empty_far_or_covering_everything(self):
        a = [(10 * k, 0, 10 * k + 5, 5) for k in range(20)]
        self._held_to_the_merge(a, [])
        self._held_to_the_merge(a, [(1000, 1000, 1001, 1001)])
        self._held_to_the_merge(a, [(-10, -10, 300, 300)])

    @pytest.mark.parametrize("seed", range(20))
    def test_random_squares_and_bars(self, seed):
        rng = np.random.default_rng(seed)
        corner = rng.integers(0, 400, (300, 2))
        side = rng.integers(1, 12, (300, 2))
        a = [(int(x), int(y), int(x + w), int(y + h))
             for (x, y), (w, h) in zip(corner, side)]
        corner = rng.integers(0, 400, (6, 2))
        side = rng.integers(1, 90, (6, 2))
        b = [(int(x), int(y), int(x + w), int(y + h))
             for (x, y), (w, h) in zip(corner, side)]
        self._held_to_the_merge(a, b)


def _split_rings(stream):
    """The rings of a ring stream, one ``(x, y)`` pair each.

    Yields
    ------
    tuple of numpy.ndarray
        One ring's coordinates.
    """
    x, y, sizes = stream
    ends = np.cumsum(sizes)
    for start, end in zip(ends - sizes, ends):
        yield x[start:end], y[start:end]


def _polygon_boxes(region):
    """The box of each polygon of a region, ``(x0, y0, x1, y1)``, row order.

    Returns
    -------
    list of tuple
        One box per polygon: its ring's (a holed polygon is one keyholed
        ring, whose box is its hull's).
    """
    return [(int(x.min()), int(y.min()), int(x.max()), int(y.max()))
            for x, y in _split_rings(region.rings())]


def _boxes_meet(p, q):
    """Whether two closed boxes share a point.

    Returns
    -------
    bool
        True when they do.
    """
    return p[0] <= q[2] and q[0] <= p[2] and p[1] <= q[3] and q[1] <= p[3]


#: Bars around a 4 x 4 grid of holes: merged, one polygon of 17 rings and
#: more than 64 edges, at which a polygon gets its own edge index.
_HOLED_GRID = ([(0, 10 * k, 50, 10 * k + 2) for k in range(5)]
               + [(10 * k, 0, 10 * k + 2, 42) for k in range(5)])


def _offset(boxes, dx, dy):
    """``boxes`` moved by ``(dx, dy)``.

    Returns
    -------
    list of tuple
        The moved boxes.
    """
    return [(x0 + dx, y0 + dy, x1 + dx, y1 + dy) for x0, y0, x1, y1 in boxes]


class TestABooleanReadsOnlyTheBNearA:
    """``A & B`` and ``A - B`` make no item of a polygon of B far from A.

    B is a lattice of squares that never touch (so each is one merged
    polygon of its own) plus holed grids; the answer must be, ring for
    ring, the answer to the same boolean against only B's polygons whose
    box meets a polygon box of A -- the cut is invisible by construction --
    and its merged area must be what the read merge of both operands' boxes
    (a span merge, another algorithm) gives by inclusion-exclusion. (The
    geometry core's tiled boolean is no reference here: on seed 3 it differs
    from the exact boolean by a 1 dbu strip along x = 600, before and after
    this sort.)
    """

    @staticmethod
    def _held_to_b_near_a(a_boxes, b_boxes, op):
        a = _merged_region(1, a_boxes)
        b = _merged_region(2, b_boxes)
        near = [q for q in _polygon_boxes(b)
                if any(_boxes_meet(q, p) for p in _polygon_boxes(a))]
        b_near = _merged_region(2, [box for box in b_boxes
                                    if any(_boxes_meet(box, q) for q in near)])
        pieces, merged = a.boolean_split(b, op)
        cut_pieces, cut_merged = a.boolean_split(b_near, op)
        for got, want in ((pieces, cut_pieces), (merged, cut_merged)):
            if want is None:
                assert got is None
                continue
            for column, expected in zip(got.rings(), want.rings()):
                np.testing.assert_array_equal(column, expected)
        union = _merged_region(1, a_boxes + b_boxes).area()
        expected = a.area() + b.area() - union if op == "and" \
            else union - b.area()
        assert pieces.merged().area() == expected
        return len(near), len(_polygon_boxes(b))

    @pytest.mark.parametrize("op", ["and", "not"])
    @pytest.mark.parametrize("seed", range(10))
    def test_random_receivers_on_a_lattice(self, op, seed):
        rng = np.random.default_rng(seed)
        lattice = [(20 * i, 20 * j, 20 * i + 9, 20 * j + 9)
                   for i in range(60) for j in range(60)]
        holed = _offset(_HOLED_GRID, 1205, 5) + _offset(_HOLED_GRID, 300, 1210)
        corner = rng.integers(0, 600, (25, 2))
        side = rng.integers(1, 40, (25, 2))
        a = [(int(x), int(y), int(x + w), int(y + h))
             for (x, y), (w, h) in zip(corner, side)]
        a += [(290, 1200, 320, 1230), (1190, 0, 1215, 30)]  # into each grid
        near, total = self._held_to_b_near_a(a, lattice + holed, op)
        assert 0 < near < total

    @pytest.mark.parametrize("op", ["and", "not"])
    def test_b_far_touching_or_holding_a(self, op):
        a = [(100, 100, 110, 110), (200, 100, 230, 105), (200, 105, 205, 130)]
        self._held_to_b_near_a(a, [(500, 500, 510, 510)], op)
        self._held_to_b_near_a(a, [(110, 100, 120, 110), (230, 90, 240, 100)], op)
        self._held_to_b_near_a(a, [(0, 0, 400, 400)], op)
        self._held_to_b_near_a(a, _offset(_HOLED_GRID, 95, 95), op)


def _share_reference(a, b, negate):
    """The rows of ``a`` sharing area with ``b``, one exact boolean each.

    Returns
    -------
    numpy.ndarray
        int64 rows: those whose polygon ``& b`` has non-zero area (with
        ``negate``, those where it has none).
    """
    rows = [r for r in range(int(a.count()))
            if (a.select([r]).boolean(b, "and").area() > 0) != negate]
    return np.asarray(rows, dtype=np.int64)


class TestTheAreaShareTest:
    """``Region.rows_sharing_area``: each polygon of A held to ``(p & B)``.

    Every way a rectangle meets a merged B -- an edge of B through it, B
    inside it, it inside B or in one of B's holes, a touch along an edge or
    at a corner, apart -- against small polygons and against a holed grid
    with its own edge index; and polygons that are not lone rectangles
    (an L, a holed frame with B in its hole), which take the exact
    intersection. ``sharing_area`` answers the same rows.
    """

    @staticmethod
    def _held_to_the_reference(a_boxes, b_boxes):
        a = _merged_region(1, a_boxes)
        b = _merged_region(2, b_boxes)
        for negate in (False, True):
            rows = a.rows_sharing_area(b, negate)
            np.testing.assert_array_equal(rows, _share_reference(a, b, negate))
            assert a.rows_of(a.sharing_area(b, negate)).tolist() == rows.tolist()

    def test_each_way_a_rectangle_meets_b(self):
        b = [(0, 0, 100, 100), (300, 0, 302, 2)] + _offset(_HOLED_GRID, 500, 0)
        a = [(90, 40, 110, 60),     # an edge of B through it
             (295, -5, 305, 5),     # B wholly inside it
             (40, 40, 60, 60),      # inside B
             (100, 20, 120, 30),    # B touches its left edge
             (100, 100, 110, 110),  # B touches its corner
             (200, 200, 210, 210),  # apart
             (503, 3, 509, 9),      # in a hole of the grid
             (500, 0, 502, 5),      # inside a bar of the grid
             (508, 8, 513, 13),     # across a bar's corner
             (533, 33, 539, 39),    # in another hole
             (531, 33, 539, 39)]    # from that hole into a bar
        self._held_to_the_reference(a, b)

    def test_polygons_that_are_not_lone_rectangles(self):
        b = [(0, 0, 100, 100), (40, 210, 60, 230)]
        a = [(90, 150, 140, 160), (130, 100, 140, 160),   # an L, box meets B's
             (95, 50, 140, 60), (130, 50, 140, 90),       # an L into B
             (0, 200, 100, 205), (0, 235, 100, 240),      # a frame, B in its
             (0, 200, 5, 240), (95, 200, 100, 240)]       # hole
        self._held_to_the_reference(a, b)

    @pytest.mark.parametrize("seed", range(10))
    def test_random_rectangles(self, seed):
        rng = np.random.default_rng(seed)
        corner = rng.integers(0, 300, (200, 2))
        side = rng.integers(1, 15, (200, 2))
        a = [(int(x), int(y), int(x + w), int(y + h))
             for (x, y), (w, h) in zip(corner, side)]
        corner = rng.integers(0, 300, (8, 2))
        side = rng.integers(1, 80, (8, 2))
        b = [(int(x), int(y), int(x + w), int(y + h))
             for (x, y), (w, h) in zip(corner, side)]
        self._held_to_the_reference(a, b + _offset(_HOLED_GRID, 120, 120))

    def test_an_empty_side(self):
        empty = _kernel.Region.empty(2)
        a = _merged_region(1, [(0, 0, 10, 10), (20, 0, 30, 10)])
        assert a.rows_sharing_area(empty, False).tolist() == []
        assert a.rows_sharing_area(empty, True).tolist() == [0, 1]
        assert empty.rows_sharing_area(a, False).tolist() == []
