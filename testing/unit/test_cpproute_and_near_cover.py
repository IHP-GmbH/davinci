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
"""``A & B`` and ``A.separation(B)`` of a deep A read only the rows of A near B.

The IHP sealring table intersects each metal with the seal ring, one polygon
whose hole is the die. The split by B's outline already merges only the rows
across the ring; it still had every row of A projected flat first, to place
each against B -- on basilisk all 36.6 M rows of Metal1. Now the placement
tree writes only the rows whose box touches a box of B's cover (B cut in
slabs, so a frame is its bars), and the split places those.

Held here: the windowed projection is the whole projection filtered, ring
for ring and in order -- one window, a few (scanned), many (binned), none --
and an own-frame merged cell's hole goes exactly where its hull goes; on the
route, ``drw & seal`` answers the same rows, in the same order, with the
cover as without it, and KLayout 0.30.9's polygons -- with a chain of
touching rows that runs from across the ring to deep inside the die, cells
with holes across the ring and inside the die, and sloped rows crossing the
ring's 45-degree corner edges and stopping a dbu short of its cover.

The same table then checks ``activ.separation(lay & seal)`` nine times; the
first merged all of activ. A read with no merged region now merges only the
clusters of touching row boxes that a partner edge can reach, each cluster
whole -- the span merge unions every cluster by itself, so those polygons
are the whole merge's, edge for edge. Held here against KLayout 0.30.9 and
against the whole merge: a chain of touching rows leaving the reach (12
hops), two sloped bars crossing just past the reach's edge, a bar a dbu
short of it, holed cells reaching in, and too many hops for the rounds
allowed (the whole read is merged, the same markers).
"""

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _cppcmds, placement
from davinci.settings import settings

pytestmark = pytest.mark.host

#: The seal ring: an octagonal band round a 12,000 x 12,000 die.
CENTRE, RADIUS, CUT, BAND = 6000, 6000, 800, 600


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a counter-clockwise ring."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (counter-clockwise)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _diamond_frame(size, width):
    """Four sloped bands that merge into a diamond with a diamond hole (centre at the origin)."""
    inner = size - width
    return [[(0, size), (size, 0), (inner, 0), (0, inner)],
            [(size, 0), (0, -size), (0, -inner), (inner, 0)],
            [(0, -size), (-size, 0), (-inner, 0), (0, -inner)],
            [(-size, 0), (0, size), (0, inner), (-inner, 0)]]


def _rows(seed):
    """Rows of the placed cell: a mesh, scattered boxes, octagons and sloped bars, a chain.

    The chain: 40 touching boxes from across the ring's left side to deep
    inside the die, so a cluster of the layer leaves B's reach. Sloped bars
    lie across the ring's lower-left 45-degree edge, and one ends a dbu
    short of the band's outer octagon.
    """
    rnd = np.random.default_rng(seed)
    rings = []
    for k in range(6):  # loop-ok: fixture
        rings.append(_rect(-1000, k * 2000 + 100, 13000, k * 2000 + 300))
        rings.append(_rect(k * 2000 + 100, -1000, k * 2000 + 300, 13000))
    for _ in range(300):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(-1500, 13000, 2))
        kind = rnd.random()
        if kind < 0.6:
            rings.append(_rect(x, y, x + int(rnd.integers(30, 400)), y + int(rnd.integers(30, 400))))
        elif kind < 0.8:
            rings.append(_octagon(x, y, int(rnd.integers(80, 200)), 40))
        else:
            rings.append([(x, y), (x + 120, y), (x + 520, y + 290), (x + 400, y + 290)])
    for k in range(40):  # loop-ok: fixture -- a chain from x -300 to 7,500
        rings.append(_rect(-300 + 195 * k, 6900, -100 + 195 * k, 7000))
    # across the lower-left corner edge (0, 800)-(800, 0) of the outer octagon
    rings.append([(200, 200), (600, 200), (1000, 700), (600, 700)])
    # parallel to that edge, its near side a dbu outside the outer octagon
    rings.append([(-1, 799), (799, -1), (700, -100), (-100, 700)])
    return [ring[::-1] if k % 3 == 0 else ring for k, ring in enumerate(rings)]  # loop-ok: fixture


def _write_layout(path, seed=13):
    """A deep layout: the rows in a cell placed upright, mirrored, turned and as an array; holed cells.

    Returns
    -------
    tuple of kdb.Region
        A (8/0) and B (8/29, the seal ring at top) as KLayout reads them, flat.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, seal = layout.layer(8, 0), layout.layer(8, 29)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    donut = layout.create_cell("DONUT")
    for ring in _rows(seed):  # loop-ok: fixture
        cell.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    for ring in _diamond_frame(500, 150):  # loop-ok: fixture
        donut.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 12000)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(1, False, 12000, 0)))
    # the donut across the ring's left side (its hull in the band, its hole
    # partly outside), inside the band, and deep inside the die, as an array
    for x, y in ((0, 6000), (300, 3000), (6000, 6000)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(donut.cell_index(), kdb.Trans(0, False, x, y)))
    top.insert(kdb.CellInstArray(donut.cell_index(), kdb.Trans(0, False, 3000, 3000),
                                 kdb.Vector(1500, 0), kdb.Vector(0, 1500), 4, 4))
    poly = kdb.Polygon([kdb.Point(x, y) for x, y in _octagon(CENTRE, CENTRE, RADIUS, CUT)])
    poly.insert_hole([kdb.Point(x, y) for x, y in _octagon(CENTRE, CENTRE, RADIUS - BAND, CUT)])
    b_kl = kdb.Region(poly)
    top.shapes(seal).insert(b_kl)
    layout.write(str(path))
    a_kl = kdb.Region(top.begin_shapes_rec(drw))
    a_kl.merge()
    b_kl.merge()
    return a_kl, b_kl


def _product(layer):
    """The product layer a route layer adopts, or the layer itself."""
    try:
        source = object.__getattribute__(layer, "_source")
    except AttributeError:
        return layer
    return layer if source is None else source


def _ring_boxes(x, y, sizes):
    """Each ring's box, ``(n, 4)`` int64."""
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    return np.stack((np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
                     np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts)), axis=1)


def _ring_areas(x, y, sizes):
    """Each ring's doubled signed area (positive counter-clockwise)."""
    out, at = [], 0
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    for n in sizes.tolist():  # loop-ok: test oracle
        rx, ry = x[at:at + n], y[at:at + n]
        out.append(int(np.sum(rx * np.roll(ry, -1) - np.roll(rx, -1) * ry)))
        at += n
    return out


def _filtered(full, windows):
    """The whole projection filtered by hand: a ring kept when its box touches a window, a hole as its hull."""
    sizes, x, y = full[:3]
    boxes = _ring_boxes(x, y, sizes)
    w = np.asarray(windows, np.int64).reshape(-1, 4)
    w = w[(w[:, 0] <= w[:, 2]) & (w[:, 1] <= w[:, 3])]  # an inverted box is no window
    touch = ((boxes[:, None, 0] <= w[None, :, 2]) & (w[None, :, 0] <= boxes[:, None, 2])
             & (boxes[:, None, 1] <= w[None, :, 3]) & (w[None, :, 1] <= boxes[:, None, 3])).any(axis=1)
    keep, hull_kept = [], False
    for k, area in enumerate(_ring_areas(x, y, sizes)):  # loop-ok: test oracle
        if area > 0:  # counter-clockwise in a clockwise stream: a hole
            keep.append(hull_kept)
        else:
            hull_kept = bool(touch[k])
            keep.append(hull_kept)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    pick = [k for k, kept in enumerate(keep) if kept]
    vx = [x[starts[k]:starts[k] + sizes[k]] for k in pick]
    vy = [y[starts[k]:starts[k] + sizes[k]] for k in pick]
    cat = (lambda parts, like: np.concatenate(parts) if parts else like[:0])  # noqa: E731
    return sizes[pick], cat(vx, x), cat(vy, y)


@pytest.fixture(name="deep")
def _deep(tmp_path):
    """The layout opened deep, with KLayout's flat A and B."""
    before = settings.mode
    settings.mode = "deep"
    gds = tmp_path / "seal.gds"
    a_kl, b_kl = _write_layout(gds)
    yield str(gds), a_kl, b_kl
    settings.mode = before


class TestTheWindowedProjection:
    """``route_projection(windows=...)`` is the whole projection, filtered."""

    @pytest.mark.parametrize("count", [1, 5, 16, 17, 300])
    def test_the_rows_whose_box_touches_a_window(self, deep, count):
        gds = deep[0]
        layer = _product(davinci.Layout(gds).read_layer(8, 0))
        full = placement.route_projection(layer, own_frame=True)
        assert full[3] is True, "the sloped cells are merged in their own frames"
        rnd = np.random.default_rng(count)
        corner = rnd.integers(-2000, 13000, (count, 2))
        side = rnd.integers(0, 900, (count, 2))
        windows = np.concatenate((corner, corner + side), axis=1).astype(np.int64)
        if count == 300:
            # wide windows too, over many bins: the grid's scanned list
            windows[:4] = [[-2000, 50, 13000, 60], [50, -2000, 60, 13000], [0, 0, 0, 0], [5, 5, 4, 4]]
        got = placement.route_projection(layer, own_frame=True, windows=windows)
        assert len(got) == 5 and got[3] is True
        assert got[4] == full[0].shape[0]
        want = _filtered(full, windows)
        for g, w in zip(got[:3], want):  # loop-ok: three columns
            assert np.array_equal(np.asarray(g), np.asarray(w))
        assert got[0].shape[0] < full[0].shape[0]

    def test_a_hole_goes_where_its_hull_goes(self, deep):
        """A window on a donut's hull only (not on its hole's box) keeps the hole with it."""
        layer = _product(davinci.Layout(deep[0]).read_layer(8, 0))
        full = placement.route_projection(layer, own_frame=True)
        assert any(a > 0 for a in _ring_areas(full[1], full[2], full[0]))
        # the donut placed at (6000, 6000): its hull's left corner lies off
        # its hole's box (x from 5650); then a window inside both boxes
        for window in ([5500, 6000, 5500, 6000], [5990, 5990, 6010, 6010]):  # loop-ok: two
            got = placement.route_projection(layer, own_frame=True, windows=[window])
            want = _filtered(full, [window])
            for g, w in zip(got[:3], want):  # loop-ok: three columns
                assert np.array_equal(np.asarray(g), np.asarray(w))
            areas = _ring_areas(got[1], got[2], got[0])
            assert any(a > 0 for a in areas), "the hole came with its hull"
            assert areas[0] < 0, "never a hole first"

    def test_no_window_keeps_nothing(self, deep):
        layer = _product(davinci.Layout(deep[0]).read_layer(8, 0))
        got = placement.route_projection(layer, own_frame=True, windows=np.zeros((0, 4), np.int64))
        full = placement.route_projection(layer, own_frame=True)
        assert got[0].shape[0] == 0 and got[1].shape[0] == 0
        assert got[4] == full[0].shape[0]

    def test_a_plain_window_still_reads_one_box(self, deep):
        """``expand(window=...)`` -- one box -- is the one-window set."""
        layer = _product(davinci.Layout(deep[0]).read_layer(8, 0))
        box = (0, 0, 3000, 3000)
        sizes, x, y = placement.native_flatten(layer, window=box)
        full = placement.native_flatten(layer)
        want = _filtered((np.asarray(full[0]), np.asarray(full[1]), np.asarray(full[2])), [box])
        # native_flatten carries no own-frame holes: every ring decides alone
        assert np.array_equal(np.asarray(sizes), want[0])
        assert np.array_equal(np.asarray(x), want[1]) and np.array_equal(np.asarray(y), want[2])


def _kl_region(x, y, sizes):
    """A KLayout region over a ring stream, each ring raw."""
    region = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        pts = [kdb.Point(int(px), int(py)) for px, py in zip(x[at:at + n], y[at:at + n])]
        region.insert(kdb.SimplePolygon(pts, True))
        at += n
    return region


@pytest.fixture(name="routed")
def _routed(monkeypatch, deep):
    """The C++ route, deep, the split taken from a few rows on."""
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
    yield monkeypatch, deep
    settings.device = before


def _answers(gds, op):
    """``drw & seal`` (or ``-``) on the route: its rows, and the rows of the projection it read."""
    projected = []
    real = placement.route_projection

    def spy(layer, own_frame=False, windows=None):
        """Record how many rows each projection writes."""
        got = real(layer, own_frame=own_frame, windows=windows)
        projected.append((windows is not None, int(got[0].shape[0])))
        return got

    placement.route_projection = spy
    try:
        layout = davinci.Layout(gds)
        drw, seal = layout.read_layer(8, 0), layout.read_layer(8, 29)
        answer = drw & seal if op == "and" else drw - seal
        rings = tuple(np.asarray(c) for c in answer._cpp_rings())
    finally:
        placement.route_projection = real
    return rings, projected


class TestTheRouteAnswersTheSame:
    """``drw & seal`` with the cover and without: the same rows; KLayout's polygons."""

    def test_the_same_rows_in_the_same_order(self, routed):
        monkeypatch, (gds, a_kl, b_kl) = routed
        got, projected = _answers(gds, "and")
        assert [w for w, _ in projected] == [True], "only the rows near the ring were projected"
        monkeypatch.setattr(_cppcmds, "_SPLIT_NEAR_COVER", False)
        whole, projected_whole = _answers(gds, "and")
        assert [w for w, _ in projected_whole] == [False]
        assert projected[0][1] < projected_whole[0][1] // 2
        for g, w in zip(got, whole):  # loop-ok: three columns
            assert np.array_equal(g, w)
        # KLayout's point set, within a dbu where sloped crossings round
        ours = _kl_region(got[0], got[1], got[2])
        assert (ours ^ (a_kl & b_kl)).sized(-1).is_empty()

    def test_not_is_unchanged(self, routed):
        """The negative control: ``-`` reads every row, as before."""
        monkeypatch, (gds, _a_kl, _b_kl) = routed
        got, projected = _answers(gds, "not")
        assert [w for w, _ in projected] == [False]
        monkeypatch.setattr(_cppcmds, "_SPLIT_NEAR_COVER", False)
        whole, _ = _answers(gds, "not")
        for g, w in zip(got, whole):  # loop-ok: three columns
            assert np.array_equal(g, w)

    def test_a_split_not_taken_reads_the_whole_layer(self, routed):
        """Most rows reached: the whole layer is projected after the near rows, the same answer."""
        monkeypatch, (gds, _a_kl, _b_kl) = routed
        monkeypatch.setattr(_cppcmds, "_SPLIT_REACHED_SHARE", 1 << 30)
        got, projected = _answers(gds, "and")
        assert [w for w, _ in projected] == [True, False]
        monkeypatch.setattr(_cppcmds, "_SPLIT_NEAR_COVER", False)
        whole, _ = _answers(gds, "and")
        for g, w in zip(got, whole):  # loop-ok: three columns
            assert np.array_equal(g, w)


#: The separation of item 2's scene, dbu (0.4 um).
SEP = 400


def _cluster_rows():
    """Rows in clusters local to the ring: a chain leaving the reach, crossings at its edge, scatter.

    The band's left side runs at x 0..600 (its inner edge at x 600) for y
    800..11,200; the check reaches 401 dbu from it, to x 1,001.
    """
    rings = []
    # a chain of 12 touching boxes from inside the band to x 2,700: one
    # cluster, all but its head out of reach
    for k in range(12):  # loop-ok: fixture
        rings.append(_rect(400 + 190 * k, 5000, 600 + 190 * k, 5100))
    # two sloped bars crossing each other a few dbu past the reach's edge
    # (x 1,001), one reaching into it: one cluster, its crossing rounded
    rings.append([(900, 6000), (960, 6000), (1160, 6333), (1100, 6333)])
    rings.append([(1180, 6000), (1240, 6000), (1020, 6333), (960, 6333)])
    # a sloped bar whose box stops a dbu short of the reach, one it touches
    rings.append([(1002, 7000), (1100, 7000), (1300, 7200), (1202, 7200)])
    rings.append(_rect(1150, 7200, 1250, 7300))
    # scattered boxes inside the die, far from the ring, and outside it
    rnd = np.random.default_rng(29)
    for _ in range(120):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(4000, 9500, 2))
        rings.append(_rect(x, y, x + int(rnd.integers(30, 300)), y + int(rnd.integers(30, 300))))
    for k in range(8):  # loop-ok: fixture -- outside the ring, beyond the reach
        rings.append(_rect(-1500 - 50 * k, 2000 + 900 * k, -1200, 2300 + 900 * k))
    return [ring[::-1] if k % 3 == 0 else ring for k, ring in enumerate(rings)]  # loop-ok: fixture


def _write_cluster_layout(path):
    """Item 2's layout: the rows placed upright and mirrored, donuts across the ring's inner edge and deep inside."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, seal = layout.layer(8, 0), layout.layer(8, 29)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    donut = layout.create_cell("DONUT")
    for ring in _cluster_rows():  # loop-ok: fixture
        cell.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    for ring in _diamond_frame(500, 150):  # loop-ok: fixture
        donut.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 12000)))
    # a donut whose hull reaches into the band's reach and whose hole lies
    # in the die, one across the inner edge, and a 6 x 6 array deep inside
    for x, y in ((1300, 9000), (600, 4000)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(donut.cell_index(), kdb.Trans(0, False, x, y)))
    # (the array starts at x 4,000, clear of the chain's end at x 2,690)
    top.insert(kdb.CellInstArray(donut.cell_index(), kdb.Trans(0, False, 4500, 3000),
                                 kdb.Vector(1100, 0), kdb.Vector(0, 1100), 6, 6))
    poly = kdb.Polygon([kdb.Point(x, y) for x, y in _octagon(CENTRE, CENTRE, RADIUS, CUT)])
    poly.insert_hole([kdb.Point(x, y) for x, y in _octagon(CENTRE, CENTRE, RADIUS - BAND, CUT)])
    top.shapes(seal).insert(kdb.Region(poly))
    layout.write(str(path))


def _klayout_separation(path, metrics):
    """KLayout 0.30.9's ``drw.separation(seal, SEP)``, rows as ``_cmdpairs.pairs_of`` writes them."""
    import json

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    a = kdb.Region(top.begin_shapes_rec(layout.layer(8, 0))).merged()
    b = kdb.Region(top.begin_shapes_rec(layout.layer(8, 29))).merged()
    rows = []
    for ep in a.separation_check(b, SEP, False, metrics).each():  # loop-ok: test oracle
        e, f = ep.first, ep.second
        rows.append([e.p1.x, e.p1.y, e.p2.x, e.p2.y, "|" if ep.symmetric else "/",
                     f.p1.x, f.p1.y, f.p2.x, f.p2.y])
    return sorted(rows, key=json.dumps)


def _davinci_separation(path, metric):
    """``drw.separation(seal, SEP)`` on the route: its rows, and whether the read was merged whole."""
    import json

    import _cmdpairs as cp

    layout = davinci.Layout(path)
    drw, seal = layout.read_layer(8, 0), layout.read_layer(8, 29)
    rows = cp.pairs_of(drw.separation(seal, SEP / 1000.0, metric=metric))
    return sorted(rows, key=json.dumps), object.__getattribute__(drw, "_handle") is not None


@pytest.fixture(name="clustered")
def _clustered(monkeypatch, tmp_path):
    """Item 2's layout on the C++ route, deep, the clusters taken from a few rows on."""
    from davinci import _cppchecks

    before = settings.mode, settings.device
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
    path = str(tmp_path / "clusters.gds")
    _write_cluster_layout(path)
    yield monkeypatch, _cppchecks, path
    settings.mode, settings.device = before


class TestTheNearClustersReceiver:
    """``drw.separation(seal)`` of a read with no region: the clusters near the ring, merged whole."""

    @pytest.mark.parametrize("metric", ["euclidean", "square"])
    def test_the_markers_are_klayouts_and_the_whole_merges(self, clustered, metric):
        monkeypatch, checks, path = clustered
        kl_metric = kdb.Metrics.Euclidian if metric == "euclidean" else kdb.Metrics.Square
        want = _klayout_separation(path, kl_metric)
        assert len(want) >= 6
        chosen = checks._read_near_clusters
        seen = []

        def recording(layer, partner, reach, sloped_reach):
            """Keep what the selection merged."""
            got = chosen(layer, partner, reach, sloped_reach)
            seen.append(None if got is None else got.count())
            return got

        monkeypatch.setattr(checks, "_read_near_clusters", recording)
        got, merged_whole = _davinci_separation(path, getattr(davinci, metric))
        assert seen and seen[0] is not None, "the clusters near the ring were merged"
        assert not merged_whole, "the read was never merged whole"
        assert got == want
        monkeypatch.setattr(checks, "_NEAR_CLUSTERS", False)
        whole, merged_whole = _davinci_separation(path, getattr(davinci, metric))
        assert merged_whole
        assert whole == got

    def test_the_selection_is_whole_clusters(self, clustered):
        """Every polygon merged is the whole merge's, and the chain came whole."""
        _monkeypatch, checks, path = clustered
        from davinci._kernel import Region

        layout = davinci.Layout(path)
        drw, seal = layout.read_layer(8, 0), layout.read_layer(8, 29)
        partner = seal._cpp_region()
        near = checks._read_near_clusters(drw, partner, SEP + 1, SEP + 1)
        assert near is not None
        whole = drw._cpp_region()
        assert isinstance(near, Region) and 0 < near.count() < whole.count()
        polygons = {str(p) for p in _kl_region(*whole.rings()).each()}
        mine = [str(p) for p in _kl_region(*near.rings()).each()]
        assert set(mine) <= polygons
        # the chain is one polygon of the whole merge, from x 400 to 2,690
        chain = [p for p in _kl_region(*near.rings()).each()
                 if p.bbox().left == 400 and p.bbox().right == 2690]
        assert len(chain) == 2  # upright and mirrored

    def test_too_many_rounds_merge_the_whole_read(self, clustered):
        """A selection not closed in the rounds allowed: the whole read, the same markers.

        (The sloped cell is merged in its own frame first, so the chain comes
        as one row; one round can never show a selection closed.)
        """
        monkeypatch, checks, path = clustered
        monkeypatch.setattr(checks, "_CLUSTER_ROUNDS", 1)
        layout = davinci.Layout(path)
        drw, seal = layout.read_layer(8, 0), layout.read_layer(8, 29)
        assert checks._read_near_clusters(drw, seal._cpp_region(), SEP + 1, SEP + 1) is None
        got, merged_whole = _davinci_separation(path, davinci.euclidean)
        assert merged_whole
        assert got == _klayout_separation(path, kdb.Metrics.Euclidian)
