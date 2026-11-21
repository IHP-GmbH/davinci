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
"""A two-layer check over a ``join`` merges only the rows near its partner.

A filler rule -- ``activ.join(gatpoly).join(cont)...separation(filler)`` --
checks millions of unmerged rows against small filler shapes placed all
over a chip. Clusters of touching boxes chain through the implant boxes,
so the rows the partner reaches and every row clustered with them can be
most of the layer, and their merge one single-threaded union. Without the
clusters (``Region.rows_in_reach(..., whole_clusters=False)``) the rows
merged are those whose box meets a partner edge's box grown by the reach,
and those whose box meets one of their sloped edges there (a crossing
rounded to the grid moves a sloped edge): inside that zone the merge is
the whole merge -- up to a dbu where the union clamps a crossing into a
scanbeam made by far rows' vertices, where KLayout 0.30.9 answers what the
partial merge answers -- which is all a check reads that has no
``whole_edges`` and no projection window. Under the square metric a
sloped partner edge's region reaches ``d * sqrt(2)`` along an axis, and
its box is grown by that much.

Held here: the pairs over that partial merge are, row for row, the pairs
over the whole merge -- on random chains of boxes, octagons and sloped
bars at slopes whose crossings fall between grid points; a sloped edge
crossed far from the partner, at a half-integer point, brings the row
that crosses it; a square-metric check against a 45-degree partner edge
answers KLayout 0.30.9's marker, which runs past the ``d`` zone, on every
route; and a filler-rule twin -- a contact field, a frame-shaped
implant with a hole whose box spans everything, a filler cell placed as an
array and alone beside activ, a contact, the frame's inner edge, an
octagon's 45-degree edge and a bar of slope 1/2 crossed far away (where,
without the crossing row, one marker would end a dbu off) -- answers what
KLayout 0.30.9 answers, on every route, the C++ route without merging the
join.
"""

import json
import math

import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute

KEY = 1 << 16

#: The filler rule's distance, dbu (GFil.d: 1.1 um).
D = 1100


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (45-degree edges)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _bar(x, y, run, rise, width):
    """A parallelogram from ``(x, y)`` along ``(run, rise)``, ``width`` wide in x."""
    return [(x, y), (x + width, y), (x + width + run, y + rise), (x + run, y + rise)]


def _rings_region(rings, merge):
    """A region over plain rings, merged or as raw rows."""
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=merge)


def _chains(seed):
    """Raw rows in chains of boxes, octagons and sloped bars, and a partner.

    Returns
    -------
    tuple
        ``(rows, partner)``: unmerged rows (a few thousand, in chains that
        overlap and cross at points off the grid, a frame-like row whose
        box spans them all) and a merged partner of boxes and an octagon.
    """
    import random

    rnd = random.Random(seed)
    # an L along two sides: its box spans the whole field, as an implant's does
    rings = [[(-2000, -2000), (52000, -2000), (52000, -1000), (-1000, -1000), (-1000, 52000),
              (-2000, 52000)]]
    for _chain in range(70):  # loop-ok: fixture
        x, y = rnd.randint(0, 48000), rnd.randint(0, 48000)
        for _k in range(rnd.randint(1, 50)):  # loop-ok: fixture
            kind = rnd.random()
            if kind < 0.5:
                rings.append(_rect(x, y, x + rnd.randint(60, 900), y + rnd.randint(60, 900)))
            elif kind < 0.7:
                rings.append(_octagon(x, y, rnd.randint(200, 600), 150))
            else:
                run, rise = rnd.choice([(900, 450), (600, 900), (-700, 300), (1000, -300)])
                rings.append(_bar(x, y, run, rise, rnd.randint(100, 300)))
            x += rnd.randint(-300, 700)
            y += rnd.randint(-300, 700)
    rows = _rings_region(rings, merge=False)
    partner = _rings_region([_rect(20000, 20000, 26000, 21000), _rect(5000, 40000, 6000, 46000),
                             _octagon(35000, 12000, 3000, 900), _rect(30000, -900, 31000, 200)],
                            merge=True)
    return rows, partner


def _sloped_reach(d, metric):
    """How far a sloped partner edge reaches: ``ceil(d * sqrt(2)) + 1`` under the square metric."""
    return math.isqrt(2 * d * d) + 2 if metric == "square" else d + 1


def _sorted_columns(columns):
    """The marker columns ``(8, n)`` as a sorted list of rows."""
    return sorted(map(tuple, np.asarray(columns).T.tolist()))


class TestThePartialMergeIsTheWholeMergeNearThePartner:
    """``whole_clusters=False``: fewer rows, the same pairs."""

    @pytest.mark.parametrize("seed", [3, 17, 29])
    @pytest.mark.parametrize("check", [
        ("empty", "empty", D, "euclidian"),
        ("empty", "empty", 2500, "square"),
        ("empty", "empty", 1800, "projection"),
        ("material", "material", 900, "euclidian"),
        ("empty", "material", 2500, "euclidian"),
        ("material", "empty", 2500, "euclidian"),
    ], ids=["separation", "separation-square", "separation-projection", "overlap", "enclosed",
            "enclosing"])
    def test_the_pairs_are_those_of_the_whole_merge(self, seed, check):
        subject_faces, partner_faces, d, metric = check
        rows, partner = _chains(seed)
        sloped = _sloped_reach(d, metric)
        clustered = rows.rows_in_reach(partner, d + 1, sloped_reach=sloped)
        near = rows.rows_in_reach(partner, d + 1, whole_clusters=False, sloped_reach=sloped)
        # the L's box chains the clusters into one: they are most of the rows
        assert 2 * len(clustered) > rows.count()
        assert 0 < len(near) < len(clustered) // 4
        whole_merge = _kernel.Region.from_rings(KEY, *rows.rings(), merge=True)
        part_merge = _kernel.Region.from_rings(KEY, *rows.select(near).rings(), merge=True)
        options = (subject_faces, partner_faces, "two_layer", d, False, True, metric, 90.0,
                   "never", 0, -1, True, False, False)
        want = _sorted_columns(whole_merge.distance_pairs(partner, *options))
        have = _sorted_columns(part_merge.distance_pairs(partner, *options))
        assert len(want) > 0
        assert have == want

    def test_a_sloped_edge_brings_the_row_that_crosses_it(self):
        """A bar of slope 1/2 crossed far away, at x 38,337, y 13,668.5.

        The crossing rounds to the grid in the whole merge, which tilts the
        bar's lower edge near the filler: one marker ends at y 10,568 there,
        at 10,569 over the bar alone. The crossing box is not reached itself
        but comes with the bar, and the pairs are the whole merge's.
        """
        bar = _bar(30000, 10000, 10000, 5000, 1000)
        far_box = _rect(38337, 0, 41337, 30000)
        rows = _rings_region([bar, far_box], merge=False)
        partner = _rings_region([_rect(32137, 8268, 37137, 9668)], merge=True)
        assert len(_rings_region([far_box], merge=False).rows_in_reach(
            partner, D + 1, whole_clusters=False)) == 0
        near = rows.rows_in_reach(partner, D + 1, whole_clusters=False)
        assert near.tolist() == [0, 1]
        options = ("empty", "empty", "two_layer", D, False, True, "euclidian", 90.0, "never", 0,
                   -1, True, False, False)
        whole = _sorted_columns(_rings_region([bar, far_box], merge=True).distance_pairs(
            partner, *options))
        part = _kernel.Region.from_rings(KEY, *rows.select(near).rings(), merge=True)
        assert _sorted_columns(part.distance_pairs(partner, *options)) == whole
        # the negative control: without the crossing row a marker moves by a dbu
        alone = _sorted_columns(_rings_region([bar], merge=True).distance_pairs(partner, *options))
        assert len(alone) == len(whole) > 0 and alone != whole

    def test_an_axis_parallel_edge_brings_nothing(self):
        """A box crossed far away by another keeps its edge's line: no extra row."""
        rows = _rings_region([_rect(30000, 10000, 40000, 11000), _rect(38001, 9000, 45000, 12000)],
                             merge=False)
        partner = _rings_region([_rect(31000, 11500, 33000, 12500)], merge=True)
        assert rows.rows_in_reach(partner, D + 1, whole_clusters=False).tolist() == [0]

    def test_a_bound_passed_answers_every_row(self):
        rows, partner = _chains(3)
        assert rows.rows_in_reach(partner, D + 1, 0, whole_clusters=False).tolist() == list(
            range(rows.count()))


# ---------------------------------------------------------------- the square metric's reach

#: The square-metric twin's distance, dbu: ``ceil(1500 * sqrt(2))`` is 2,122.
D_SQUARE = 1500

#: Forty far boxes, so that the reached rows are few and the route merges them alone.
FAR_ROWS = [_rect(50000 + 500 * i, -5000, 50200 + 500 * i, -4800) for i in range(40)]

#: KLayout 0.30.9's ``(l1 + l2).merged().separation_check(l3, 1500, False, Square)``
#: on the twin, by the partner triangle's lift: lifted 0 the 45-degree edge's
#: region runs along the strip to x 2,121, into the fourth box (2,100..2,800),
#: which no partner edge box grown by ``d + 1`` meets; lifted 100 it ends at
#: 2,021, in the third.
SQUARE_TWIN_KLAYOUT = {
    0: [[0, -300, 0, 0, "/", 0, 0, 0, 0], [0, 0, 2121, 0, "/", 300, 300, 0, 0]],
    100: [[0, 0, 2021, 0, "/", 300, 400, 0, 100]],
}


def _strip():
    """Six abutting 700-wide boxes along y -300..0, from x 0."""
    return [_rect(700 * k, -300, 700 * (k + 1), 0) for k in range(6)]


def _triangle(lift):
    """The partner: its 45-degree edge from ``(0, lift)`` up to ``(300, 300 + lift)``."""
    return [(0, lift), (300, 300 + lift), (0, 300 + lift)]


def _square_twin_layout(path, lift):
    """Write the twin: the strip's first box on 1/0, the rest and the far rows on 2/0."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    strip = _strip()
    for layer, rings in ((1, strip[:1]), (2, strip[1:] + FAR_ROWS), (3, [_triangle(lift)])):
        for ring in rings:  # loop-ok: fixture
            top.shapes(layout.layer(layer, 0)).insert(
                kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    layout.write(path)


def _square_twin_pairs(path):
    """``l1.join(l2).separation(l3, 1.5, square)`` on the session's route, and the join."""
    import _cmdpairs as cp

    layout = davinci.Layout(path)
    first, rest, partner = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three
    joined = first.join(rest)
    return cp.pairs_of(joined.separation(partner, D_SQUARE / 1000.0, davinci.square)), joined


class TestTheSquareMetricReachesFarther:
    """A sloped partner edge's square region reaches ``d * sqrt(2)`` along an axis."""

    def test_a_sloped_edge_reaches_the_box_past_d(self):
        rows = _rings_region(_strip() + FAR_ROWS, merge=False)
        partner = _rings_region([_triangle(0)], merge=True)
        # grown by d + 1 the zone ends at x 1,801: the fourth box is left out
        assert rows.rows_in_reach(partner, D_SQUARE + 1, whole_clusters=False).tolist() == [0, 1, 2]
        sloped = _sloped_reach(D_SQUARE, "square")
        assert sloped == 2123
        near = rows.rows_in_reach(partner, D_SQUARE + 1, whole_clusters=False, sloped_reach=sloped)
        assert near.tolist() == [0, 1, 2, 3]
        options = ("empty", "empty", "two_layer", D_SQUARE, False, True, "square", 90.0, "never",
                   0, -1, True, False, False)
        whole = _rings_region(_strip() + FAR_ROWS, merge=True)
        part = _kernel.Region.from_rings(KEY, *rows.select(near).rings(), merge=True)
        want = _sorted_columns(whole.distance_pairs(partner, *options))
        assert _sorted_columns(part.distance_pairs(partner, *options)) == want
        # the negative control: the rows of the d + 1 zone cut the marker at x 2,100
        short = _kernel.Region.from_rings(KEY, *rows.select(np.arange(3)).rings(), merge=True)
        assert _sorted_columns(short.distance_pairs(partner, *options)) != want

    @pytest.mark.parametrize("lift", sorted(SQUARE_TWIN_KLAYOUT))
    def test_the_markers_are_klayouts(self, tmp_path, lift):
        path = str(tmp_path / "square.gds")
        _square_twin_layout(path, lift)
        have, _joined = _square_twin_pairs(path)
        assert have == SQUARE_TWIN_KLAYOUT[lift]

    def test_the_route_does_not_merge_the_join(self, tmp_path):
        """On the C++ route: the reached rows alone, and KLayout's marker to x 2,121."""
        path = str(tmp_path / "square.gds")
        _square_twin_layout(path, 0)
        try:
            fallbacks = sum(cpproute.route_counts()["fallback"].values())
            have, joined = _square_twin_pairs(path)
            assert sum(cpproute.route_counts()["fallback"].values()) == fallbacks
        finally:
            pass
        assert have == SQUARE_TWIN_KLAYOUT[0]
        assert object.__getattribute__(joined, "_mhandle") is False


# ---------------------------------------------------------------- the filler-rule twin

ACTIV, GATPOLY, CONT, PSD, FILLER = (1, 0), (5, 0), (6, 0), (14, 0), (5, 22)

#: Where the filler cell (a 5 x 1.4 um box) is placed alone, each beside one thing.
FILLER_ALONE = {
    "activ": (0, -2400),         # 700 below the activ box over the first contact columns
    "contact": (20360, 5000),    # 600 right of the last contact column
    "frame": (-7500, 30000),     # 500 inside the implant frame's hole edge
    "octagon": (12900, 32900),   # 495 off the octagon's 45-degree edge
    "bar": (32137, 8268),        # 805 off the slope-1/2 bar, crossed far away
    "near_miss": (5000, 20960),  # 1,200 above the contacts: no marker
}


def _filler_layout(path):
    """Write the twin: the joined layers and the placed filler cell."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    filler = layout.create_cell("GFILL")
    filler.shapes(layout.layer(*FILLER)).insert(kdb.Box(0, 0, 5000, 1400))

    def put(layer, ring):
        top.shapes(layout.layer(*layer)).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))

    for i in range(50):  # loop-ok: fixture
        for j in range(50):  # loop-ok: fixture
            put(CONT, _rect(400 * i, 400 * j, 400 * i + 160, 400 * j + 160))
    put(ACTIV, _rect(-300, -300, 4000, 20000))
    put(ACTIV, _octagon(10000, 30000, 3000, 900))
    put(ACTIV, _rect(38337, 11000, 41337, 17000))  # crosses the bar at y 13,668.5
    put(GATPOLY, _bar(30000, 10000, 10000, 5000, 1000))
    frame = kdb.Polygon(kdb.Box(-10000, -10000, 70000, 70000))
    frame.insert_hole(kdb.Box(-8000, -8000, 68000, 68000))
    top.shapes(layout.layer(*PSD)).insert(frame)
    top.insert(kdb.CellInstArray(filler.cell_index(), kdb.Trans(24000, 24000),
                                 kdb.Vector(5500, 0), kdb.Vector(0, 5000), 6, 6))
    for x, y in FILLER_ALONE.values():  # loop-ok: fixture
        top.insert(kdb.CellInstArray(filler.cell_index(), kdb.Trans(x, y)))
    layout.write(path)


def _klayout_pairs(path):
    """KLayout 0.30.9's ``(activ + gatpoly + cont + psd).separation(filler, 1.1)``."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()

    def region(layer):
        return kdb.Region(top.begin_shapes_rec(layout.layer(*layer)))

    joined = region(ACTIV) + region(GATPOLY) + region(CONT) + region(PSD)
    pairs = joined.merged().separation_check(region(FILLER), D)
    rows = []
    for ep in pairs.each():  # loop-ok: fixture
        a, b = ep.first, ep.second
        rows.append([a.p1.x, a.p1.y, a.p2.x, a.p2.y, "|" if ep.symmetric else "/",
                     b.p1.x, b.p1.y, b.p2.x, b.p2.y])
    return sorted(rows, key=json.dumps)


def _davinci_pairs(path):
    """The deck's line on the session's route, and the join it checked."""
    import _cmdpairs as cp

    layout = davinci.Layout(path)
    activ, gatpoly, cont, psd, filler = (layout.read_layer(*layer)  # loop-ok: five
                                         for layer in (ACTIV, GATPOLY, CONT, PSD, FILLER))
    joined = activ.join(gatpoly).join(cont).join(psd)
    return cp.pairs_of(joined.separation(filler, D / 1000.0, davinci.euclidean)), joined


class TestTheFillerRuleTwin:
    """GFil.d's shape of check against KLayout 0.30.9."""

    def test_the_markers_are_klayouts(self, tmp_path):
        path = str(tmp_path / "filler.gds")
        _filler_layout(path)
        want = _klayout_pairs(path)
        have, _joined = _davinci_pairs(path)
        # one marker group per filler placed beside something, none for the near miss
        assert len(want) >= 5
        assert have == want

    def test_the_route_does_not_merge_the_join(self, tmp_path):
        """On the C++ route: one C++ call, and the join is never merged whole."""
        path = str(tmp_path / "filler.gds")
        _filler_layout(path)
        try:
            fallbacks = sum(cpproute.route_counts()["fallback"].values())
            have, joined = _davinci_pairs(path)
            assert sum(cpproute.route_counts()["fallback"].values()) == fallbacks
        finally:
            pass
        assert have == _klayout_pairs(path)
        assert object.__getattribute__(joined, "_mhandle") is False
