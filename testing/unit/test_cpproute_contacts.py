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
"""Many small pieces against a few large ones, on the C++ route.

Three shortcuts the contact rules of a large design lean on:

* ``A & B`` / ``A - B`` sort A's lone rectangles against B before any
  clip (``src/kernel/bridge/piece_sort.cpp``): one wholly inside a polygon
  of B, or wholly outside all of them, is answered as it stands; only one
  a boundary of B crosses is clipped. The oracle is KLayout 0.30.9's own
  boolean of the same operands -- the same area (xor empty) and the same
  rows -- on the cases where the sort could go wrong: rectangles touching
  B along an edge from either side, at a corner, with a corner on a B
  vertex, inside B's holes, across a hole's edge, filling a hole exactly,
  inside an island, by sloped edges that pass through a corner or the
  centre, equal to a polygon of B, against polygons of more than 64 edges
  (their edge index), and random fields.
* an EMPTY operand answers at once, also an empty reference into a deep
  layer, which the route cannot bridge as rows: the command is counted as
  a C++ call, not a fallback.
* a two-layer distance check whose receiver is a ``join``'s rows merges
  only the rows its partner can reach (``Region.rows_in_reach``): the
  kernel's answer is the same array, byte for byte, as over the whole
  merge.
"""

import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the bridge's booleans and checks run on the CPU.
pytestmark = pytest.mark.host

KEY = 1 << 16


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


def _frame(x0, y0, x1, y1, t):
    """A square frame as its four bars: merged, one polygon with a hole."""
    return [_rect(x0, y0, x1, y0 + t), _rect(x0, y1 - t, x1, y1),
            _rect(x0, y0 + t, x0 + t, y1 - t), _rect(x1 - t, y0 + t, x1, y1 - t)]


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


def _grid(x0, y0, nx, ny, size, pitch):
    """``nx`` x ``ny`` square contacts."""
    return [_rect(x0 + i * pitch, y0 + j * pitch, x0 + i * pitch + size, y0 + j * pitch + size)
            for i in range(nx) for j in range(ny)]  # loop-ok: fixture


def _region(rings):
    """A merged region over plain rings."""
    if not rings:
        return _kernel.Region.empty(KEY)
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True)


def _random_field(seed, n):
    """Random rectangles on a pitch (never touching) and random boxes and octagons."""
    import random

    rnd = random.Random(seed)
    a = []
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            if rnd.random() < 0.7:
                w, h = rnd.randint(3, 12), rnd.randint(3, 12)
                x, y = 16 * i + rnd.randint(0, 3), 16 * j + rnd.randint(0, 3)
                a.append(_rect(x, y, x + w, y + h))
    b = []
    for _ in range(n // 4 + 1):  # loop-ok: fixture
        x, y = rnd.randint(0, 16 * n), rnd.randint(0, 16 * n)
        b.append(_rect(x, y, x + rnd.randint(20, 200), y + rnd.randint(20, 200)))
    return a, b


def _cases():
    """(id, A rings, B rings): the shapes where a sort could misjudge."""
    hole = [_rect(120, 120, 136, 136), _rect(90, 140, 106, 156), _rect(100, 160, 116, 176),
            _rect(84, 180, 100, 196), _rect(100, 100, 200, 200), _rect(10, 10, 26, 26),
            _rect(180, 100, 196, 116), _rect(200, 150, 216, 166)]
    plate_holes = [_rect(20 + 30 * i, 20 + 30 * j, 40 + 30 * i, 40 + 30 * j)
                   for i in range(10) for j in range(10)]  # loop-ok: fixture
    holey = _region([_rect(0, 0, 320, 320)]).boolean(_region(plate_holes), "not")
    hx, hy, hs = holey.rings()
    keyholed = [list(zip(hx.tolist(), hy.tolist()))]
    assert len(hs) == 1
    random_a, random_b = _random_field(13, 30)
    return [
        ("field", _grid(0, 0, 30, 30, 16, 40), [_rect(100, 100, 700, 500), _rect(300, 700, 1100, 1150)]),
        ("touching", [_rect(0, 0, 16, 16), _rect(84, 0, 100, 16), _rect(0, -16, 16, 0),
                      _rect(100, 30, 116, 46), _rect(100, 100, 116, 116), _rect(-16, -16, 0, 0),
                      _rect(40, 40, 56, 56), _rect(84, 84, 100, 100), _rect(-16, 40, 0, 56)],
         [_rect(0, 0, 100, 100)]),
        ("hole", hole, _frame(0, 0, 300, 300, 100)),
        ("island", hole + [_rect(140, 140, 156, 156), _rect(135, 150, 151, 166)],
         _frame(0, 0, 300, 300, 100) + [_rect(130, 130, 170, 170)]),
        ("octagon", _grid(-120, -120, 15, 15, 16, 16), [_octagon(0, 0, 100, 40)]),
        ("diamond", [_rect(0, 0, 16, 16), _rect(50, -8, 66, 8), _rect(-8, 92, 8, 108),
                     _rect(40, 40, 50, 50), _rect(20, 20, 36, 36), _rect(30, 0, 40, 10)],
         [_diamond(50, 50, 50)]),
        ("equal", [_rect(0, 0, 16, 16), _rect(40, 0, 56, 16), _rect(80, 0, 96, 16)],
         [_rect(0, 0, 16, 16), _rect(36, -4, 60, 20)]),
        ("comb", _grid(0, 0, 60, 8, 6, 10), [_comb(0, 0, 40, 8, 7, 50)]),
        ("holey-plate", _grid(5, 5, 32, 32, 6, 10), keyholed),
        ("mixed", [_rect(0, 0, 16, 16), [(20, 0), (40, 0), (20, 20)], _rect(50, 50, 60, 60),
                   _rect(60, 60, 70, 70), _rect(200, 200, 216, 216)], [_rect(10, 10, 210, 210)]),
        ("random", random_a, random_b),
    ]


def _mesh_case():
    """Fill squares against a power mesh: one polygon of 40 x 40 holes whose box covers them all.

    The squares sit in the holes' middles, on a hole's edge from inside, at
    a hole's corner, across a bar, wholly on a bar, and outside the mesh
    touching it -- the shortest ray out of the mesh's box runs left, right,
    up or down depending on where each one is.
    """
    bars = [_rect(0, 0, 4010, 10)] + [_rect(0, 100 * j, 4010, 100 * j + 10) for j in range(1, 41)]
    bars += [_rect(100 * i, 0, 100 * i + 10, 4010) for i in range(41)]  # loop-ok: fixture
    mesh = _region(bars)
    mx, my, ms = mesh.rings()
    at = np.concatenate(([0], np.cumsum(ms)))
    mesh_rings = [list(zip(mx[at[k]:at[k + 1]].tolist(), my[at[k]:at[k + 1]].tolist()))
                  for k in range(len(ms))]  # loop-ok: fixture
    squares = []
    for i in range(40):  # loop-ok: fixture
        for j in range(40):  # loop-ok: fixture
            x, y = 100 * i + 10, 100 * j + 10
            kind = (i * 7 + j * 3) % 6
            if kind == 0:
                squares.append(_rect(x + 40, y + 40, x + 50, y + 50))  # a hole's middle
            elif kind == 1:
                squares.append(_rect(x, y + 30, x + 12, y + 42))  # on the hole's left edge
            elif kind == 2:
                squares.append(_rect(x, y, x + 8, y + 8))  # at its corner
            elif kind == 3:
                squares.append(_rect(x - 14, y + 20, x + 4, y + 30))  # across the bar
            elif kind == 4:
                squares.append(_rect(x - 9, y + 50, x - 2, y + 60))  # on the bar
    squares += [_rect(4010, 500, 4030, 520), _rect(-20, -20, 0, 0), _rect(1000, 4010, 1020, 4030)]
    return "mesh", squares, mesh_rings


def _klayout_answer(a_rings, b_rings, op):
    """KLayout's own boolean of the same operands."""
    import klayout.db as kdb

    def region(rings):
        return kdb.Region([kdb.Polygon([kdb.Point(x, y) for x, y in r]) for r in rings])  # loop-ok: fixture

    a, b = region(a_rings), region(b_rings)
    return (a & b) if op == "and" else (a - b)


def _as_klayout(pieces):
    """Our pieces (a region's ring stream) as a KLayout region, row for row."""
    import klayout.db as kdb

    x, y, sizes = pieces.rings()
    out = kdb.Region()
    at = 0
    for s in sizes.tolist():  # loop-ok: fixture
        out.insert(kdb.SimplePolygon([kdb.Point(int(x[at + k]), int(y[at + k]))
                                      for k in range(s)], True))  # loop-ok: fixture
        at += s
    return out


class TestThePieceSort:
    """Rectangles sorted against a merged operand give KLayout's answer."""

    @pytest.mark.parametrize("op", ["and", "not"])
    @pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
    def test_the_answer_is_klayouts(self, case, op):
        _name, a_rings, b_rings = case
        pieces, _view = _region(a_rings).boolean_split(_region(b_rings), op)
        want = _klayout_answer(a_rings, b_rings, op)
        have = _as_klayout(pieces)
        assert (have ^ want).is_empty()
        assert pieces.count() == want.count()

    @pytest.mark.parametrize("op", ["and", "not"])
    @pytest.mark.parametrize("case", _cases() + [_mesh_case()], ids=lambda c: c[0])
    def test_either_centre_ray_gives_the_same_pieces(self, case, op):
        """The shortest axis ray and the rightward one place every centre alike."""
        _name, a_rings, b_rings = case
        a, b = _region(a_rings), _region(b_rings)
        before = _kernel._rightward_centre_ray(True)
        try:
            rightward = [r.tolist() for r in a.boolean_split(b, op)[0].rings()]
        finally:
            _kernel._rightward_centre_ray(before)
        shortest = [r.tolist() for r in a.boolean_split(b, op)[0].rings()]
        assert shortest == rightward

    def test_the_mesh_answer_is_klayouts(self):
        _name, a_rings, b_rings = _mesh_case()
        for op in ("and", "not"):  # loop-ok: two booleans
            pieces, _view = _region(a_rings).boolean_split(_region(b_rings), op)
            want = _klayout_answer(a_rings, b_rings, op)
            assert (_as_klayout(pieces) ^ want).is_empty()

    def test_a_rectangle_wholly_inside_is_kept_as_it_stands(self):
        """Its own four vertices, not a clipped copy: nothing was clipped."""
        a = _region([_rect(10, 10, 26, 26)])
        pieces, view = a.boolean_split(_region([_rect(0, 0, 100, 100)]), "and")
        assert view is None
        assert [r.tolist() for r in pieces.rings()] == [r.tolist() for r in a.rings()]

    def test_a_crossed_rectangle_is_still_clipped(self):
        pieces, _view = _region([_rect(90, 10, 110, 30)]).boolean_split(
            _region([_rect(0, 0, 100, 100)]), "and")
        assert pieces.area() == 10 * 20


def _raw_rows_cases():
    """(id, rings): raw rows whose merge drops rectangles lying inside other rows."""
    import random

    plate = _region([_rect(0, 0, 300, 300)]).boolean(_region([_rect(100, 100, 200, 200)]), "not")
    hx, hy, _hs = plate.rings()
    keyholed = list(zip(hx.tolist(), hy.tolist()))
    rnd = random.Random(21)
    rows = []
    for _ in range(1500):  # loop-ok: fixture
        x, y = rnd.randint(0, 3000), rnd.randint(0, 3000)
        w, h = rnd.choice([(16, 16), (rnd.randint(20, 400), rnd.randint(20, 400))])
        rows.append(_rect(x, y, x + w, y + h))
    return [
        ("activ", [_rect(0, 0, 400, 300)] + _grid(10, 10, 12, 9, 16, 32)
         + [_rect(0, 100, 16, 116), _rect(390, 100, 410, 116), _rect(500, 0, 516, 16)]),
        ("two-rows", [_rect(0, 0, 200, 100), _rect(100, 0, 300, 100), _rect(150, 40, 166, 56)]),
        ("equal", [_rect(0, 0, 16, 16)] * 3),
        ("keyhole", [keyholed, _rect(120, 120, 136, 136), _rect(20, 20, 36, 36), _rect(90, 140, 110, 156)]),
        ("comb", [_comb(0, 0, 40, 8, 7, 50)] + _grid(0, 0, 60, 8, 6, 10)),
        ("nested", [_rect(10, 10, 20, 20), _rect(0, 0, 30, 30), _rect(5, 5, 25, 25), _rect(-10, -10, 40, 40)]),
        ("octagon", [_octagon(0, 0, 100, 40)] + _grid(-120, -120, 15, 15, 16, 16)),
        ("random", rows),
    ]


class TestTheMergeOfRawRows:
    """A merge of raw rows -- a ``join``'s merged view -- is KLayout's merge.

    A rectangle lying inside another row adds nothing to the union and is
    dropped before it (``bridge::rectangles_inside_other_rows``): rows on a
    containing row's edge, across it, inside two overlapping rows, equal
    duplicates, a chain of nested rectangles, a rectangle in a keyholed
    row's hole (kept), rows of more than 64 edges and sloped ones.
    """

    @pytest.mark.parametrize("case", _raw_rows_cases(), ids=lambda c: c[0])
    def test_the_merge_is_klayouts(self, case):
        import klayout.db as kdb

        _name, rings = case
        xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
        ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
        sizes = np.array([len(r) for r in rings], dtype=np.int64)
        merged = _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True)
        want = kdb.Region([kdb.Polygon([kdb.Point(x, y) for x, y in r]) for r in rings])  # loop-ok: fixture
        want.merge()
        assert (_as_klayout(merged) ^ want).is_empty()
        assert merged.count() == want.count()

    @pytest.mark.parametrize("case", _raw_rows_cases(), ids=lambda c: c[0])
    def test_either_centre_ray_gives_the_same_merge(self, case):
        _name, rings = case
        xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
        ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
        sizes = np.array([len(r) for r in rings], dtype=np.int64)
        before = _kernel._rightward_centre_ray(True)
        try:
            rightward = [r.tolist() for r in _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True).rings()]
        finally:
            _kernel._rightward_centre_ray(before)
        shortest = [r.tolist() for r in _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True).rings()]
        assert shortest == rightward


def _empty_reference(tmp_path):
    """A deep layer (a cell placed twice) and an empty reference into it.

    Returns
    -------
    tuple
        ``(deep, empty_ref, flat_box)``: the reference names no rows of a
        layer whose rows are not flat.
    """
    import _gdsgen as g
    import _layoutgen

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 1000), (3000, 1000), (3000, 0)]))
    top = g.structure("TOP", g.sref("LEAF", 0, 0) + g.sref("LEAF", 0, 4000)
                      + g.boundary(2, 0, [(0, 0), (0, 6000), (2000, 6000), (2000, 0)]))
    path = _layoutgen.write(str(tmp_path / "deep.gds"), g.library(leaf + top))
    layout = davinci.Layout(path)
    deep = layout.read_layer(1, 0)
    return deep, deep.select([]), layout.read_layer(2, 0)


class TestAnEmptyOperand:
    """An empty reference into a deep layer answers on the route."""

    def test_the_reference_bridges_as_no_rows(self, tmp_path):
        """A reference into deep rows bridges as the rows it names: none.

        (It used to be refused as rows; the route still answers an empty
        operand from its slots, before any projection -- below.)
        """
        from davinci._cppcmds import _flat_rows

        _deep, empty, _box = _empty_reference(tmp_path)
        assert empty.lay_type == "polygon_ref" and empty.size == 0
        x, y, sizes, _clockwise, _merged = _flat_rows(empty)
        assert len(x) == len(y) == len(sizes) == 0

    @pytest.mark.parametrize("call,rows", [
        (lambda box, empty: box - empty, 1),
        (lambda box, empty: box & empty, 0),
        (lambda box, empty: empty - box, 0),
        (lambda box, empty: box | empty, 1),
        (lambda box, empty: box.separation(empty, 0.5), 0),
        (lambda box, empty: box.enclosed(empty, 0.5), 0),
        (lambda box, empty: box.interacting(empty), 0),
    ], ids=["not", "and", "empty-not", "or", "separation", "enclosed", "interacting"])
    def test_a_command_is_a_cpp_call(self, tmp_path, call, rows):
        _deep, empty, box = _empty_reference(tmp_path)
        before = cpproute.route_counts()
        answer = call(box, empty)
        after = cpproute.route_counts()
        assert sum(after["fallback"].values()) == sum(before["fallback"].values())
        assert sum(after["cpp"].values()) == sum(before["cpp"].values()) + 1
        assert answer.size == rows

    def test_a_join_with_it_is_the_other_rows(self, tmp_path):
        _deep, empty, box = _empty_reference(tmp_path)
        before = sum(cpproute.route_counts()["fallback"].values())
        joined = box.join(empty)
        assert sum(cpproute.route_counts()["fallback"].values()) == before
        assert joined.size == 1 and joined.area() == box.area()


def _join_rows(seed=7):
    """A ``join``'s carrier: overlapping boxes in clusters, far and near a partner.

    Returns
    -------
    tuple
        ``(rows, partner)``: the unmerged rows (a few thousand boxes in
        chains whose boxes overlap, some chains reaching the partner and
        running far beyond it) and a merged partner of two polygons.
    """
    import random

    rnd = random.Random(seed)
    rings = []
    for c in range(60):  # loop-ok: fixture
        x, y = rnd.randint(0, 40000), rnd.randint(0, 40000)
        for _k in range(rnd.randint(1, 60)):  # loop-ok: fixture
            w, h = rnd.randint(50, 900), rnd.randint(50, 900)
            rings.append(_rect(x, y, x + w, y + h))
            x += rnd.randint(-200, 600)
            y += rnd.randint(-200, 600)
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    rows = _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=False)
    partner = _region([_rect(20000, 20000, 26000, 21000), _octagon(9000, 30000, 3000, 900)])
    return rows, partner


class TestTheReceiverPartnersReach:
    """A two-layer check over a ``join`` merges only what its partner reaches."""

    @pytest.mark.parametrize("check", [
        ("empty", "empty", 1200, False, "euclidian"),
        ("empty", "empty", 3000, True, "square"),
        ("material", "material", 800, False, "projection"),
        ("empty", "material", 2500, True, "euclidian"),
        ("material", "empty", 2500, False, "euclidian"),
    ], ids=["separation", "separation-whole", "overlap", "enclosed-whole", "enclosing"])
    def test_the_pairs_are_those_of_the_whole_merge(self, check):
        subject_faces, partner_faces, d, whole, metric = check
        rows, partner = _join_rows()
        reached = rows.rows_in_reach(partner, d + 1)
        assert 0 < len(reached) < rows.count()
        whole_merge = _kernel.Region.from_rings(KEY, *rows.rings(), merge=True)
        part_merge = _kernel.Region.from_rings(KEY, *rows.select(reached).rings(), merge=True)
        options = (subject_faces, partner_faces, "two_layer", d, False, True, metric, 90.0,
                   "never", 0, -1, True, whole, False)
        want = whole_merge.distance_pairs(partner, *options)
        have = part_merge.distance_pairs(partner, *options)
        assert want.shape[1] > 0
        np.testing.assert_array_equal(have, want)

    def test_the_merged_polygons_are_the_whole_merges(self):
        """Whole clusters: each polygon is one of the whole merge's, in order."""
        rows, partner = _join_rows(11)
        reached = rows.rows_in_reach(partner, 1001)
        whole_merge = _kernel.Region.from_rings(KEY, *rows.rings(), merge=True)
        part_merge = _kernel.Region.from_rings(KEY, *rows.select(reached).rings(), merge=True)
        found = whole_merge.rows_of(part_merge)
        assert len(found) > 0 and int(found.min()) >= 0
        assert np.all(np.diff(found) > 0)

    def test_the_layer_command_is_the_1_2_0_answer(self, request, tmp_path):
        """``a.join(b).separation(c)`` on the route: no fallback, the frozen pairs."""
        import _cmdpairs as cp
        import _gdsgen as g
        import _layoutgen

        rows, _partner = _join_rows(5)
        x, y, sizes = rows.rings()
        body, at = b"", 0
        for k, s in enumerate(sizes.tolist()):  # loop-ok: fixture
            ring = list(zip(x[at:at + s].tolist(), y[at:at + s].tolist()))
            body += g.boundary(1 + k % 2, 0, ring)
            at += s
        body += g.boundary(3, 0, _rect(20000, 20000, 26000, 21000))
        path = _layoutgen.write(str(tmp_path / "join.gds"), g.library(g.structure("TOP", body)))

        def check():
            layout = davinci.Layout(path)
            a, b, c = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three
            return cp.pairs_of(a.join(b).separation(c, 1.2))

        from _frozen import Frozen

        before = cpproute.route_counts()
        have = check()
        after = cpproute.route_counts()
        assert sum(after["fallback"].values()) == sum(before["fallback"].values())
        # the frozen answer is the pairs the route was first held to
        have, want = Frozen(__file__).expect(request, have)
        assert len(want) > 0 and have == want

    def test_nothing_in_reach_is_no_row(self):
        rows, _partner = _join_rows()
        far = _region([_rect(10 ** 7, 10 ** 7, 10 ** 7 + 10, 10 ** 7 + 10)])
        assert len(rows.rows_in_reach(far, 1000)) == 0

    def test_a_bound_passed_answers_every_row(self):
        """``most``: past it every row; at or above the answer, the answer."""
        rows, partner = _join_rows()
        full = rows.rows_in_reach(partner, 1001)
        assert 0 < len(full) < rows.count()
        for most in (len(full), len(full) + 1, rows.count()):  # loop-ok: three bounds
            np.testing.assert_array_equal(rows.rows_in_reach(partner, 1001, most), full)
        np.testing.assert_array_equal(rows.rows_in_reach(partner, 1001, 0), np.arange(rows.count()))


#: The ``join``'s first layer: a 14 x 14 grid of 160-dbu contacts on a 400 pitch.
#: The receiver's choice is relative -- at most one partner per sixteen rows,
#: then "more than half the rows in reach?" -- so 198 rows ask it as a
#: 1,602-row join did, and the eight strips' pairs cost a tenth of thirty's.
_CONTACTS = _grid(0, 0, 14, 14, 160, 400)

#: Its second: a box over one contact and a bar bridging two, beside the centre.
_BARS = [_rect(2380, 2380, 2580, 2580), _rect(2500, 2440, 2850, 2520)]


def _spread_scene(tmp_path, partner_rings):
    """The ``join``'s two layers and a partner (layer 3), as a GDS path."""
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(1, 0, r) for r in _CONTACTS)  # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, r) for r in _BARS)  # loop-ok: fixture
    body += b"".join(g.boundary(3, 0, r) for r in partner_rings)  # loop-ok: fixture
    return _layoutgen.write(str(tmp_path / "spread.gds"), g.library(g.structure("TOP", body)))


def _klayout_separation(partner_rings, d):
    """KLayout 0.30.9's ``(l1 + l2).separation(l3, d)``, as ``pairs_of`` rows."""
    import json

    import klayout.db as kdb

    def region(rings):
        return kdb.Region([kdb.Polygon([kdb.Point(x, y) for x, y in r]) for r in rings])  # loop-ok: fixture

    pairs = (region(_CONTACTS) + region(_BARS)).merged().separation_check(region(partner_rings), d)
    rows = []
    for ep in pairs.each():  # loop-ok: fixture
        a, b = ep.first, ep.second
        rows.append([a.p1.x, a.p1.y, a.p2.x, a.p2.y, "|" if ep.symmetric else "/",
                     b.p1.x, b.p1.y, b.p2.x, b.p2.y])
    return sorted(rows, key=json.dumps)


class TestAPartnerSpreadOverTheReceiver:
    """A few partner polygons whose BOX spans the receiver, few rows in reach.

    The receiver merges only the rows they reach, whatever the partner's
    box: three fill-like squares off two corners of a 198-row ``join``
    and in a gap at its centre (beside a box over a contact and a bar
    bridging two, which the merge joins) reach a handful of rows, and the
    join stays unmerged. Eight strips between the contact rows -- few
    enough partners for the reach test, 8 x 16 <= 198 -- reach nine rows
    of contacts and the bars, 128 rows: more than half, so the whole
    merge, which the receiver keeps. The pairs are KLayout 0.30.9's in both.
    """

    SPREAD = [_rect(-700, -700, -300, -300), _rect(5600, 5600, 6000, 6000),
              _rect(2620, 2620, 2740, 2740)]
    STRIPS = [_rect(-300, 400 * j + 200, 5660, 400 * j + 360) for j in range(8)]  # loop-ok: fixture

    def _check(self, path, d):
        """``a.join(b).separation(c, d)`` on the route, with the join layers."""
        import _cmdpairs as cp

        layout = davinci.Layout(path)
        a, b, c = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three
        joined = a.join(b)
        return cp.pairs_of(joined.separation(c, d / 1000.0)), joined

    def test_few_rows_in_reach_merge_alone(self, tmp_path):
        path = _spread_scene(tmp_path, self.SPREAD)
        before = sum(cpproute.route_counts()["fallback"].values())
        got = self._check(path, 600)
        assert sum(cpproute.route_counts()["fallback"].values()) == before
        want = _klayout_separation(self.SPREAD, 600)
        assert len(want) > 0
        assert got[0] == want
        # never merged whole: a whole merge is kept on the receiver
        assert object.__getattribute__(got[1], "_mhandle") is False

    def test_most_rows_in_reach_merge_whole(self, tmp_path):
        path = _spread_scene(tmp_path, self.STRIPS)
        got = self._check(path, 300)
        want = _klayout_separation(self.STRIPS, 300)
        assert len(want) > 0
        assert got[0] == want
        kept = object.__getattribute__(got[1], "_mhandle")
        assert kept is not None and kept is not False


# A BOWTIE: its two edges cross at (10800, 800). The large lobe (to the
# right) sets the ring's way round, so the small lobe -- the triangle
# (10000, 0), (10800, 800), (10000, 1000), 400,000 dbu^2 -- winds -1.
_BOWTIE = [(10000, 0), (14000, 4000), (14000, 0), (10000, 1000)]


def _raw_merge(rings):
    """The merge of raw rows (a ``join``'s merged view) and KLayout's merge."""
    import klayout.db as kdb

    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    merged = _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True)
    want = kdb.Region([kdb.Polygon([kdb.Point(x, y) for x, y in r]) for r in rings])  # loop-ok: fixture
    want.merge()
    return _as_klayout(merged), want


class TestARowThatCrossesItself:
    """The drop of rectangles inside other rows, beside a self-crossing row.

    KLayout fills each row by its own interior, so a bowtie's -1 lobe stays
    material under a +1 row over it. The merge sums the rows' winding numbers,
    and resolves a self-crossing row by itself first wherever it winds against
    another row of its task, so the lobe no longer cancels that row. A
    rectangle dropped inside another row (``bridge::rectangles_inside_other_rows``)
    then leaves the union unchanged: inside the lobe and inside a +1 row
    straddling the lobe's edge the merge is KLayout's.
    """

    @pytest.mark.parametrize("rings", [
        [list(reversed(_BOWTIE)), _rect(10050, 300, 10150, 400), _rect(13000, 500, 13100, 600),
         _rect(13000, 500, 13100, 600)],
        [_BOWTIE, _rect(10020, 200, 10200, 600), _rect(10050, 300, 10150, 400),
         _rect(13000, 500, 13100, 600)],
    ], ids=["rectangle-in-the-lobe", "nested-rectangles-in-the-lobe"])
    def test_inside_the_lobe_the_merge_is_klayouts(self, rings):
        """A rectangle inside the -1 lobe no longer cancels it."""
        have, want = _raw_merge(rings)
        assert (have ^ want).is_empty()

    def test_over_the_lobe_edge_the_merge_is_klayouts(self):
        """A rectangle inside a row that straddles the lobe's edge, and inside the lobe.

        The straddling row and the lobe once cancelled to 60,000 dbu^2 short of KLayout.
        """
        have, want = _raw_merge([_BOWTIE, _rect(9900, 300, 10300, 500), _rect(10050, 350, 10150, 450),
                                 _rect(13000, 500, 13100, 600)])
        assert (have ^ want).is_empty()


@pytest.fixture
def box_limit():
    """Lowers the bridge's box-grid limit for one test, and restores it.

    Yields
    ------
    callable
        ``set(n)``: the most boxes one grid may hold until the test ends.
    """
    before = _kernel._box_grid_limit()
    yield _kernel._box_grid_limit
    _kernel._box_grid_limit(before)


class TestAboveTheBoxGridLimit:
    """More boxes than one box grid holds: the command still answers.

    The rectangle sort, the drop of rectangles inside other rows and the
    reach each index boxes in a grid of 32-bit offsets (at most 67,108,863
    boxes). Above that each decides nothing -- every piece clipped, every
    row unioned, every row reached -- and the answer is the one without the
    shortcut. A lowered limit reaches those answers with a few boxes.
    """

    def test_the_limit_is_the_grids_own(self, box_limit):
        assert box_limit() == 67_108_863
        box_limit(10 ** 12)
        assert box_limit() == 67_108_863

    @pytest.mark.parametrize("limit", [0, 100], ids=["no-box", "few-edges"])
    @pytest.mark.parametrize("op", ["and", "not"])
    @pytest.mark.parametrize("case", [c for c in _cases() if c[0] in ("field", "comb", "holey-plate", "random")],
                             ids=lambda c: c[0])
    def test_the_sort_decides_nothing(self, box_limit, case, op, limit):
        """No polygon of B fits (0), or only B's many-edged polygon does not (100)."""
        _name, a_rings, b_rings = case
        a, b = _region(a_rings), _region(b_rings)
        box_limit(limit)
        pieces, _view = a.boolean_split(b, op)
        want = _klayout_answer(a_rings, b_rings, op)
        assert (_as_klayout(pieces) ^ want).is_empty()
        assert pieces.count() == want.count()

    @pytest.mark.parametrize("limit,rings", [
        (0, [_rect(0, 0, 400, 300)] + _grid(10, 10, 12, 9, 16, 32)),
        (100, [_comb(0, 0, 40, 8, 7, 50)] + _grid(0, 0, 10, 4, 6, 10)),
    ], ids=["no-box", "few-edges"])
    def test_the_merge_drops_nothing(self, box_limit, limit, rings):
        """No row fits (0), or only the many-edged row does not (100)."""
        box_limit(limit)
        have, want = _raw_merge(rings)
        assert (have ^ want).is_empty()
        assert have.count() == want.count()

    def test_every_row_is_reached(self, box_limit):
        rows, partner = _join_rows()
        assert 0 < len(rows.rows_in_reach(partner, 1001)) < rows.count()
        box_limit(5)
        np.testing.assert_array_equal(rows.rows_in_reach(partner, 1001), np.arange(rows.count()))

    def test_the_layer_commands_answer(self, request, box_limit, tmp_path):
        """``&``, ``-`` and a join's ``separation`` on the route: the frozen answers."""
        import _cmdpairs as cp
        import _gdsgen as g
        import _layoutgen

        body = b"".join(g.boundary(1, 0, r) for r in _grid(0, 0, 30, 30, 16, 40))  # loop-ok: fixture
        body += g.boundary(2, 0, _rect(100, 100, 700, 500)) + g.boundary(2, 0, _rect(300, 700, 1100, 1150))
        body += g.boundary(3, 0, _rect(2000, 0, 2100, 100))
        path = _layoutgen.write(str(tmp_path / "limit.gds"), g.library(g.structure("TOP", body)))

        def answers():
            layout = davinci.Layout(path)
            a, b, c = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three
            both, rest = a & b, a - b
            return (int(both.size), int(both.area().value), int(rest.size), int(rest.area().value),
                    cp.pairs_of(a.join(b).separation(c, 1.0)))

        from _frozen import Frozen

        box_limit(0)
        before = cpproute.route_counts()
        have = answers()
        after = cpproute.route_counts()
        assert sum(after["fallback"].values()) == sum(before["fallback"].values())
        assert have[0] > 0 and have[2] > 0 and len(have[4]) > 0
        # the frozen answer: sizes, areas, pairs
        have, want = Frozen(__file__).expect(request, have)
        assert have == want
