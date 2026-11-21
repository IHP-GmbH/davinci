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
"""The exact union keeps a hole Clipper2 files as a top-level ring.

Where squares kiss at their corners, Clipper2's union can return a hole
whose corners all lie on its hull as a ROOT of its answer tree (depth 0,
not nested under the hull) with negative area. The tree's reading dropped
every root of negative area as a loop the rounding of a crossing turned
inside out, so such a hole came back filled: a 3 x 3 lattice of 100 dbu
squares drawn as one stitched polygon read 100,000 dbu^2 where KLayout
0.30.9 reads 90,000, and a difference cutting the merged lattice filled one
hole too. Such a ring is now kept as a hole of the material that covers
it; an inside-out sliver lies beside material, never in it, and is still
dropped.

Held here against KLayout 0.30.9 exactly (the XOR of the two answers is
empty), flat and deep, on the session's route: lattices of squares and of
sloped rhombi kissing at their corners, a block whose hole touches its hull
at a vertex, a lattice inside a frame whose hole it kisses, a lattice of
such framed lattices -- each drawn as squares, as KLayout's merged polygon
(GDS has no holes, so it is written stitched) and as one stitched ring of
our own export -- read merged, as holes, and cut by a notch.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci

A, B = (1, 0), (2, 0)

# The lattice's merged polygon as ONE stitched ring, as the C++ route's
# export wrote it; merged again, Clipper2 files its hole (200,100)-(300,200)
# as a root of the answer tree
LATTICE_RING = [
    (500, 100), (500, 0), (400, 0), (400, -100), (300, -100), (300, -200),
    (200, -200), (200, -100), (300, -100), (300, 0), (400, 0), (400, 100),
    (300, 100), (300, 0), (200, 0), (200, -100), (100, -100), (100, 0),
    (200, 0), (200, 100), (300, 100), (300, 200), (200, 200), (200, 100),
    (100, 100), (100, 0), (0, 0), (0, 100), (100, 100), (100, 200),
    (200, 200), (200, 300), (300, 300), (300, 200), (400, 200), (400, 100)]


def _box(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _lattice(n, d, x0=0, y0=0):
    """An n x n diagonal lattice of squares of side ``d`` kissing at their corners.

    The square (i, j) sits at (d (i + j), d (i - j)): merged, one polygon
    whose (n - 1)^2 holes each touch their neighbours at a corner.
    """
    return [_box(x0 + d * (i + j), y0 + d * (i - j), x0 + d * (i + j) + d, y0 + d * (i - j) + d)
            for i in range(n) for j in range(n)]  # loop-ok: fixture


def _rhombi(n, a, b, x0=0, y0=0):
    """An n x n grid of rhombi of half-diagonals ``a`` (x) and ``b`` (y) kissing at corners.

    Centred at (2a i, 2b j): neighbours meet at a corner, and the gap
    between four of them is a rhombic hole bounded by sloped edges.
    """
    out = []
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            cx, cy = x0 + 2 * a * i, y0 + 2 * b * j
            out.append([(cx, cy - b), (cx + a, cy), (cx, cy + b), (cx - a, cy)])
    return out


def _block(d, x0=0, y0=0):
    """A 3 x 3 block of squares without its centre and its top-right square."""
    return [_box(x0 + i * d, y0 + j * d, x0 + i * d + d, y0 + j * d + d)
            for i in range(3) for j in range(3)  # loop-ok: fixture
            if (i, j) not in ((1, 1), (2, 2))]


def _frame(x0, y0, x1, y1, d):
    """Four bars of width ``d`` around the box (x0, y0)-(x1, y1), its hole."""
    return [_box(x0 - d, y0 - d, x1 + d, y0), _box(x0 - d, y1, x1 + d, y1 + d),
            _box(x0 - d, y0, x0, y1), _box(x1, y0, x1 + d, y1)]


def _framed(n, d, x0=0, y0=0):
    """A lattice inside a frame whose hole is the lattice's box: its outer squares touch it."""
    lattice = _lattice(n, d, x0, y0)
    xs = [p[0] for r in lattice for p in r]  # loop-ok: fixture
    ys = [p[1] for r in lattice for p in r]  # loop-ok: fixture
    return _frame(min(xs), min(ys), max(xs), max(ys), d) + lattice


def _island(n, d):
    """A lattice standing free inside a frame's hole: kissing holes in an island."""
    lattice = _lattice(n, d)
    xs = [p[0] for r in lattice for p in r]  # loop-ok: fixture
    ys = [p[1] for r in lattice for p in r]  # loop-ok: fixture
    return _frame(min(xs) - d, min(ys) - d, max(xs) + d, max(ys) + d, d) + lattice


# shape -> (its rings, a notch that cuts one of its pieces)
SHAPES = {
    "lattice3": (_lattice(3, 100), _box(-10, 40, 10, 60)),
    "lattice5": (_lattice(5, 100), _box(190, 240, 210, 260)),
    "lattice7_odd_side": (_lattice(7, 37), _box(-5, 10, 5, 20)),
    "rhombi3_45": (_rhombi(3, 100, 100), _box(-110, -10, -90, 10)),
    "rhombi5_3to7": (_rhombi(5, 70, 30), _box(-80, -5, -60, 5)),
    "block": (_block(100), _box(-10, 40, 10, 60)),
    "framed_lattice": (_framed(3, 100), _box(-110, 40, -90, 60)),
    "framed_lattices": (_framed(3, 100) + _framed(3, 100, 1000) + _framed(3, 100, 0, 1000),
                        _box(890, 40, 910, 60)),
    "island_lattice": (_island(3, 100), _box(-10, 40, 10, 60)),
}

FORMS = ("rows", "klayout_merged", "stitched_ring")


def _draw(top, layer, rings, form):
    """Insert ``rings`` on ``layer`` of ``top`` in one of the three forms."""
    region = kdb.Region()
    for ring in rings:  # loop-ok: fixture
        region.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    if form == "rows":
        top.shapes(layer).insert(region)
    else:
        # one polygon per merged piece; the GDS writer stitches its holes
        top.shapes(layer).insert(region.merged())


def _write(path, shape, form, deep):
    """Write one shape on A and its notch on B; return both as KLayout reads them."""
    rings, notch = SHAPES[shape]
    layout = kdb.Layout()
    layout.dbu = 0.001
    a, b = layout.layer(*A), layout.layer(*B)
    top = layout.create_cell("TOP")
    holder = layout.create_cell("SHAPE") if deep else top
    if form == "stitched_ring":
        holder.shapes(a).insert(kdb.SimplePolygon([kdb.Point(*p) for p in LATTICE_RING], True))
        rings_far = [[(x + 20000, y) for x, y in r] for r in rings]  # loop-ok: fixture
        _draw(holder, a, rings_far, "klayout_merged")
    else:
        _draw(holder, a, rings, form)
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, False, 0, 0)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, True, 0, -3000)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(1, False, 60000, 0)))
    top.shapes(b).insert(kdb.Box(*notch[0], *notch[2]))
    layout.write(path)
    again = kdb.Layout()
    again.read(path)  # as written: the stitched polygons as GDS holds them
    t = again.top_cell()
    a_kl, b_kl = kdb.Region(), kdb.Region()
    a_kl.insert(t.begin_shapes_rec(again.layer(*A)))  # copied now: the layout dies here
    b_kl.insert(t.begin_shapes_rec(again.layer(*B)))
    return a_kl, b_kl


def _as_klayout(layer):
    """Our polygon answer as a merged KLayout region.

    On the C++ route it is read through its region's hulls and holes (each
    hull opens a polygon, the holes after it go into it): its rows are a
    stitched export whose keyhole cuts land rounded on sloped edges, which
    would read a bend the answer does not have. Elsewhere through its rows.
    """
    from davinci import cpproute

    if isinstance(layer, cpproute.CppLayer):
        return _wound_as_klayout(layer._cpp_region().hull_and_hole_rings())
    flat = layer.merged() if layer.is_ref else layer
    x, y, sizes, _ = flat.flatten().row_vertices()
    x, y, sizes = (np.asarray(column) for column in (x, y, sizes))  # loop-ok: three
    region = kdb.Region()
    at = 0
    for size in sizes.tolist():  # loop-ok: fixture
        region.insert(kdb.SimplePolygon([kdb.Point(int(x[k]), int(y[k]))
                                         for k in range(at, at + size)], True))
        at += size
    return region.merged()


def _wound_as_klayout(stream):
    """A hull-and-hole ring stream (hulls clockwise, holes after them) as KLayout polygons."""
    x, y, sizes = stream
    out, current, at = kdb.Region(), None, 0
    for n in sizes.tolist():  # loop-ok: fixture
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        at += n
        twice = sum(ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]
                    for k in range(n))  # loop-ok: fixture
        points = [kdb.Point(*p) for p in ring]  # loop-ok: fixture
        if twice < 0:
            if current is not None:
                out.insert(current)
            current = kdb.Polygon(points)
        else:
            current.insert_hole(points)
    if current is not None:
        out.insert(current)
    return out.merged()


COMMANDS = {
    "merged": (lambda a, b: a.merged(), lambda a, b: a.merged()),
    "holes": (lambda a, b: a.holes(), lambda a, b: a.merged().holes()),
    "not_notch": (lambda a, b: a - b, lambda a, b: a - b),
    "and_box": (lambda a, b: a & a.extents(), lambda a, b: a & a.extents()),
}


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_answer_is_klayouts(tmp_path, shape, form, deep):
    """Every command over a read of the shape answers KLayout 0.30.9's geometry.

    ``flat``: the shape drawn in the top cell; ``deep``: in a cell placed
    upright, mirrored and turned.
    """
    # The 3 x 3 grid of 45-degree rhombi once merged to 228,015 dbu^2 on
    # release 1.2.0's Python body against KLayout's 180,000: the voids the
    # rhombi close at their corners were cut to a shape outside them. The
    # C++ route answers KLayout's (see test_union_pinched_void.py).
    path = str(tmp_path / "shape.gds")
    a_kl, b_kl = _write(path, shape, form, deep)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*A), layout.read_layer(*B)
    for name, (ours, theirs) in COMMANDS.items():  # loop-ok: four commands
        want = theirs(a_kl, b_kl).merged()
        have = _as_klayout(ours(a, b))
        assert not want.is_empty(), name
        if name == "not_notch" and shape.startswith("rhombi"):
            # the notch cuts sloped edges off the grid: each crossing is
            # rounded, and the two engines may land it a dbu apart
            assert (have ^ want).sized(-1).is_empty(), (name, have.area(), want.area())
        else:
            assert (have ^ want).is_empty(), (name, have.area(), want.area())


# The lattice ring scaled x20 (its misfiled hole (4000,2000)-(6000,4000)) and
# the lattice ring standing free in that hole, each one stitched polygon: the
# inner ring's misfiled hole lies in the subtree of the outer one's
NESTED_RINGS = [[(20 * x, 20 * y) for x, y in LATTICE_RING],
                [(x + 4700, y + 2900) for x, y in LATTICE_RING]]  # loop-ok: fixture
# a third level: the ring x40 (hole (8000,4000)-(12000,8000)), the ring x6
# free in that hole (its hole (9700,6300)-(10300,6900)), the ring free in that
DEEPER_RINGS = [[(40 * x, 40 * y) for x, y in LATTICE_RING],
                [(6 * x + 8500, 6 * y + 5700) for x, y in LATTICE_RING],
                [(x + 9750, y + 6550) for x, y in LATTICE_RING]]  # loop-ok: fixture


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("rings", ["nested", "deeper"])
def test_a_misfiled_hole_inside_a_placed_one_is_kept(tmp_path, rings, deep):
    """A lattice standing in a misfiled hole keeps its own misfiled hole.

    The inner lattice's hole sits in the subtree of the outer lattice's
    stray, and its hull exists only once that stray is placed: it was filled
    (10,000 dbu^2 per level). Read as GDS holds it, merged, as holes and cut
    by a notch, it answers KLayout 0.30.9's geometry exactly; ``deep`` places
    the drawing upright, mirrored and turned.
    """
    drawn = NESTED_RINGS if rings == "nested" else DEEPER_RINGS
    path = str(tmp_path / "nested.gds")
    layout = kdb.Layout()
    layout.dbu = 0.001
    a_index, b_index = layout.layer(*A), layout.layer(*B)
    top = layout.create_cell("TOP")
    holder = layout.create_cell("SHAPE") if deep else top
    for ring in drawn:  # loop-ok: fixture
        holder.shapes(a_index).insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, False, 0, 0)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, True, 0, -30000)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(1, False, 60000, 0)))
    top.shapes(b_index).insert(kdb.Box(-10, 40, 10, 60))
    layout.write(path)
    again = kdb.Layout()
    again.read(path)
    t = again.top_cell()
    a_kl, b_kl = kdb.Region(), kdb.Region()
    a_kl.insert(t.begin_shapes_rec(again.layer(*A)))  # copied now: the layout dies here
    b_kl.insert(t.begin_shapes_rec(again.layer(*B)))
    ours = davinci.Layout(path)
    a, b = ours.read_layer(*A), ours.read_layer(*B)
    for name, (mine, theirs) in COMMANDS.items():  # loop-ok: four commands
        want = theirs(a_kl, b_kl).merged()
        have = _as_klayout(mine(a, b))
        assert not want.is_empty(), name
        assert (have ^ want).is_empty(), (name, have.area(), want.area())


@pytest.mark.parametrize("rings", ["nested", "deeper"])
def test_the_nested_misfiled_holes_are_all_placed(rings):
    """Our exact merge places one misfiled hole per level, none dropped.

    The negative control on one build: with placement switched off every
    level's hole is filled.
    """
    from davinci import _kernel

    drawn = NESTED_RINGS if rings == "nested" else DEEPER_RINGS
    want = kdb.Region()
    for ring in drawn:  # loop-ok: test oracle
        want.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    placed, dropped = _kernel._stray_hole_counts()
    assert _flat_region(drawn).area() == want.merged().area()
    now = _kernel._stray_hole_counts()
    assert (now[0] - placed, now[1] - dropped) == (len(drawn), 0)
    old = _kernel._set_stray_hole_placement(False)
    try:
        assert _flat_region(drawn).area() > want.merged().area()
    finally:
        _kernel._set_stray_hole_placement(old)


def _flat_region(rings, key=1 << 16):
    """Our exact merge of ``rings``, each its own polygon."""
    from davinci import _kernel

    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(key, x, y, sizes, merge=True)


def test_the_misfiled_hole_is_placed_and_was_dropped():
    """The ring's union files a hole as a root: placed now, dropped before.

    The negative control on one build: with placement switched off the
    union's reading drops the root, as it did, and the hole is filled.
    """
    from davinci import _kernel

    placed, dropped = _kernel._stray_hole_counts()
    assert _flat_region([LATTICE_RING]).area() == 90000
    now = _kernel._stray_hole_counts()
    assert now[0] > placed and now[1] == dropped
    old = _kernel._set_stray_hole_placement(False)
    try:
        assert old is True
        assert _flat_region([LATTICE_RING]).area() == 100000
    finally:
        _kernel._set_stray_hole_placement(True)


@pytest.mark.parametrize("offered", [True, False], ids=["placed", "dropped"])
def test_a_boolean_places_the_misfiled_hole(offered):
    """The exact ``a - b`` of the merged lattice and a notch keeps every hole.

    The lattice's squares merged (exactly: one polygon, four holes), minus a
    notch off its left square and a thin bar across its bottom-left: the
    boolean's union files one hole as a root of its tree. Placed, the
    answer is KLayout 0.30.9's; dropped (the negative control on one build:
    the reading before placement existed), that hole is filled, 10,000
    dbu^2 more.
    """
    from davinci import _kernel

    old = _kernel._set_stray_hole_placement(offered)
    try:
        filled = _difference_of_the_lattice_and_notch()
    finally:
        _kernel._set_stray_hole_placement(old)
    assert filled == (0 if offered else 10000)


def _difference_of_the_lattice_and_notch():
    """The area our exact ``a - b`` covers beyond KLayout 0.30.9's, both views."""
    from davinci import _kernel

    lattice = [_box(100 * (i + j), 100 * (i - j), 100 * (i + j) + 100, 100 * (i - j) + 100)
               for i in range(3) for j in range(3)]  # loop-ok: fixture
    rings = [r[::-1] for r in lattice]  # the product's outers run clockwise
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    merged = _kernel.Region.from_spans(1 << 16, x, y, sizes, clockwise=True)
    partners = [_box(-10, 140, 10, 160), [(-20, 30), (600, 30), (600, 32), (-20, 32)]]
    partner = _flat_region(partners, 2 << 16)
    pieces, view = merged.boolean_split(partner, "not")
    answer = view if view is not None else pieces
    a_kl, b_kl = kdb.Region(), kdb.Region()
    for ring in lattice:  # loop-ok: test oracle
        a_kl.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    for ring in partners:  # loop-ok: test oracle
        b_kl.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    want = a_kl - b_kl
    assert merged.area() == 90000, "the lattice's own merge is exact"
    return answer.area() - want.area()
