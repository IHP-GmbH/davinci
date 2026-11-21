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
"""A ``join`` keeps a hole whose corners touch other holes.

The C++ route holds a join's rows unmerged and merges them when a command
first reads them -- the whole layer, or for a two-layer check only the rows
its partner reaches. The rows of a layer a command produced were once
taken as its exported rings, where each polygon's holes are stitched into
its hull, and merged again from those rings. A diagonal lattice of squares
kissing at their corners merges to one polygon with four holes, each
touching two others at a corner; merged again from its stitched ring, one
hole came back filled (100,000 dbu^2 where KLayout 0.30.9 answers 90,000),
and every command reading the join -- the merged view, a boolean, a
separation against a partner inside that hole, ``space``, ``notch``,
``holes`` -- answered the filled polygon.

Held here, on the session's route, against KLayout 0.30.9 exactly (the XOR
of the two answers is empty): such a lattice, a block whose hole touches
its hull at a vertex and a frame with two holes kissing at a vertex, all
produced by a boolean and joined to a read layer; and, on the C++ route,
that the two-layer check merged only the rows its partner reaches (the
join's merged view is never built). And a difference whose partner frames
such a lattice, taken by reach on the C++ route (the far rows as they
stand, then the pieces of the reached ones): its rows and holes are
KLayout's, flat and deep -- its merged view takes each piece's hull and
holes as rings of their own, never a stitched ring merged again.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

A, B, P, S = (1, 0), (2, 0), (3, 0), (39, 0)

# the holes the partners sit in, 20 dbu off every hole edge: all four of
# the lattice's, the block's and both of the frame's
PARTNER_CELLS = ((100, 0), (300, 0), (200, 100), (200, -100), (2100, 100),
                 (4100, 100), (4200, 200))


def _kissing_layout(path):
    """Write the scene: three shapes whose holes touch at a vertex.

    Parameters
    ----------
    path : str
        Where the GDS goes.

    Notes
    -----
    Layer A: a 3 x 3 diagonal lattice of 100 dbu squares kissing at their
    corners (merged: one polygon, four holes, each touching two others at
    a corner); a 3 x 3 block of squares without its centre and its
    top-right square (the hole touches the hull at a vertex); a frame drawn
    with two holes that touch at a vertex; 200 small rows far away, so a
    two-layer check's partner reaches few of the join's rows. Layer B: two
    boxes apart from A. Layer P: one partner box inside each hole. Layer S:
    a box apart from everything, subtracted so that A is a product.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    a, b, p, s = (layout.layer(*key) for key in (A, B, P, S))  # loop-ok: four
    for i in range(3):  # loop-ok: fixture
        for j in range(3):  # loop-ok: fixture
            x, y = 100 * (i + j), 100 * (i - j)
            top.shapes(a).insert(kdb.Box(x, y, x + 100, y + 100))
            if (i, j) not in ((1, 1), (2, 2)):
                top.shapes(a).insert(kdb.Box(2000 + 100 * i, 100 * j,
                                             2100 + 100 * i, 100 + 100 * j))
    frame = kdb.Polygon(kdb.Box(4000, 0, 4400, 400))
    frame.insert_hole(kdb.Box(4100, 100, 4200, 200))
    frame.insert_hole(kdb.Box(4200, 200, 4300, 300))
    top.shapes(a).insert(frame)
    for k in range(200):  # loop-ok: fixture
        top.shapes(a).insert(kdb.Box(20000 + 200 * k, 0, 20050 + 200 * k, 50))
    top.shapes(b).insert(kdb.Box(-600, -600, -500, -500))
    top.shapes(b).insert(kdb.Box(6000, 0, 6100, 100))
    for x0, y0 in PARTNER_CELLS:  # loop-ok: fixture
        top.shapes(p).insert(kdb.Box(x0 + 20, y0 + 20, x0 + 80, y0 + 80))
    top.shapes(s).insert(kdb.Box(-90000, -90000, -80000, 90000))
    layout.write(path)


@pytest.fixture(name="kissing_gds", scope="module")
def fixture_kissing_gds(tmp_path_factory):
    """The scene's GDS path."""
    path = str(tmp_path_factory.mktemp("kissing") / "kissing.gds")
    _kissing_layout(path)
    return path


# (ours over the four read layers, KLayout's over the four flat regions);
# ours in microns, KLayout's in dbu. A join's rows are its operands' rows,
# which any reader merges right: every command here reads the join's
# MERGED VIEW (a boolean, a check, holes).
COMMANDS = {
    "join_or": (lambda a, b, p, s: (a - s).join(b) | p,
                lambda a, b, p, s: ((a - s) + b) | p),
    "join_reversed": (lambda a, b, p, s: b.join(a - s) - p,
                      lambda a, b, p, s: (b + (a - s)) - p),
    "join_not": (lambda a, b, p, s: (a - s).join(b) - s,
                 lambda a, b, p, s: ((a - s) + b) - s),
    "separation": (lambda a, b, p, s: (a - s).join(b).separation(p, 0.03).polygons(),
                   lambda a, b, p, s: ((a - s) + b).separation_check(p, 30).polygons()),
    "separation_reversed": (lambda a, b, p, s: p.separation((a - s).join(b), 0.03).polygons(),
                            lambda a, b, p, s: p.separation_check((a - s) + b, 30).polygons()),
    "space": (lambda a, b, p, s: (a - s).join(b).space(0.15).polygons(),
              lambda a, b, p, s: ((a - s) + b).space_check(150).polygons()),
    "notch": (lambda a, b, p, s: (a - s).join(b).notch(0.15).polygons(),
              lambda a, b, p, s: ((a - s) + b).notch_check(150).polygons()),
    "holes": (lambda a, b, p, s: (a - s).join(b).holes(),
              lambda a, b, p, s: ((a - s) + b).holes()),
}


def _read(path):
    """The four layers of the scene, read on the session's route."""
    layout = davinci.Layout(path)
    return [layout.read_layer(*key) for key in (A, B, P, S)]  # loop-ok: four


def _klayout(path, command):
    """KLayout 0.30.9's answer to one command, merged."""
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = [kdb.Region(top.begin_shapes_rec(layout.layer(*key)))  # loop-ok: four
               for key in (A, B, P, S)]
    return COMMANDS[command][1](*regions).merged()


def _as_klayout(layer):
    """Our polygon answer as a merged KLayout region, read through its rows."""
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


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_the_answer_is_klayouts(kissing_gds, command):
    """Every command over the join answers KLayout 0.30.9's geometry exactly."""
    want = _klayout(kissing_gds, command)
    have = _as_klayout(COMMANDS[command][0](*_read(kissing_gds)))
    assert not want.is_empty()
    assert (have ^ want).is_empty(), (have.area(), want.area())


# The lattice's merged polygon as ONE stitched ring -- its holes run in
# through the corners they touch -- as the export writes it, and as a GDS
# polygon with these holes must be drawn (GDS has no holes).
LATTICE_RING = [
    (500, 100), (500, 0), (400, 0), (400, -100), (300, -100), (300, -200),
    (200, -200), (200, -100), (300, -100), (300, 0), (400, 0), (400, 100),
    (300, 100), (300, 0), (200, 0), (200, -100), (100, -100), (100, 0),
    (200, 0), (200, 100), (300, 100), (300, 200), (200, 200), (200, 100),
    (100, 100), (100, 0), (0, 0), (0, 100), (100, 100), (100, 200),
    (200, 200), (200, 300), (300, 300), (300, 200), (400, 200), (400, 100)]


def test_the_exact_merge_of_a_stitched_ring_keeps_its_holes():
    """The exact merge of the stitched lattice ring covers what KLayout's does.

    Notes
    -----
    Clipper2 answers this ring's union with the hole (200,100)-(300,200) as
    a ROOT of its tree, not nested under the hull it lies in; the tree's
    reading dropped every root of negative area as an inside-out sliver, so
    the hole came back filled (100,000 dbu^2). Such a root is now a hole of
    the material covering it. The route no longer merges a polygon it holds
    from its stitched ring (the tests above), but a drawn polygon of this
    shape reaches the same merge when it is read.
    """
    import numpy as np

    from davinci import _kernel

    x = np.array([p[0] for p in LATTICE_RING], dtype=np.int64)
    y = np.array([p[1] for p in LATTICE_RING], dtype=np.int64)
    sizes = np.array([len(LATTICE_RING)], dtype=np.int64)
    want = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in LATTICE_RING],
                                        True)).merged().area()
    assert want == 90000
    merged = _kernel.Region.from_rings(1 << 16, x, y, sizes, merge=True)
    assert merged.area() == want


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _split_rows():
    """The rows of a difference taken by reach: kissing squares, and 200 far rows.

    A 3 x 3 diagonal lattice of squares kissing at their corners, a 3 x 3
    block of squares without its centre and its top-right square, each
    square a row of its own, and 200 small rows far away (the rows a partner
    never reaches).
    """
    cells = [(i, j) for i in range(3) for j in range(3)]  # loop-ok: fixture
    lattice = [_rect(100 * (i + j), 100 * (i - j), 100 * (i + j) + 100, 100 * (i - j) + 100)
               for i, j in cells]  # loop-ok: fixture
    block = [_rect(2000 + 100 * i, 100 * j, 2100 + 100 * i, 100 + 100 * j)
             for i, j in cells if (i, j) not in ((1, 1), (2, 2))]  # loop-ok: fixture
    far = [_rect(20000 + 200 * k, 0, 20050 + 200 * k, 50) for k in range(200)]  # loop-ok: fixture
    return lattice + block + far


def _split_partners(variant):
    """The partners of the difference, as KLayout polygons.

    ``frame``: a frame around the lattice and one around the block, whose
    boxes reach every square but whose geometry cuts none -- the reached
    rows merge to the lattice's polygon and come out as that piece.
    ``notch``: a notch off the lattice's left square and a thin bar across
    the lattice's bottom-left.
    """
    if variant == "frame":
        frames = []
        for outer, inner in (((-100, -300, 600, 400), (-50, -250, 550, 350)),  # loop-ok: two
                             ((1900, -100, 2400, 400), (1950, -50, 2350, 350))):
            polygon = kdb.Polygon(kdb.Box(*outer))
            polygon.insert_hole(kdb.Box(*inner))
            frames.append(polygon)
        return frames
    return [kdb.Polygon(kdb.Box(-10, 140, 10, 160)),
            kdb.Polygon([kdb.Point(-20, 30), kdb.Point(600, 30), kdb.Point(600, 32), kdb.Point(-20, 32)])]


def _write_split_scene(path, variant, deep):
    """Write ``_split_rows`` on A and ``_split_partners(variant)`` on B.

    With ``deep`` the rows lie in a cell placed upright, mirrored and
    turned. Returns A and B as KLayout reads them, flat.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    a, b = layout.layer(*A), layout.layer(*B)
    top = layout.create_cell("TOP")
    holder = layout.create_cell("ROWS") if deep else top
    for ring in _split_rows():  # loop-ok: fixture
        holder.shapes(a).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, False, 0, 0)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, True, 0, -300)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(1, False, 40000, 0)))
    for polygon in _split_partners(variant):  # loop-ok: fixture
        top.shapes(b).insert(polygon)
    layout.write(path)
    a_kl, b_kl = kdb.Region(), kdb.Region()
    a_kl.insert(top.begin_shapes_rec(a))  # copied now: the layout dies with this call
    b_kl.insert(top.begin_shapes_rec(b))
    return a_kl, b_kl


@pytest.mark.parametrize("deep", [False, True])
def test_a_difference_taken_by_reach_keeps_its_kissing_holes(tmp_path, monkeypatch, deep):
    """``a - b`` whose partner reaches the lattice answers KLayout 0.30.9's polygons.

    On the C++ route the difference is taken by reach: the far rows as they
    stand, then the pieces of the reached rows, one of them the lattice's
    polygon with its four kissing holes; its merged view -- every reader of
    the answer reads it -- once filled one hole (10,000 dbu^2) when the
    pieces were stitched into keyholes and merged again.
    """
    from davinci import _cppcmds

    path = str(tmp_path / "frame.gds")
    a_kl, b_kl = _write_split_scene(path, "frame", deep)
    want = a_kl - b_kl
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
    before = settings.mode
    settings.mode = "deep"
    try:
        layout = davinci.Layout(path)
        answer = layout.read_layer(*A) - layout.read_layer(*B)
        assert object.__getattribute__(answer, "_split"), "the difference was taken by reach"
        have, holes = _as_klayout(answer), _as_klayout(answer.holes())
    finally:
        settings.mode = before
    assert want.holes().area() >= 4 * 10000, "the lattice's four holes, at least"
    assert (have ^ want).is_empty(), (have.area(), want.area())
    assert (holes ^ want.holes()).is_empty(), (holes.area(), want.holes().area())


def test_the_whole_merges_difference_keeps_a_kissing_hole():
    """The exact ``a - b`` of the merged lattice and a notch keeps every hole.

    Notes
    -----
    The lattice's squares merged (exactly: one polygon, four holes), minus
    a notch off its left square and a thin bar across its bottom-left: the
    boolean's union files one hole as a root of its tree, which was read
    as an inside-out sliver and dropped (one hole filled, 10,000 dbu^2),
    where the difference taken by reach answered it right (its reached rows
    are cut square by square). The same root as the stitched ring's merge
    above.
    """
    import numpy as np

    from davinci import _kernel

    lattice = _split_rows()[:9]
    rings = [r[::-1] for r in lattice]  # the product's outers run clockwise
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    merged = _kernel.Region.from_spans(1 << 16, x, y, sizes, clockwise=True)
    partner_rings = [[(p.x, p.y) for p in polygon.each_point_hull()][::-1]  # loop-ok: two
                     for polygon in _split_partners("notch")]
    partner = _kernel.Region.from_rings(
        2 << 16, np.array([p[0] for r in partner_rings for p in r], dtype=np.int64),
        np.array([p[1] for r in partner_rings for p in r], dtype=np.int64),
        np.array([len(r) for r in partner_rings], dtype=np.int64), merge=True)
    pieces, view = merged.boolean_split(partner, "not")
    answer = view if view is not None else pieces
    a_kl = kdb.Region()
    for ring in lattice:  # loop-ok: test oracle
        a_kl.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    b_kl = kdb.Region()
    for polygon in _split_partners("notch"):  # loop-ok: test oracle
        b_kl.insert(polygon)
    want = a_kl - b_kl
    assert merged.area() == 90000, "the lattice's own merge is exact"
    assert answer.area() == want.area(), (answer.area(), want.area())


def test_the_check_merges_only_the_reached_rows(kissing_gds):
    """On the C++ route the separation merges the rows near its partners."""
    try:
        fallbacks = sum(cpproute.route_counts()["fallback"].values())
        a, b, p, s = _read(kissing_gds)
        joined = (a - s).join(b)
        have = _as_klayout(joined.separation(p, 0.03).polygons())
        assert sum(cpproute.route_counts()["fallback"].values()) == fallbacks
        # the partial merge answered: the join's merged view was never built
        assert object.__getattribute__(joined, "_mhandle") is False
    finally:
        pass
    want = _klayout(kissing_gds, "separation")
    assert (have ^ want).is_empty(), (have.area(), want.area())
