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
"""The hierarchical read merge against the flat merge, as sets of canonical rings.

The flat merge (the placement tree's projection of every stored ring, one
span merge) is the reference. The hierarchical merge (``davinci._cpphmerge``)
merges per cell, marks the merged polygons that touch another placed
instance, and its flat view places the unmarked ones and merges the marked
ones once. The two must be the same polygons -- compared as multisets of
canonical rings (``_ringoracle``), so a difference names a ring class, not a
count.

The fixtures are the cases the search must not miss: abutting array members
and abutting single placements (one constellation repeated); quarter turns
and mirrors meeting along an edge, at a corner and along a sloped edge; a
piece that touches in ONE placement only (it leaves its cell in every
placement); a cluster whose pieces meet across three levels; a hole filled
exactly by another instance, and a piece inside a hole touching nothing; a
piece covered by another instance's polygon without any edge contact, and
two overlapping pieces inside an untouched plate; identical placements.

The instrument is checked to FAIL: the same view with every polygon kept
resident (a merge that skipped the search) must differ on every fixture
that has a touch, and one ring dropped from an answer must be seen.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cppcmds, _cpphmerge
from davinci._kernel import Region
from davinci.settings import settings

from _ringoracle import canonical_polygon_hashes, compare_hashes

pytestmark = pytest.mark.host

LAYER = (1, 0)
KEY = (LAYER[0] << 16) | LAYER[1]


@pytest.fixture(autouse=True)
def _cpp_route():
    """The C++ route on a CPU run.

    Yields
    ------
    None
        Nothing; the session's route and device afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


# ---------------------------------------------------------------- fixtures

def _arrays(layout, top, cell, kdb):
    """Abutting array members, spaced ones, overlapping ones, abutting single placements."""
    bar = cell("BAR")
    bar.shapes(layout.layer(*LAYER)).insert(kdb.Box(0, 0, 100, 1000))
    t = kdb.Trans
    top.insert(kdb.CellInstArray(bar.cell_index(), t(0, 0), kdb.Vector(100, 0), kdb.Vector(0, 2000), 5, 1))
    top.insert(kdb.CellInstArray(bar.cell_index(), t(0, 5000), kdb.Vector(150, 0), kdb.Vector(0, 2000), 4, 1))
    top.insert(kdb.CellInstArray(bar.cell_index(), t(5000, 0), kdb.Vector(50, 0), kdb.Vector(0, 600), 2, 3))
    for k in range(4):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(bar.cell_index(), t(10000 + 100 * k, 0)))


def _turns(layout, top, cell, kdb):
    """Quarter turns and mirrors meeting along an edge, at a corner, along a sloped edge."""
    lay = layout.layer(*LAYER)
    tee = cell("T")
    tee.shapes(lay).insert(kdb.Box(0, 0, 200, 100))
    tee.shapes(lay).insert(kdb.Box(1000, 1000, 1100, 1100))
    t = kdb.Trans
    for trans in (t(0, 0), t(t.R90, 300, 0), t(t.M0, 0, 0),  # loop-ok: fixture
                  t(t.M45, 5000, 0), t(t.R270, 5100, 0)):
        top.insert(kdb.CellInstArray(tee.cell_index(), trans))
    tri = cell("TRI")
    tri.shapes(lay).insert(kdb.Polygon([kdb.Point(0, 0), kdb.Point(200, 0), kdb.Point(0, 200)]))
    top.insert(kdb.CellInstArray(tri.cell_index(), t(10000, 0)))
    top.insert(kdb.CellInstArray(tri.cell_index(), t(t.R180, 10200, 200)))


def _one_placement(layout, top, cell, kdb):
    """A piece touching the top's own polygon in one of its two placements."""
    pad = cell("P")
    pad.shapes(layout.layer(*LAYER)).insert(kdb.Box(0, 0, 100, 100))
    top.insert(kdb.CellInstArray(pad.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(pad.cell_index(), kdb.Trans(1000, 0)))
    top.shapes(layout.layer(*LAYER)).insert(kdb.Box(100, 0, 200, 50))


def _three_levels(layout, top, cell, kdb):
    """Leaves of two placements of a middle cell meeting, and a top polygon touching both by corners."""
    leaf = cell("LEAF")
    leaf.shapes(layout.layer(*LAYER)).insert(kdb.Box(0, 0, 100, 100))
    mid = cell("MID")
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(0, 0)))
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(300, 0)))
    top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(400, 0)))
    top.shapes(layout.layer(*LAYER)).insert(kdb.Box(100, 100, 300, 120))


def _holes(layout, top, cell, kdb):
    """A hole filled exactly, a piece inside a hole touching nothing, a piece across a hole's edge."""
    lay = layout.layer(*LAYER)
    frame = cell("FRAME")
    poly = kdb.Polygon(kdb.Box(0, 0, 300, 300))
    poly.insert_hole(kdb.Box(100, 100, 200, 200))
    frame.shapes(lay).insert(poly)
    plug = cell("PLUG")
    plug.shapes(lay).insert(kdb.Box(100, 100, 200, 200))
    small = cell("SMALL")
    small.shapes(lay).insert(kdb.Box(120, 120, 180, 180))
    t = kdb.Trans
    top.insert(kdb.CellInstArray(frame.cell_index(), t(0, 0)))
    top.insert(kdb.CellInstArray(plug.cell_index(), t(0, 0)))
    top.insert(kdb.CellInstArray(frame.cell_index(), t(1000, 0)))
    top.insert(kdb.CellInstArray(small.cell_index(), t(1000, 0)))
    top.insert(kdb.CellInstArray(frame.cell_index(), t(2000, 0)))
    top.insert(kdb.CellInstArray(plug.cell_index(), t(2050, 0)))


def _covered(layout, top, cell, kdb):
    """A piece inside another instance's plate; two overlapping pieces inside an untouched plate."""
    lay = layout.layer(*LAYER)
    plate = cell("PLATE")
    plate.shapes(lay).insert(kdb.Box(0, 0, 1000, 1000))
    dot = cell("DOT")
    dot.shapes(lay).insert(kdb.Box(400, 400, 500, 500))
    t = kdb.Trans
    top.insert(kdb.CellInstArray(plate.cell_index(), t(0, 0)))
    top.insert(kdb.CellInstArray(dot.cell_index(), t(0, 0)))
    top.insert(kdb.CellInstArray(plate.cell_index(), t(2000, 0)))
    top.insert(kdb.CellInstArray(dot.cell_index(), t(2000, 0)))
    top.insert(kdb.CellInstArray(dot.cell_index(), t(2050, 0)))
    top.insert(kdb.CellInstArray(dot.cell_index(), t(5000, 0)))


def _copies(layout, top, cell, kdb):
    """One cell placed twice on the same spot, and once apart."""
    sq = cell("SQ")
    sq.shapes(layout.layer(*LAYER)).insert(kdb.Box(0, 0, 100, 100))
    sq.shapes(layout.layer(*LAYER)).insert(kdb.Box(300, 0, 400, 100))
    for x in (0, 0, 1000):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(sq.cell_index(), kdb.Trans(x, 0)))


def _ring_around_block(layout, top, cell, kdb):
    """A ring whose hole holds a block of 16,900 placed dots: it touches the border dots only.

    The block is large enough that its constellation with the ring is not
    listed under the common box but probed from the ring's side, classified by
    the ring's edges; a plate of the top covers some dots (a subtree wholly
    inside a polygon), and a polygon in the hole between dots touches nothing.
    """
    lay = layout.layer(*LAYER)
    dot = cell("DOT")
    dot.shapes(lay).insert(kdb.Box(0, 0, 50, 50))
    block = cell("BLOCK")
    block.insert(kdb.CellInstArray(dot.cell_index(), kdb.Trans(0, 0), kdb.Vector(100, 0), kdb.Vector(0, 100),
                                   130, 130))
    ring = cell("RING")
    poly = kdb.Polygon(kdb.Box(-200, -200, 13200, 13200))
    poly.insert_hole(kdb.Box(0, 0, 12950, 12950))
    ring.shapes(lay).insert(poly)
    top.insert(kdb.CellInstArray(block.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(ring.cell_index(), kdb.Trans(0, 0)))
    top.shapes(lay).insert(kdb.Box(4990, 4990, 6010, 6010))
    top.shapes(lay).insert(kdb.Box(60, 60, 90, 90))


def _rows(layout, top, cell, kdb):
    """Two abutting bars in a row cell, the row placed three times apart: the bars meet in ROW only."""
    bar = cell("BAR")
    bar.shapes(layout.layer(*LAYER)).insert(kdb.Box(0, 0, 100, 1000))
    row = cell("ROW")
    row.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(0, 0)))
    row.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(100, 0)))
    for x in (0, 1000, 2000):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(row.cell_index(), kdb.Trans(x, 0)))


def _rows_touching(layout, top, cell, kdb):
    """As ``_rows``, and a fourth row abutting the first: the two rows' clusters meet in the top."""
    _rows(layout, top, cell, kdb)
    top.insert(kdb.CellInstArray(layout.cell("ROW").cell_index(), kdb.Trans(200, 0)))


def _covered_cells(layout, top, cell, kdb):
    """A block of two-level cells partly under a plate of the top: covered subtrees, placed elsewhere too."""
    lay = layout.layer(*LAYER)
    dot = cell("DOT")
    dot.shapes(lay).insert(kdb.Box(0, 0, 50, 50))
    dot.shapes(lay).insert(kdb.Box(100, 0, 150, 50))
    pair = cell("PAIR")
    pair.insert(kdb.CellInstArray(dot.cell_index(), kdb.Trans(0, 0), kdb.Vector(0, 25), kdb.Vector(0, 0), 10, 1))
    pair.shapes(lay).insert(kdb.Box(0, 300, 150, 320))
    block = cell("BLOCK")
    block.insert(kdb.CellInstArray(pair.cell_index(), kdb.Trans(0, 0), kdb.Vector(400, 0), kdb.Vector(0, 500),
                                   90, 90))
    top.insert(kdb.CellInstArray(block.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(pair.cell_index(), kdb.Trans(-1000, 0)))
    top.shapes(lay).insert(kdb.Box(3990, 4990, 9010, 9010))


def _both_large(layout, top, cell, kdb):
    """A block of 16,900 dots overlapped by a block of 16,900 bars, half of them on a dot: two large subtrees."""
    lay = layout.layer(*LAYER)
    dot = cell("DOT")
    dot.shapes(lay).insert(kdb.Box(0, 0, 40, 40))
    bar = cell("BAR")
    bar.shapes(lay).insert(kdb.Box(0, 0, 20, 90))
    fill = cell("FILL")
    fill.insert(kdb.CellInstArray(dot.cell_index(), kdb.Trans(0, 0), kdb.Vector(100, 0), kdb.Vector(0, 100),
                                  130, 130))
    logic = cell("LOGIC")
    logic.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(0, 0), kdb.Vector(200, 0), kdb.Vector(0, 100),
                                   130, 130))
    top.insert(kdb.CellInstArray(fill.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(logic.cell_index(), kdb.Trans(30, 0)))


def _framed_diamond(layout, top, cell, kdb, one_cell=False):
    """A diamond kissing a square hole at its four corners: two instances, or (``one_cell``) rows of one cell."""
    lay = layout.layer(*LAYER)
    frame = kdb.Polygon(kdb.Box(0, 0, 1000, 1000))
    frame.insert_hole(kdb.Box(200, 200, 800, 800))
    diamond = kdb.Polygon([kdb.Point(500, 200), kdb.Point(800, 500), kdb.Point(500, 800), kdb.Point(200, 500)])
    if one_cell:
        both = cell("BOTH")
        both.shapes(lay).insert(frame)
        both.shapes(lay).insert(diamond)
        top.insert(kdb.CellInstArray(both.cell_index(), kdb.Trans(0, 0)))
        top.insert(kdb.CellInstArray(both.cell_index(), kdb.Trans(5000, 0)))
        return
    held = cell("FRAME")
    held.shapes(lay).insert(frame)
    dia = cell("DIA")
    dia.shapes(lay).insert(diamond)
    top.insert(kdb.CellInstArray(held.cell_index(), kdb.Trans(0, 0)))
    top.insert(kdb.CellInstArray(dia.cell_index(), kdb.Trans(0, 0)))


def _random_hierarchy(seed):
    """A builder of a random hierarchy: four leaf cells of boxes, right triangles and holed boxes, two middle
    cells placing them (arrays with skewed lattices among them), top placements in all eight orientations and
    a few top boxes. Cells left unplaced are pruned."""
    import random

    def build(layout, top, cell, kdb):
        rnd = random.Random(seed)
        lay = layout.layer(*LAYER)
        t = kdb.Trans
        turns = (t.R0, t.R90, t.R180, t.R270, t.M0, t.M45, t.M90, t.M135)
        leaves = []
        for k in range(4):  # loop-ok: fixture
            leaf = cell(f"L{k}")
            for _ in range(rnd.randint(1, 4)):  # loop-ok: fixture
                x, y = rnd.randrange(0, 200, 10), rnd.randrange(0, 200, 10)
                w, h = rnd.randrange(10, 150, 10), rnd.randrange(10, 150, 10)
                kind = rnd.random()
                if kind < 0.6:
                    leaf.shapes(lay).insert(kdb.Box(x, y, x + w, y + h))
                elif kind < 0.8:
                    leaf.shapes(lay).insert(kdb.Polygon([kdb.Point(x, y), kdb.Point(x + w, y), kdb.Point(x, y + h)]))
                else:
                    holed = kdb.Polygon(kdb.Box(x, y, x + w + 40, y + h + 40))
                    holed.insert_hole(kdb.Box(x + 20, y + 20, x + w + 20, y + h + 20))
                    leaf.shapes(lay).insert(holed)
            leaves.append(leaf)
        mids = []
        for k in range(2):  # loop-ok: fixture
            mid = cell(f"M{k}")
            for _ in range(rnd.randint(2, 5)):  # loop-ok: fixture
                child = rnd.choice(leaves)
                trans = t(rnd.choice(turns), rnd.randrange(-100, 400, 10), rnd.randrange(-100, 400, 10))
                if rnd.random() < 0.4:
                    mid.insert(kdb.CellInstArray(child.cell_index(), trans, kdb.Vector(rnd.randrange(50, 260, 10), 0),
                                                 kdb.Vector(rnd.randrange(-40, 40, 10), rnd.randrange(50, 260, 10)),
                                                 rnd.randint(1, 4), rnd.randint(1, 4)))
                else:
                    mid.insert(kdb.CellInstArray(child.cell_index(), trans))
            if rnd.random() < 0.5:
                x, y = rnd.randrange(0, 400, 10), rnd.randrange(0, 400, 10)
                mid.shapes(lay).insert(kdb.Box(x, y, x + rnd.randrange(10, 300, 10), y + 20))
            mids.append(mid)
        for _ in range(rnd.randint(3, 8)):  # loop-ok: fixture
            child = rnd.choice(mids + leaves[:1])
            trans = t(rnd.choice(turns), rnd.randrange(0, 1200, 10), rnd.randrange(0, 1200, 10))
            if rnd.random() < 0.3:
                top.insert(kdb.CellInstArray(child.cell_index(), trans, kdb.Vector(rnd.randrange(100, 600, 10), 0),
                                             kdb.Vector(0, rnd.randrange(100, 600, 10)), rnd.randint(1, 3),
                                             rnd.randint(1, 3)))
            else:
                top.insert(kdb.CellInstArray(child.cell_index(), trans))
        for _ in range(rnd.randint(0, 3)):  # loop-ok: fixture
            x, y = rnd.randrange(0, 1500, 10), rnd.randrange(0, 1500, 10)
            top.shapes(lay).insert(kdb.Box(x, y, x + rnd.randrange(10, 400, 10), y + rnd.randrange(10, 400, 10)))
        for unplaced in list(layout.top_cells()):  # loop-ok: fixture
            if unplaced.cell_index() != top.cell_index():
                layout.prune_cell(unplaced.cell_index(), -1)

    return build


FIXTURES = {"arrays": _arrays, "turns": _turns, "one_placement": _one_placement,
            "three_levels": _three_levels, "holes": _holes, "covered": _covered,
            "copies": _copies, "ring_around_block": _ring_around_block, "rows": _rows,
            "rows_touching": _rows_touching, "covered_cells": _covered_cells, "both_large": _both_large,
            "framed_diamond": _framed_diamond, "random_hole_form": _random_hierarchy(241)}


def _write(path, build):
    """Write one fixture layout (dbu 1 nm, one top cell)."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    build(layout, top, layout.create_cell, kdb)
    layout.write(str(path))


def _read(path):
    """The fixture's polygon layer, as the route holds it."""
    layout = davinci.Layout(str(path))
    return object.__getattribute__(layout.read_layer(*LAYER), "_source")


def _flat_hashes(read):
    """The flat merge's canonical rings: the route's read merge as it ships."""
    x, y, sizes, clockwise, _apart = _cppcmds._flat_rows(read, own_frame=True)
    region = Region.from_spans(KEY, x, y, sizes, clockwise=clockwise)
    return canonical_polygon_hashes(*region.hull_and_hole_rings())


def _hier(read):
    """The hierarchical merge of the fixture's layer."""
    merge = _cpphmerge.hier_merge(read, KEY, threads=2)
    assert merge is not None
    return merge


# ---------------------------------------------------------------- tests

@pytest.mark.parametrize("mode", ["clusters", "top_pool"])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_flat_view_equals_flat_merge(tmp_path, name, mode):
    """Every fixture, both views: the hierarchical answer's flat view is the flat merge, ring for ring."""
    path = tmp_path / f"{name}.gds"
    _write(path, FIXTURES[name])
    read = _read(path)
    flat = _flat_hashes(read)
    merge = _hier(read)
    ours = canonical_polygon_hashes(*_cpphmerge.flat_view(merge, mode))
    assert flat.size > 0
    assert compare_hashes(ours, flat) == (0, 0)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_instrument_fails_on_a_skipped_search(tmp_path, name):
    """Every fixture has a touch across instances: keeping every polygon resident must differ."""
    path = tmp_path / f"{name}.gds"
    _write(path, FIXTURES[name])
    read = _read(path)
    flat = _flat_hashes(read)
    merge = _hier(read)
    assert merge.stats()["marked_polygons"] > 0
    wrong = canonical_polygon_hashes(*_cpphmerge.flat_view(merge, "resident"))
    assert compare_hashes(wrong, flat) != (0, 0)


def test_unknown_view_is_refused(tmp_path):
    """A view mode that does not exist raises."""
    path = tmp_path / "rows.gds"
    _write(path, _rows)
    with pytest.raises(ValueError):
        _hier(_read(path)).flat_view("flat")


def test_clusters_resolve_where_they_meet(tmp_path):
    """Two bars abutting inside a row are unioned once, in the row, and stay there.

    The row is placed three times apart: its cluster is a root of ROW (one
    polygon held, none in the top). A fourth row abutting the first joins
    the two rows' clusters in the top: under the promotion rule ROW's
    cluster then leaves ROW in every placement -- the top unions the two
    touching images (4 placed bars) and holds the other two as images.
    """
    path = tmp_path / "rows.gds"
    _write(path, _rows)
    s = _hier(_read(path)).stats()
    assert (s["clusters_unioned"], s["hier_shapes"], s["top_shapes"], s["top_pooled"]) == (1, 1, 0, 0)
    assert s["placed_polygons"] == 6
    path = tmp_path / "rows_touching.gds"
    _write(path, _rows_touching)
    s = _hier(_read(path)).stats()
    assert (s["clusters_unioned"], s["hier_shapes"], s["top_shapes"], s["top_pooled"]) == (2, 3, 3, 4)


def test_two_large_subtrees_split_by_where_they_meet(tmp_path):
    """Two large overlapping blocks are refined by splitting the larger, not by listing a side."""
    path = tmp_path / "both_large.gds"
    _write(path, _both_large)
    s = _hier(_read(path)).stats()
    assert s["dual_descents"] >= 1
    assert s["largest_descent"] <= (1 << 14)


def test_covered_subtrees_are_resolved_without_a_listing(tmp_path):
    """Subtrees wholly inside the top's plate are taken whole, not listed polygon by polygon."""
    path = tmp_path / "covered_cells.gds"
    _write(path, _covered_cells)
    s = _hier(_read(path)).stats()
    assert s["content_cells"] >= 1


def test_instrument_sees_one_ring_dropped(tmp_path):
    """One polygon removed from an answer is reported on its side, and only there."""
    path = tmp_path / "arrays.gds"
    _write(path, _arrays)
    flat = _flat_hashes(_read(path))
    assert compare_hashes(flat[1:], flat) == (0, 1)
    assert compare_hashes(flat, flat[1:]) == (1, 0)


def _polygons(x, y, sizes):
    """A hull-and-hole ring stream as a list of ``[hull, [holes]]``, each ring an ``(xs, ys)`` pair."""
    out = []
    at = 0
    for n in np.asarray(sizes).tolist():  # loop-ok: test helper
        xs, ys = np.asarray(x[at:at + n]), np.asarray(y[at:at + n])
        at += n
        area2 = int(np.sum(xs.astype(object) * np.roll(ys, -1).astype(object)
                           - np.roll(xs, -1).astype(object) * ys.astype(object)))
        if area2 < 0:
            out.append([(xs, ys), []])
        else:
            out[-1][1].append((xs, ys))
    return out


def _stream(polygons):
    """``_polygons``' inverse: the ring stream, hull then holes, polygon after polygon."""
    rings = [r for hull, holes in polygons for r in [hull] + holes]
    return (np.concatenate([r[0] for r in rings]).astype(np.int64),
            np.concatenate([r[1] for r in rings]).astype(np.int64),
            np.array([len(r[0]) for r in rings], dtype=np.int64))


def test_instrument_sees_a_moved_hole(tmp_path):
    """A hole filed under another hull is a difference of polygons, though every ring is still there."""
    from _ringoracle import canonical_hashes

    path = tmp_path / "holes.gds"
    _write(path, _holes)
    x, y, sizes = _cpphmerge.flat_view(_hier(_read(path)), "clusters")
    polygons = _polygons(x, y, sizes)
    holed = next(k for k, p in enumerate(polygons) if p[1])
    other = next(k for k in range(len(polygons)) if k != holed)
    polygons[other][1].append(polygons[holed][1].pop())
    moved = _stream(polygons)
    assert compare_hashes(canonical_hashes(*moved), canonical_hashes(x, y, sizes)) == (0, 0)
    assert compare_hashes(canonical_polygon_hashes(*moved), canonical_polygon_hashes(x, y, sizes)) == (2, 2)


def _klayout_merged(path, deep):
    """KLayout's merge of the fixture's layer as a hull-and-hole ring stream (deep: in a deep shape store)."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(str(path))
    shapes = layout.top_cell().begin_shapes_rec(layout.layer(*LAYER))
    store = kdb.DeepShapeStore() if deep else None
    region = (kdb.Region(shapes, store) if deep else kdb.Region(shapes)).merged()
    if deep:
        region.flatten()
    out = []
    for p in region.each():  # loop-ok: test helper
        rings = [list(p.each_point_hull())] + [list(p.each_point_hole(k)) for k in range(p.holes())]
        rings = [(np.array([q.x for q in r]), np.array([q.y for q in r])) for r in rings]
        # turned to the stream's convention: the hull of negative area, its holes positive
        turned = []
        for k, (xs, ys) in enumerate(rings):  # loop-ok: test helper
            area2 = int(np.sum(xs.astype(object) * np.roll(ys, -1).astype(object)
                               - np.roll(xs, -1).astype(object) * ys.astype(object)))
            if (area2 < 0) != (k == 0):
                xs, ys = xs[::-1], ys[::-1]
            turned.append((xs, ys))
        out.append([turned[0], turned[1:]])
    return _stream(out)


@pytest.mark.parametrize("one_cell", [False, True])
def test_point_touch_has_one_form(tmp_path, one_cell):
    """The diamond kissing a square hole: one polygon with four triangular holes, however the rows are grouped.

    The flat merge answered the frame and an island for two instances and one
    hole running through the corners for one cell; both reads now answer
    KLayout's form, the same with the switch on or off.
    """
    path = tmp_path / "diamond.gds"
    _write(path, lambda layout, top, cell, kdb: _framed_diamond(layout, top, cell, kdb, one_cell))
    read = _read(path)
    flat = _flat_hashes(read)
    route = canonical_polygon_hashes(*_cpphmerge.merged_region(read, KEY).hull_and_hole_rings())
    assert compare_hashes(route, flat) == (0, 0)
    assert compare_hashes(flat, canonical_polygon_hashes(*_klayout_merged(path, deep=False))) == (0, 0)
    x, y, sizes, clockwise, _apart = _cppcmds._flat_rows(read, own_frame=True)
    polygons = _polygons(*Region.from_spans(KEY, x, y, sizes, clockwise=clockwise).hull_and_hole_rings())
    assert sorted(len(holes) for _hull, holes in polygons) == [4] * (2 if one_cell else 1)


def test_sloped_crossing_rounds_where_it_meets(tmp_path):
    """Sloped edges of two placements crossing off the grid: rounded in the cell where they meet.

    On this random hierarchy the hierarchical answer differs from the flat
    merge's only at such crossings, by 1 dbu (their difference is empty once
    opened by 1 dbu), and it is KLayout 0.30.9's deep merge polygon for
    polygon -- as the flat merge is KLayout's flat merge.
    """
    import klayout.db as kdb

    path = tmp_path / "random_crossing.gds"
    _write(path, _random_hierarchy(31))
    read = _read(path)
    flat_stream = _cppcmds._flat_rows(read, own_frame=True)
    flat_stream = Region.from_spans(KEY, *flat_stream[:3], clockwise=flat_stream[3]).hull_and_hole_rings()
    route_stream = _cpphmerge.merged_region(read, KEY).hull_and_hole_rings()
    flat, route = canonical_polygon_hashes(*flat_stream), canonical_polygon_hashes(*route_stream)
    assert compare_hashes(route, flat) != (0, 0)
    assert compare_hashes(route, canonical_polygon_hashes(*_klayout_merged(path, deep=True))) == (0, 0)
    assert compare_hashes(flat, canonical_polygon_hashes(*_klayout_merged(path, deep=False))) == (0, 0)

    def region(stream):
        out = kdb.Region()
        for hull, holes in _polygons(*stream):  # loop-ok: test helper
            p = kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in zip(*hull)], True)
            for h in holes:  # loop-ok: test helper
                p.insert_hole([kdb.Point(int(a), int(b)) for a, b in zip(*h)], True)
            out.insert(p)
        return out

    assert (region(route_stream) ^ region(flat_stream)).sized(-1).sized(1).is_empty()
    # the crossing that moved: (693, 110) here, (692, 110) in the flat merge
    vertices = lambda s: set(zip(np.asarray(s[0]).tolist(), np.asarray(s[1]).tolist()))  # noqa: E731
    assert (693, 110) in vertices(route_stream) - vertices(flat_stream)
    assert (692, 110) in vertices(flat_stream) - vertices(route_stream)


def _axis_touches(kind, one_cell):
    """A builder of axis-parallel boxes touching at points only: each box its own cell, or (``one_cell``) all in one.

    ``pair``: two boxes kissing at a corner. ``bars``: four bars on the
    sides of a square, each touching the next at a corner only, so they
    enclose it.
    ``checker``: a 3 x 3 checkerboard. ``abut1``: two boxes abutting a
    box's side along 1 dbu (one at its end, one inside it), a third kissing
    one of them at a corner.
    """
    boxes = {"pair": [(0, 0, 100, 100), (100, 100, 200, 200)],
             "bars": [(100, 200, 200, 300), (200, 100, 300, 200), (100, 0, 200, 100), (0, 100, 100, 200)],
             "checker": [(100 * i, 100 * j, 100 * i + 100, 100 * j + 100)
                         for i in range(3) for j in range(3) if (i + j) % 2 == 0],
             "abut1": [(0, 0, 100, 100), (100, 99, 150, 300), (100, 20, 110, 21), (150, 300, 250, 400)]}[kind]

    def build(layout, top, cell, kdb):
        lay = layout.layer(*LAYER)
        if one_cell:
            held = cell("ALL")
            for b in boxes:  # loop-ok: fixture
                held.shapes(lay).insert(kdb.Box(*b))
            top.insert(kdb.CellInstArray(held.cell_index(), kdb.Trans(0, 0)))
            return
        for k, b in enumerate(boxes):  # loop-ok: fixture
            held = cell(f"B{k}")
            held.shapes(lay).insert(kdb.Box(*b))
            top.insert(kdb.CellInstArray(held.cell_index(), kdb.Trans(0, 0)))

    return build


def _area2(stream):
    """Twice the area of a hull-and-hole ring stream (hulls of negative area, holes positive)."""
    total, at = 0, 0
    for n in np.asarray(stream[2]).tolist():  # loop-ok: test helper
        xs = np.asarray(stream[0][at:at + n]).astype(object)
        ys = np.asarray(stream[1][at:at + n]).astype(object)
        at += n
        total += int(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    return -total


@pytest.mark.parametrize("one_cell", [False, True])
@pytest.mark.parametrize("kind", ["pair", "bars", "checker", "abut1"])
def test_axis_parallel_point_touch_form(tmp_path, kind, one_cell):
    """Axis-parallel material touching at points or abutting by 1 dbu, read from one sort of the edges.

    An axis-parallel answer is not searched for a vertex inside an edge
    unless two of its edges overlap on a line, so the touches must still
    come out as the split pass answered them: the kissing pair one polygon,
    the four bars one polygon with the square they enclose as its hole, the
    checkerboard one polygon -- KLayout 0.30.9's flat merge, polygon for
    polygon. The 1-dbu abutments (which the union leaves overlapping) are
    joined into one polygon of KLayout's area; the joined ring still runs
    out and back along the abutment, where KLayout's has no such spike.
    """
    path = tmp_path / f"{kind}.gds"
    _write(path, _axis_touches(kind, one_cell))
    read = _read(path)
    flat = _flat_hashes(read)
    kl = _klayout_merged(path, deep=False)
    if kind != "abut1":
        assert compare_hashes(flat, canonical_polygon_hashes(*kl)) == (0, 0)
    route = canonical_polygon_hashes(*_cpphmerge.merged_region(read, KEY).hull_and_hole_rings())
    assert compare_hashes(route, flat) == (0, 0)
    x, y, sizes, clockwise, _apart = _cppcmds._flat_rows(read, own_frame=True)
    ours = Region.from_spans(KEY, x, y, sizes, clockwise=clockwise).hull_and_hole_rings()
    assert [len(holes) for _hull, holes in _polygons(*ours)] == {"bars": [1]}.get(kind, [0])
    assert _area2(ours) == _area2(kl)


def _diamond_holes(seed):
    """A builder of a 45-degree layout: 3-15 triangles, diamonds, trapezoids, boxes and boxes holding a diamond hole
    (its four vertices on the box's sides, or 10 dbu inside) on a 10-dbu grid in two cells, placed two to five times
    in random orientations. Every crossing lands on the grid."""
    import random

    def build(layout, top, cell, kdb):
        rnd = random.Random(1000 + seed)
        lay = layout.layer(*LAYER)
        t = kdb.Trans
        turns = (t.R0, t.R90, t.R180, t.R270, t.M0, t.M45, t.M90, t.M135)
        cells = []
        for k in range(2):  # loop-ok: fixture
            c = cell(f"G{k}")
            for _ in range(rnd.randint(3, 15)):  # loop-ok: fixture
                x, y = rnd.randrange(0, 120, 10), rnd.randrange(0, 120, 10)
                a = rnd.randrange(10, 60, 10)
                kind = rnd.randrange(6)
                if kind == 4:
                    h = rnd.randrange(20, 80, 20)
                    g = rnd.choice((0, 0, 10))
                    m = h // 2
                    side = h + 2 * g
                    holed = kdb.Polygon(kdb.Box(x, y, x + side, y + side))
                    hole = ((x + g + m, y + g), (x + g + h, y + g + m), (x + g + m, y + g + h), (x + g, y + g + m))
                    holed.insert_hole([kdb.Point(*p) for p in hole])
                    c.shapes(lay).insert(holed)
                    continue
                pts = {0: [(x, y), (x + a, y), (x, y + a)],
                       1: [(x, y), (x + a, y + a), (x, y + 2 * a), (x - a, y + a)],
                       2: [(x, y), (x + 2 * a, y), (x + a, y + a), (x, y + a)],
                       5: [(x, y), (x + a, y + a), (x - a, y + a)]}.get(kind)
                if kind == 3:
                    pts = [(x, y), (x + a, y), (x + a, y + rnd.randrange(10, 60, 10)), (x, y + a)]
                if rnd.random() < 0.5:
                    pts = pts[::-1]
                c.shapes(lay).insert(kdb.Polygon([kdb.Point(*p) for p in pts]))
            cells.append(c)
        for _ in range(rnd.randint(2, 5)):  # loop-ok: fixture
            c = rnd.choice(cells)
            top.insert(kdb.CellInstArray(c.cell_index(), t(rnd.choice(turns), rnd.randrange(0, 160, 10),
                                                           rnd.randrange(0, 160, 10))))
        for unplaced in list(layout.top_cells()):  # loop-ok: fixture
            if unplaced.cell_index() != top.cell_index():
                layout.prune_cell(unplaced.cell_index(), -1)

    return build


@pytest.mark.parametrize("seed", [42, 219])
def test_diamond_hole_touching_its_box_is_kept(tmp_path, seed):
    """A box whose diamond hole touches all four sides, beside other material: the hole is kept.

    Before every edge was split at the vertices lying on it, the flat merge
    filled such a hole on these two layouts (150 and 600 dbu^2 more than
    KLayout); now its answer is KLayout 0.30.9's flat merge polygon for
    polygon, and its area is KLayout's.
    """
    path = tmp_path / f"diamond_holes_{seed}.gds"
    _write(path, _diamond_holes(seed))
    read = _read(path)
    kl = _klayout_merged(path, deep=False)
    assert compare_hashes(_flat_hashes(read), canonical_polygon_hashes(*kl)) == (0, 0)
    x, y, sizes, clockwise, _apart = _cppcmds._flat_rows(read, own_frame=True)
    ours = Region.from_spans(KEY, x, y, sizes, clockwise=clockwise).hull_and_hole_rings()
    assert _area2(ours) == _area2(kl)


def _box_with_hole(hull, hole, islands=()):
    """A builder of one polygon with one hole, and optional island polygons, in the top cell."""

    def build(layout, top, cell, kdb):
        lay = layout.layer(*LAYER)
        poly = kdb.Polygon([kdb.Point(*p) for p in hull])
        poly.insert_hole([kdb.Point(*p) for p in hole])
        top.shapes(lay).insert(poly)
        for island in islands:  # loop-ok: fixture
            top.shapes(lay).insert(kdb.Polygon([kdb.Point(*p) for p in island]))

    return build


HOLE_CORNER_ON_HULL = {
    # a 200 x 200 box whose diamond hole has its corner (100, 0) on the box's bottom edge
    "diamond_corner_on_hull_edge": _box_with_hole([(0, 0), (200, 0), (200, 200), (0, 200)],
                                                  [(100, 0), (150, 50), (100, 100), (50, 50)]),
    # the same at 400, a triangle inside the box touching the hole's top corner
    "keyhole_45": _box_with_hole([(0, 0), (400, 0), (400, 400), (0, 400)],
                                 [(200, 0), (300, 100), (200, 200), (100, 100)],
                                 [[(200, 200), (250, 250), (150, 250)]]),
}


def _pair_set(pairs):
    """Edge pairs as a multiset of unordered pairs of undirected edges, each edge its two end points sorted."""
    import collections

    def edge(x1, y1, x2, y2):
        return tuple(sorted(((int(x1), int(y1)), (int(x2), int(y2)))))

    return collections.Counter(frozenset((edge(*a), edge(*b))) for a, b in pairs)


@pytest.mark.parametrize("name", sorted(HOLE_CORNER_ON_HULL))
def test_hole_corner_on_its_hull_edge_reads_as_one_edge(tmp_path, name):
    """A hole whose corner lies on its hull's edge: the hull's edge stays one edge, so ``width`` marks what KLayout does.

    Every edge is split where a vertex of another ring lies on it, so the
    hull's bottom edge is split at the hole's corner; the walk keeps the
    hole a hole, and the split vertex would stay in the middle of the hull's
    straight edge. ``width`` then read it as a corner and added two markers of
    a zero-length edge to KLayout 0.30.9's two. The vertex is dropped again
    after the walk: the markers are KLayout's, the merged polygon KLayout's.
    """
    import klayout.db as kdb

    path = tmp_path / f"{name}.gds"
    _write(path, HOLE_CORNER_ON_HULL[name])
    read = _read(path)
    assert compare_hashes(_flat_hashes(read), canonical_polygon_hashes(*_klayout_merged(path, deep=False))) == (0, 0)
    x, y, sizes, clockwise, _apart = _cppcmds._flat_rows(read, own_frame=True)
    rings = Region.from_spans(KEY, x, y, sizes, clockwise=clockwise).hull_and_hole_rings()
    hull = _polygons(*rings)[0][0]
    assert (100 if name.startswith("diamond") else 200, 0) not in set(zip(hull[0].tolist(), hull[1].tolist()))
    marks = davinci.Layout(str(path)).read_layer(*LAYER).width(0.002)
    a = marks.edge_pair_array
    ours = [((a.a_x1[i], a.a_y1[i], a.a_x2[i], a.a_y2[i]), (a.b_x1[i], a.b_y1[i], a.b_x2[i], a.b_y2[i]))
            for i in range(marks.size)]  # loop-ok: test helper
    layout = kdb.Layout()
    layout.read(str(path))
    region = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*LAYER))).merged()
    theirs = [((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
               (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))
              for p in region.width_check(2).each()]  # loop-ok: test helper
    assert len(theirs) == 2
    assert _pair_set(ours) == _pair_set(theirs)


def _apex_down(px, py, h=30, w=2):
    """A triangle whose apex (px, py) points down, its base ``h`` above."""
    return [(px, py), (px + w, py + h), (px - w, py + h)]


def _lattice_touch(kind, g, k, dx=0, dy=0, reach=0):
    """Material along an edge of ``g`` lattice steps, a triangle touching the edge at its ``k``-th interior lattice point.

    ``kind`` ``32``: the sloped edge (0, 0) - (3 g, 2 g), material below it
    (50 dbu below its lower end); ``h``: the horizontal edge (0, 0) - (g, 0),
    material 50 dbu below; ``v``: the vertical edge (0, -reach) - (0, g)
    (its lattice points counted from (0, 0)), material 20 dbu left of it,
    the triangle reaching it from the right. Moved by (``dx``, ``dy``).
    Returns the two polygons as point lists.
    """
    if kind == "v":
        polys = [[(-20, -reach), (0, -reach), (0, g), (-20, g)], [(0, k), (30, k - 2), (30, k + 2)]]
    elif kind == "h":
        polys = [[(0, 0), (0, -50), (g, -50), (g, 0)], _apex_down(k, 0)]
    else:
        polys = [[(0, 0), (3 * g, 2 * g), (3 * g, -50), (0, -50)], _apex_down(3 * k, 2 * k)]
    return [[(x + dx, y + dy) for x, y in p] for p in polys]


def _polygons_builder(polys, holed=()):
    """A builder of point-list polygons, and ``(hull, hole)`` pairs, in the top cell."""

    def build(layout, top, cell, kdb):
        lay = layout.layer(*LAYER)
        for p in polys:  # loop-ok: fixture
            top.shapes(lay).insert(kdb.Polygon([kdb.Point(*q) for q in p]))
        for hull, hole in holed:  # loop-ok: fixture
            poly = kdb.Polygon([kdb.Point(*q) for q in hull])
            poly.insert_hole([kdb.Point(*q) for q in hole])
            top.shapes(lay).insert(poly)

    return build


def _chamfered(x0, y0, x1, y1, c):
    """A square's corners cut at 45 degrees by ``c``."""
    return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c),
            (x0, y0 + c)]


def _crowded_cluster(lifts=(0,)):
    """A comb and four lattice touches on a spine joined to a 1 mm frame: all in one cell of the index's top grid.

    The frame (45-degree corners) makes the answer's box 1,000,000 dbu
    wide, its grid's cells 131,072 dbu; the comb (40 fingers) and the
    touches lie within 3,300 dbu, about 200 vertices in one cell -- a
    crowded cell, which gets a grid of its own. The touches: a sloped edge
    of 3 lattice points (a probe), one of 9 and a horizontal one of 12 (the
    column scan), a vertical one (its column) -- each must be found
    through the crowded cell's grid. One copy of the cluster per entry of
    ``lifts`` (dbu up, so in the same column of the top grid, whose cells
    are counted column by column), each further copy joined to the first by
    a 20-dbu bar.
    """
    side, wall = 1_000_000, 20_000
    frame = (_chamfered(0, 0, side, side, 50_000), _chamfered(wall, wall, side - wall, side - wall, 50_000)[::-1])
    one = [[(400_000, 19_000), (403_000, 19_000), (403_000, 22_000), (400_000, 22_000)]]
    one += [[(x, 21_990), (x + 20, 21_990), (x + 20, 22_200), (x, 22_200)] for x in range(400_000, 401_600, 40)]
    one += _lattice_touch("32", 3, 2, 401_700, 22_040) + _lattice_touch("32", 9, 4, 401_800, 22_040)
    one += _lattice_touch("h", 12, 6, 402_000, 22_040) + _lattice_touch("v", 9, 4, 402_300, 22_050, reach=60)
    polys = [[(x, y + dy) for x, y in p] for dy in lifts for p in one]  # loop-ok: fixture
    polys += [[(400_000, 19_000), (400_020, 19_000), (400_020, 19_000 + dy), (400_000, 19_000 + dy)]
              for dy in lifts if dy]  # loop-ok: fixture
    return _polygons_builder(polys, [frame])


def _deep_corner():
    """A 1 cm frame joined to a sloped edge touched at 1,000 lattice points, and escorts towards the far corner.

    The edge (3 u, 2 u) steps of u = 4 dbu, 1,001 of them, from (400,000,
    30,000) carries a triangle touching it at every interior lattice point;
    a 4-dbu strip at 45 degrees runs from it towards the frame's far corner
    with a small triangle touching it at 13,000 * 3^k dbu. The touches are
    one crowded top cell, and each escort peels about one level off the
    refinement, so the touches end in a cell two or more grids deep, read
    by binary search and by the box of its sorted ends.
    """
    side, wall = 10_000_000, 20_000
    frame = (_chamfered(0, 0, side, side, 50_000), _chamfered(wall, wall, side - wall, side - wall, 50_000)[::-1])
    ox, oy, u, n = 400_000, 30_000, 4, 1001
    polys = [[(ox, oy), (ox + 3 * u * n, oy + 2 * u * n), (ox + 3 * u * n, oy - 50), (ox, oy - 50)]]
    polys += [_apex_down(ox + 3 * u * k, oy + 2 * u * k, h=u, w=1) for k in range(1, n)]  # loop-ok: fixture
    polys.append([(ox - 100, 10_000), (ox + 5, 10_000), (ox + 5, oy - 10), (ox - 100, oy - 10)])
    reach = 9_000_000
    polys.append([(ox, oy - 40), (ox + 4, oy - 40), (ox + reach + 4, oy + reach - 40), (ox + reach, oy + reach - 40)])
    k = 1
    while 13_000 * 3 ** k < reach - 100:  # loop-ok: fixture
        p = 13_000 * 3 ** k
        polys.append([(ox + p, oy + p - 40), (ox + p + 6, oy + p - 37), (ox + p + 3, oy + p - 34)])
        k += 1
    return _polygons_builder(polys, [frame])


# Where the vertex index looks for a vertex lying on an edge: a sloped edge of
# at most 8 lattice points probes each (g 3, 8, at the first, middle and last
# point), a longer or horizontal one reads the cells it crosses (g 9, 40), a
# vertical one its column -- the vertex one dbu above the edge's lower end
# too; seven touches on one edge of 8; and a crowded cell's own grid.
INDEX_LOOKS = {f"{kind}_{g}_{k}": _polygons_builder(_lattice_touch(kind, g, k))
               for kind, g, k in [("32", 3, 1), ("32", 3, 2), ("32", 8, 1), ("32", 8, 4), ("32", 8, 7),
                                  ("32", 9, 1), ("32", 9, 8), ("32", 40, 20), ("32", 40, 39), ("h", 9, 4),
                                  ("h", 40, 39), ("v", 9, 1), ("v", 9, 4), ("v", 9, 8), ("v", 40, 1)]}
INDEX_LOOKS["many_g8"] = _polygons_builder([[(0, 0), (24, 16), (24, -10), (0, -10)]]
                                           + [_apex_down(3 * k, 2 * k, h=9, w=1) for k in range(1, 8)])
INDEX_LOOKS["crowded_cell"] = _crowded_cluster()
# two crowded cells two rows apart in one column: one 64-bit word of the top grid's refined-cell bits holds both
INDEX_LOOKS["crowded_cells_in_one_word"] = _crowded_cluster(lifts=(0, 262_144))
INDEX_LOOKS["refined_twice"] = _deep_corner()


@pytest.mark.parametrize("name", sorted(INDEX_LOOKS))
def test_a_vertex_on_an_edge_is_found_wherever_the_index_looks(tmp_path, name):
    """A triangle touching an edge at a lattice point is joined to it: KLayout 0.30.9's flat merge, polygon for polygon.

    The touch reaches the walk only if the vertex index finds the apex inside
    the edge; a vertex it misses leaves the triangle a polygon of its own.
    Every way the index looks is exercised: the lattice probes, the cells a
    long edge crosses, a vertical edge's column, a crowded cell's own grid.
    """
    path = tmp_path / f"{name}.gds"
    _write(path, INDEX_LOOKS[name])
    read = _read(path)
    kl = canonical_polygon_hashes(*_klayout_merged(path, deep=False))
    assert kl.size == 1
    assert compare_hashes(_flat_hashes(read), kl) == (0, 0)


def _with_far_bar(polys, length):
    """``polys`` (point lists) and a copy of them ``length`` dbu to the right, joined by a bar under both.

    The bar runs from 200 dbu left of the polygons to the copy, its far end
    cut at 45 degrees; a post joins it to each copy's material. Returns the
    ring stream (int64 columns, every ring counter-clockwise) for
    ``Region.from_spans(..., clockwise=False)``.
    """
    def ccw(ring):
        area2 = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
                    for i in range(len(ring)))  # loop-ok: test helper
        return ring if area2 > 0 else ring[::-1]

    x0 = min(x for p in polys for x, _ in p)
    y0 = min(y for p in polys for _, y in p)
    rings = [ccw(p) for p in polys] + [ccw([(x + length, y) for x, y in p]) for p in polys]
    far = length + 400
    rings.append(ccw([(x0 - 200, y0 - 300), (far, y0 - 300), (far + 40, y0 - 260), (far + 40, y0 - 200),
                      (x0 - 200, y0 - 200)]))
    for shift in (0, length):  # loop-ok: test helper
        rings.append(ccw([(x0 + shift, y0 - 210), (x0 + shift + 10, y0 - 210), (x0 + shift + 10, y0 + 1),
                          (x0 + shift, y0 + 1)]))
    xs = np.array([x for r in rings for x, _ in r], dtype=np.int64)
    ys = np.array([y for r in rings for _, y in r], dtype=np.int64)
    return xs, ys, np.array([len(r) for r in rings], dtype=np.int64)


@pytest.mark.parametrize("touch", [("32", 3, 2), ("32", 9, 4), ("h", 40, 20), ("v", 9, 4)])
def test_a_box_wider_than_2_32_dbu_finds_its_touches(touch):
    """Two copies of a lattice touch 2^33 dbu apart, joined by a bar: one polygon, as with the copies 2^31 apart.

    The vertex index keeps each vertex as an offset from the answer's box
    corner, 32-bit while the box is narrower than 2^32 dbu and 64-bit
    beyond; both must find the far copy's touch.
    """
    polys = _lattice_touch(*touch)
    answers = []
    for length in (2 ** 31 - 2 ** 20, 2 ** 33):  # loop-ok: two widths
        region = Region.from_spans(KEY, *_with_far_bar(polys, length), clockwise=False)
        x, y, sizes = region.hull_and_hole_rings()
        assert region.count() == 1
        assert sizes.size == 1
        far = x >= 2 ** 30
        answers.append((sizes.tolist(), sorted(zip(np.where(far, x - length, x).tolist(), y.tolist()))))
    assert answers[0] == answers[1]


def _ccw_box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@pytest.mark.parametrize("stitch", [True, False])
@pytest.mark.parametrize("vertical", [True, False])
def test_rings_overlapping_along_a_line_are_joined(vertical, stitch):
    """Two merged rings overlapping along 1 dbu of a side are joined into one polygon of their area.

    The rings of an axis-parallel answer are read from one sort of their
    edges by line, and the edges are split only where two of them overlap on
    a line; that overlap must be seen. Handed straight to the merges'
    joining step: the box (0, 0, 10, 10) and the box (10, 2, 11, 3) beside
    it (or the same turned a quarter), as a union may leave them -- with the
    stitch an answer of several outers takes first, and without it (an
    answer of one outer), where only the split joins them.
    """
    from davinci import _kernel

    rings = [_ccw_box(0, 0, 10, 10), _ccw_box(10, 2, 11, 3)]
    if not vertical:
        rings = [[(y, x) for x, y in r][::-1] for r in rings]
    xs = np.array([x for r in rings for x, _ in r], dtype=np.int64)
    ys = np.array([y for r in rings for _, y in r], dtype=np.int64)
    x, y, sizes = _kernel._join_at_points(xs, ys, np.array([4, 4], dtype=np.int64), stitch=stitch)
    areas = []
    at = 0
    for n in sizes.tolist():  # loop-ok: test helper
        rx, ry = x[at:at + n].astype(object), y[at:at + n].astype(object)
        at += n
        areas.append(int(np.sum(rx * np.roll(ry, -1) - np.roll(rx, -1) * ry)))
    assert [a for a in areas if a != 0] == [2 * 101]


def test_marks_and_memo(tmp_path):
    """What the search marks on the arrays, and that repeated constellations are searched once.

    The abutting array, the overlapping array and the four abutting single
    placements leave their bar; the spaced array does not, but a bar's mark
    is its cell's, so the one merged polygon of BAR is marked. The four
    single placements make three pairs of one constellation: two are folded
    by the memo.
    """
    path = tmp_path / "arrays.gds"
    _write(path, _arrays)
    merge = _hier(_read(path))
    s = merge.stats()
    assert s["merged_polygons"] == 1
    assert merge.marks().tolist() == [True]
    assert s["memo_hits"] >= 2
    assert s["constellations"] >= 1


@pytest.mark.parametrize("name", ["arrays", "covered_cells", "random_hole_form"])
def test_memo_bound_counts_every_entry(tmp_path, monkeypatch, name):
    """The memos' byte bound counts what they hold -- every entry's own cost, an empty answer's too.

    Under the default budget what the memos held is counted at no less than
    an entry's hash node a descent; at a budget of one byte nothing is kept
    (an empty answer included), and the answer is the same.
    """
    from davinci import _cppheld

    path = tmp_path / f"{name}.gds"
    _write(path, FIXTURES[name])
    read = _read(path)
    s = _hier(read).stats()
    assert s["memo_windows"] > 0
    assert 64 * (s["memo_windows"] + s["memo_constellations"]) <= s["memo_bytes_held"]
    assert s["memo_bytes_held"] <= _cppheld.HIER_MERGE_MEMO_BUDGET
    answer = canonical_polygon_hashes(*_cpphmerge.flat_view(_hier(read), "clusters"))
    monkeypatch.setattr(_cppheld, "HIER_MERGE_MEMO_BUDGET", 1)
    tiny = _hier(read)
    s = tiny.stats()
    assert (s["memo_windows"], s["memo_constellations"], s["memo_bytes_held"]) == (0, 0, 0)
    assert compare_hashes(canonical_polygon_hashes(*_cpphmerge.flat_view(tiny, "clusters")), answer) == (0, 0)


def test_untouched_polygons_stay_resident(tmp_path):
    """A polygon touching nothing of another instance is not marked (the turns' far squares)."""
    path = tmp_path / "turns.gds"
    _write(path, _turns)
    merge = _hier(_read(path))
    m = merge.merged()
    marks = merge.marks()
    hx, hsizes = m["hx"], m["hsizes"]
    first = np.concatenate(([0], np.cumsum(hsizes)[:-1]))
    far = hx[first] >= 1000   # the far square of T (its hull starts at x 1000 or 1100)
    cell_t = m["hcell"] == m["hcell"][far][0]
    assert not marks[cell_t & far].any()
    assert marks[cell_t & ~far].all()


@pytest.mark.parametrize("name", ["rows_touching", "holes", "covered_cells"])
def test_route_read_switched_on(tmp_path, name):
    """Switched on, the route's read region is the clusters' view held without a union: the flat merge's polygons."""
    from davinci import _cpphier_tables

    path = tmp_path / f"{name}.gds"
    _write(path, FIXTURES[name])
    read = _read(path)
    assert _cpphier_tables.layer_kind(read) == "deep"
    flat = _flat_hashes(read)
    was = _cpphmerge.set_enabled(True)
    try:
        region = _cppcmds._bridged_region(read, KEY)
    finally:
        _cpphmerge.set_enabled(was)
    ours = canonical_polygon_hashes(*region.hull_and_hole_rings())
    assert compare_hashes(ours, flat) == (0, 0)
    rows = _cppcmds._flat_rows(read, own_frame=True)
    assert region.count() == Region.from_spans(KEY, *rows[:3], clockwise=rows[3]).count()


def test_switch_is_off_by_default():
    """Nothing on the route takes the hierarchical merge unless it is switched on."""
    assert _cpphmerge.enabled() is False
    was = _cpphmerge.set_enabled(True)
    try:
        assert _cpphmerge.enabled() is True
    finally:
        _cpphmerge.set_enabled(was)
    assert _cpphmerge.enabled() is False
