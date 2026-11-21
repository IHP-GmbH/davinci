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
"""``sized(dx, dy)`` with offsets of OPPOSITE signs, against KLayout 0.30.9.

THE REFERENCE'S ANSWER is the offset with one sign -- the larger
magnitude's, a tie shrinking (``davinci._hostforms.one_signed_offsets``):
``sized(-80, 20)`` is ``sized(-80, -20)``. Every case here is held to the
reference in DEEP mode (a cell placed in the top) and in FLAT mode, exactly,
through its own XOR. What every route answered before: the offset edge by
edge, so an x shrink with a y growth of a 100 x 300 box left two 100 x 20
slivers outside the box, two boxes 30 apart came back as one 40 x 270 bar
where the reference has two 40 x 60, and an L came back as a ring-like
outline.

THE ONE FLAT-MODE EXCEPTION is pinned too: a layer that merges to a single
box is sized per axis by the reference's flat region in the square, acute
and no-limit modes, and as everywhere else in deep mode; the product
answers the deep one.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci._hostforms import one_signed_offsets


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


L_SHAPE = [(0, 0), (0, 600), (200, 600), (200, 200), (600, 200), (600, 0)]

#: name: (polygons in dbu, offsets in dbu). The first four rows are the
#: review's table; the rest are Manhattan layers with ties and both orders.
CASES = {
    "bar": ([_box(0, 0, 100, 300), _box(400, 0, 500, 300)], [(-80, 20)]),
    "two_boxes": ([_box(0, 0, 200, 100), _box(0, 130, 200, 230)], [(-80, 20), (20, -80)]),
    "L": ([L_SHAPE], [(-80, 20), (20, -80)]),
    "grid": ([_box(300 * i, 260 * j, 300 * i + 220, 260 * j + 140)
              for i in range(3) for j in range(3)],  # loop-ok: fixture
             [(-12, 30), (30, -12), (-50, 50), (50, -50), (-1, 94), (108, -4)]),
    "overlaps": ([_box(0, 0, 400, 100), _box(150, 50, 250, 500), _box(600, 0, 700, 80)],
                 [(-60, 25), (25, -60), (-40, 40), (70, -10)]),
    "notched": ([[(0, 0), (0, 500), (180, 500), (180, 300), (320, 300), (320, 500), (500, 500),
                  (500, 0)]], [(-70, 30), (30, -70), (-45, 90), (90, -45)]),
}


def _write(tmp_path, polygons, deep):
    """The polygons as layer 1/0 of a GDS (in a placed cell when ``deep``).

    Returns
    -------
    tuple
        ``(path, region, keep)``: the file, the reference's region over the
        same layout, deep or flat (its shapes copied), and what must stay
        alive while the region is read (the layout and the deep store).
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    holder = ly.create_cell("SHAPE") if deep else top
    index = ly.layer(1, 0)
    for points in polygons:
        holder.shapes(index).insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans()))
    path = str(tmp_path / "mixed.gds")
    ly.write(path)
    if not deep:
        flat = kdb.Region()
        flat.insert(top.begin_shapes_rec(index))
        return path, flat, ly
    store = kdb.DeepShapeStore()
    return path, kdb.Region(top.begin_shapes_rec(index), store), (ly, store)


def _as_region(layer):
    """A product layer's rows as one merged KLayout region."""
    x, y, sizes, _ = layer.row_vertices()
    x, y, sizes = list(map(int, x)), list(map(int, y)), list(map(int, sizes))
    region, at = kdb.Region(), 0
    for n in sizes:
        region.insert(kdb.Polygon([kdb.Point(x[i], y[i]) for i in range(at, at + n)]))
        at += n
    return region.merged()


def _reference(region, dx, dy):
    """The reference's answer, merged, as a flat region."""
    out = kdb.Region()
    for polygon in region.sized(dx, dy, 2).each():
        out.insert(polygon)
    return out.merged()


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("name,dx,dy", [(n, dx, dy) for n, (_, sizes) in sorted(CASES.items())
                                        for dx, dy in sizes])  # loop-ok: fixture
def test_mixed_signs_answer_the_reference(tmp_path, name, dx, dy, deep):
    """``sized(dx, dy)`` of opposite signs is the reference's, exactly."""
    path, region, _keep = _write(tmp_path, CASES[name][0], deep)
    want = _reference(region, dx, dy)
    got = _as_region(davinci.Layout(path).read_layer(1, 0).sized(dx / 1000.0, dy / 1000.0))
    assert (got ^ want).is_empty(), (name, dx, dy, got.area(), want.area())


def test_the_review_table():
    """The reference's own answers, written out: the four cases as measured."""
    bars, two = kdb.Region(), kdb.Region()
    for points in CASES["bar"][0]:
        bars.insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    for points in CASES["two_boxes"][0]:
        two.insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    assert bars.sized(-80, 20, 2).is_empty()
    two_bars = kdb.Region(kdb.Box(80, 20, 120, 80)) + kdb.Region(kdb.Box(80, 150, 120, 210))
    assert (two.sized(-80, 20, 2) ^ two_bars).is_empty()
    assert two.sized(20, -80, 2).is_empty()
    ell = kdb.Region(kdb.Polygon([kdb.Point(*p) for p in L_SHAPE]))
    assert (ell.sized(-80, 20, 2) ^ ell.sized(-80, -20, 2)).is_empty()
    assert (ell.sized(20, -80, 2) ^ ell.sized(-20, -80, 2)).is_empty()


@pytest.mark.parametrize("dx,dy", [(-30, 10), (10, -30), (-80, 20)])
def test_one_box_answers_the_deep_reference(tmp_path, dx, dy):
    """A layer of ONE box: the reference's deep answer; its flat one differs.

    The reference's flat region sizes a lone box per axis (``(-30, 10)`` of
    a 100 x 300 box is 40 x 320); its deep region, and the product, size it
    by the one-signed offset (40 x 280).
    """
    path, region, _keep = _write(tmp_path, [_box(0, 0, 100, 300)], True)
    want = _reference(region, dx, dy)
    flat = kdb.Region(kdb.Box(0, 0, 100, 300)).sized(dx, dy, 2)
    got = _as_region(davinci.Layout(path).read_layer(1, 0).sized(dx / 1000.0, dy / 1000.0))
    assert (got ^ want).is_empty(), (dx, dy, got.area(), want.area())
    lone = kdb.Box(0, 0, 100, 300)
    per_axis = kdb.Region() if min(100 + 2 * dx, 300 + 2 * dy) <= 0 else kdb.Region(
        kdb.Box(lone.left - dx, lone.bottom - dy, lone.right + dx, lone.top + dy))
    assert (flat ^ per_axis).is_empty()


@pytest.mark.parametrize("dx,dy,want", [
    (-80, 20, (-80, -20)), (20, -80, (-20, -80)), (-12, 30, (12, 30)), (30, -12, (30, 12)),
    (-50, 50, (-50, -50)), (50, -50, (-50, -50)), (-80, -20, (-80, -20)), (80, 20, (80, 20)),
    (0, -20, (0, -20)), (-20, 0, (-20, 0))])
def test_one_signed_offsets(dx, dy, want):
    """The fold: the larger magnitude's sign, a tie shrinking, same signs and zeros untouched."""
    assert one_signed_offsets(dx, dy) == want
