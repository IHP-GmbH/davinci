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
"""``inside`` / ``not_inside`` of a merged rectilinear receiver by the area test.

A receiver polygon P lies in the closure of the merged argument A iff P - A has
no area, and P - A is P & (R - A) for the merged receiver R: one exact boolean
and the whole-layer area test answer every row, and the exact point predicate
runs only on the receiver polygons that touch a SLOPED argument polygon. Each
case is checked against the preserved per-pair predicate (``_reference``) and
against klayout.db; the scaling cases count the exact pair tests.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread, deep reads kept deep."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.0)


def _merged(polygons, width):
    """A merged region over klayout polygons (their hulls and holes, keyholed)."""
    rings = []
    for polygon in kdb.Region(polygons).merged().each():  # loop-ok: fixture polygons
        rings.append([(p.x, p.y) for p in polygon.to_simple_polygon().each_point()])
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=True)


def _polygons(region):
    """A region's polygons as klayout polygons, in row order."""
    x, y, sizes = region.rings()
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: fixture rows
        out.append(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
        at += n
    return out


def _check(receiver, argument, width, negate):
    """The area-test answer equals the per-pair predicate and klayout's."""
    mine = _merged(receiver, width)
    theirs = _merged(argument, width)
    answered = _kernel.port_p3_inside_area_answers()
    actual = _kernel.port_p3_relation(mine, theirs, "inside", negate=negate)
    assert _kernel.port_p3_inside_area_answers() == answered + 1   # the area test answered
    expected = _kernel.port_p3_relation(mine, theirs, "inside", negate=negate, _reference=True)
    np.testing.assert_array_equal(actual, expected)
    rows = _polygons(mine)
    klayout = kdb.Region(argument)
    wanted = [r for r, polygon in enumerate(rows)  # loop-ok: oracle rows
              if (not kdb.Region(polygon).inside(klayout).is_empty()) != negate]
    assert actual.tolist() == wanted
    return actual


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


# the receiver polygons touch no other receiver polygon (the receiver is merged)
RECEIVER = [_box(10, 12, 20, 20),          # inside
            _box(0, 70, 10, 100),          # inside, on the argument's outline (a corner)
            _box(90, 40, 120, 60),         # straddles the outline
            _box(300, 300, 310, 310),      # far outside
            _box(45, 45, 55, 55),          # in the argument's hole
            _box(30, 30, 70, 38),          # inside, touching the hole's edge
            _donut((200, 0, 260, 60), (220, 20, 240, 40)),   # a donut inside
            _box(100, 0, 150, 10)]         # outside, abutting along an edge
ARGUMENT = [_donut((0, 0, 100, 100), (40, 40, 60, 60)),
            _box(190, -10, 270, 70)]


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_rectilinear_inside_equals_both_oracles(width, negate):
    """Holes, outline touches, abutments and straddles, no exact pair test."""
    before = _kernel.port_p3_inside_exact_pairs()
    got = _check(RECEIVER, ARGUMENT, width, negate)
    assert _kernel.port_p3_inside_exact_pairs() == before
    assert len(got) == 4                     # four inside, four not


OCTAGON = kdb.Polygon([kdb.Point(*p) for p in (
    (300, 0), (700, 0), (1000, 300), (1000, 700), (700, 1000), (300, 1000), (0, 700), (0, 300))])


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_sloped_argument_rows_take_the_exact_predicate(width, negate):
    """Receivers touching a sloped argument polygon are answered exactly; the rest by area."""
    receiver = [_box(400, 400, 600, 600),     # inside the octagon
                _box(-50, 400, 50, 600),      # straddles a vertical side
                _box(20, 290, 60, 330),       # crosses a sloped side
                _box(100, 300, 140, 340),     # inside, near a sloped side
                _box(2000, 0, 2100, 100),     # inside the rectilinear argument
                _box(2050, 50, 2300, 80)]     # straddles the rectilinear argument
    argument = [OCTAGON, _box(1900, -100, 2200, 200)]
    before = _kernel.port_p3_inside_exact_pairs()
    _check(receiver, argument, width, negate)
    tested = _kernel.port_p3_inside_exact_pairs() - before
    assert 0 < tested <= 4                   # the four rows touching the octagon, one candidate each


def test_not_merged_receiver_keeps_the_pair_predicate():
    """An unmerged receiver (deep images) is not taken by the area test."""
    rows = [_box(0, 0, 10, 10), _box(5, 0, 15, 10)]
    raw = _kernel.Region.from_rings(
        1, np.array([p.x for r in rows for p in r.each_point_hull()], dtype=np.int64),
        np.array([p.y for r in rows for p in r.each_point_hull()], dtype=np.int64),
        np.array([4, 4], dtype=np.int64), merge=False)
    theirs = _merged([_box(-1, -1, 12, 11)], 64)
    answered = _kernel.port_p3_inside_area_answers()
    got = _kernel.port_p3_relation(raw, theirs, "inside")
    assert got.tolist() == [0]
    assert _kernel.port_p3_inside_area_answers() == answered   # the per-pair path answered


@pytest.mark.parametrize("sloped", [False, True])
def test_huge_argument_work_scales_with_the_receiver(sloped):
    """One die-wide argument against N and 10 N small receivers: no exact pair test
    when it is rectilinear, one per receiver when it is an octagon; answers exact."""
    pairs = []
    for n in (500, 5000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        cells = [(i % side, i // side) for i in range(n)]
        receiver = [_box(100 + 40 * i, 100 + 40 * j, 120 + 40 * i, 120 + 40 * j) for i, j in cells]
        receiver += [_box(-500 - 40 * i, 100 + 40 * j, -480 - 40 * i, 120 + 40 * j) for i, j in cells]
        span = 200 + 40 * side
        if sloped:
            cut = 50
            argument = [kdb.Polygon([kdb.Point(*p) for p in (
                (cut, 0), (span - cut, 0), (span, cut), (span, span - cut),
                (span - cut, span), (cut, span), (0, span - cut), (0, cut))])]
        else:
            argument = [_box(0, 0, span, span)]
        mine, theirs = _merged(receiver, 32), _merged(argument, 32)
        before = _kernel.port_p3_inside_exact_pairs()
        answered = _kernel.port_p3_inside_area_answers()
        got = _kernel.port_p3_relation(mine, theirs, "inside")
        pairs.append(_kernel.port_p3_inside_exact_pairs() - before)
        assert _kernel.port_p3_inside_area_answers() == answered + 1
        assert len(got) == n
        rows = _polygons(mine)
        assert all(rows[int(r)].bbox().left >= 0 for r in got)
    if sloped:
        assert pairs == [500, 5000]
    else:
        assert pairs == [0, 0]


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("negate", [False, True])
def test_public_inside_equals_klayout(tmp_path, deep, negate):
    """The deck command on a layout, flat and hierarchical, against klayout.db."""
    layout = kdb.Layout()
    leaf = layout.create_cell("LEAF")
    for polygon in RECEIVER:  # loop-ok: fixture
        leaf.shapes(layout.layer(1, 0)).insert(polygon)
    for polygon in ARGUMENT:  # loop-ok: fixture
        leaf.shapes(layout.layer(2, 0)).insert(polygon)
    top = layout.create_cell("TOP")
    for turn in range(4):  # loop-ok: placements
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(turn, bool(turn % 2), turn * 1000, 0)))
    if not deep:
        top.flatten(True)
    path = tmp_path / "inside.gds"
    layout.write(str(path))
    opened = davinci.Layout(str(path))
    a, b = opened.read_layer(1, 0), opened.read_layer(2, 0)
    answered = _kernel.port_p3_inside_area_answers()
    got = (a.not_inside(b) if negate else a.inside(b))
    if not deep:   # a flat receiver is the merged region the area test takes
        assert _kernel.port_p3_inside_area_answers() == answered + 1
    x, y, sizes, off = got.as_flat()._host_row_vertices()
    region = kdb.Region()
    for n, at in zip(sizes.tolist(), off.tolist()):  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
    ra = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    rb = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    want = ra.not_inside(rb) if negate else ra.inside(rb)
    assert (region ^ want).is_empty()
