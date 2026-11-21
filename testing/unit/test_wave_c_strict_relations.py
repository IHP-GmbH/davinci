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
"""``covering``, ``outside`` and ``overlapping`` of two merged operands as one whole-layer call.

Each form is checked against the preserved per-row predicate (``_reference``)
and klayout.db, with count windows and both polarities; a route counter proves
the whole-layer call answered, and a raw side keeps the per-row form.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread."""
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _region(polygons, width, merge=True):
    """A region over klayout polygons (merged first when ``merge``)."""
    source = kdb.Region(polygons).merged() if merge else polygons
    rings = [[(p.x, p.y) for p in polygon.to_simple_polygon().each_point()]
             for polygon in (source.each() if merge else source)]  # loop-ok: fixture polygons
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=merge)


def _rows(region):
    """A region's polygons in row order, as klayout polygons."""
    x, y, sizes = region.rings()
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: fixture rows
        out.append(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
        at += n
    return out


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


RECEIVER = [_box(0, 0, 100, 100),          # covers two argument boxes, overlaps a third (veto)
            _box(200, 0, 300, 100),        # covers one
            _box(400, 0, 500, 100),        # touches one along an edge only
            _box(600, 0, 700, 100),        # nothing near
            _donut((800, 0, 1000, 200), (850, 50, 950, 150)),   # an argument in its hole
            _box(1100, 0, 1200, 100)]      # covers one exactly (same outline)
ARGUMENT = [_box(10, 10, 20, 20), _box(30, 30, 40, 40), _box(90, 40, 120, 60),
            _box(210, 10, 290, 90), _box(500, 0, 550, 100),
            _box(880, 80, 920, 120), _box(1100, 0, 1200, 100)]


FORMS = [(mode, bounds) for mode in ("covering", "overlapping")  # loop-ok: parameters
         for bounds in ((1, 2**63 - 1), (1, 1), (2, 2), (3, 4))] + [("outside", (1, 2**63 - 1))]


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("mode,bounds", FORMS)
@pytest.mark.parametrize("negate", [False, True])
def test_whole_layer_relation_equals_both_oracles(width, mode, negate, bounds):
    """The whole-layer call answers what the per-row predicate and klayout answer."""
    mine, theirs = _region(RECEIVER, width), _region(ARGUMENT, width)
    before = _kernel.port_p3_relation_whole_answers()
    actual = _kernel.port_p3_relation(mine, theirs, mode, *bounds, negate)
    assert _kernel.port_p3_relation_whole_answers() == before + 1
    expected = _kernel.port_p3_relation(mine, theirs, mode, *bounds, negate, _reference=True)
    np.testing.assert_array_equal(actual, expected)
    other = kdb.Region(ARGUMENT).merged()
    wanted = []
    for row, polygon in enumerate(_rows(mine)):  # loop-ok: oracle rows
        one = kdb.Region(polygon)
        selected = not (one.outside(other) if mode == "outside"
                        else getattr(one, mode)(other, *bounds)).is_empty()
        if selected != negate:
            wanted.append(row)
    assert actual.tolist() == wanted


def test_raw_receiver_keeps_the_per_row_form():
    """Overlapping raw rows keep their identity: the whole-layer call is not taken."""
    raw = _region([_box(0, 0, 100, 100), _box(50, 0, 150, 100)], 64, merge=False)
    theirs = _region([_box(10, 10, 20, 20)], 64)
    before = _kernel.port_p3_relation_whole_answers()
    got = _kernel.port_p3_relation(raw, theirs, "covering")
    assert got.tolist() == [0]
    assert _kernel.port_p3_relation_whole_answers() == before


def test_whole_layer_work_scales_with_the_receiver():
    """N and 10 N receivers against one die-wide argument: one call each, exact counts."""
    for n in (500, 5000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        receiver = [_box(100 + 40 * i, 100 + 40 * j, 120 + 40 * i, 120 + 40 * j)
                    for i, j in ((k % side, k // side) for k in range(n))]
        span = 200 + 40 * side
        mine, theirs = _region(receiver, 32), _region([_box(0, 0, span, span)], 32)
        before = _kernel.port_p3_relation_whole_answers()
        assert len(_kernel.port_p3_relation(mine, theirs, "overlapping")) == n
        assert len(_kernel.port_p3_relation(mine, theirs, "outside")) == 0
        assert len(_kernel.port_p3_relation(theirs, mine, "covering", 1, 2**63 - 1)) == 1
        assert _kernel.port_p3_relation_whole_answers() == before + 3
