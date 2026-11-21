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
"""The deep polygon booleans: ``and`` / ``not`` / ``or`` / ``xor`` per subject item.

THE ORACLE is KLayout's own flat booleans over the same file --
``Region & Region``, ``Region - Region``, ``Region | Region``,
``Region ^ Region`` -- compared as COVERAGE (merged, XORed, empty), on
both deep forms: the lifting one and the per-copy one.

The ``clip`` fixture puts an intruder in every place one can come from:
the same cell, a lattice neighbour, the parent, a cell placed at two
depths, turned and mirrored placements -- and every shape class: holes,
L-shapes, sloped rings and a ring over the sweep's vertex cap (both
answered by the winding recipe), containment both ways, and boxes that
only touch.
"""

import klayout.db as kdb
import numpy as np
import pytest


def _region(layer):
    """A davinci layer's rows as a KLayout region, in the top frame."""
    fl = layer.flatten()
    x = np.asarray(fl.x).tolist()
    y = np.asarray(fl.y).tolist()
    sizes = np.asarray(fl.sizes).tolist()
    out, k = kdb.Region(), 0
    for n in sizes:                                  # loop-ok: fixtures
        out.insert(kdb.Polygon([kdb.Point(x[k + i], y[k + i])
                                for i in range(n)], True))
        k += n
    return out


def _klayout(fixture_path, layer):
    """The fixture's flat region of one layer, as KLayout reads it.

    INSERTED, not constructed from the iterator: a region built on
    ``begin_shapes_rec`` is a VIEW of the layout's shapes, and the layout
    is gone when this returns -- the view then reads nothing.
    """
    ly = kdb.Layout()
    ly.read(fixture_path)
    out = kdb.Region()
    out.insert(ly.top_cell().begin_shapes_rec(ly.layer(layer, 0)))
    return out


def _same_coverage(got, want):
    diff = got.merged() ^ want.merged()
    assert diff.is_empty(), (f"coverage differs: {diff.area()} dbu^2 in "
                             f"{diff.count()} polygons")


@pytest.fixture(params=["lift", "copies"])
def route(request, monkeypatch):
    """Which deep route answers: the lifting one, or the per-copy one.

    The fixture is small, so the lifting route takes it only with its copy
    threshold lowered -- and every test here runs on both routes.
    """
    from davinci import _cppresolve

    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES",
                        0 if request.param == "lift" else 1 << 62)
    return request.param


@pytest.fixture
def clip_pair(opened, layouts, route):
    layout = opened("clip")
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    assert a.flatness_ratio <= 0.9 and b.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    path = str(layouts["clip"])
    return a, b, _klayout(path, 1), _klayout(path, 2), layout


@pytest.mark.parametrize("op", ["and_", "not_", "not_rev", "or_"])
def test_the_answer_is_the_reference_coverage(clip_pair, op):
    a, b, ra, rb, _ = clip_pair
    if op == "and_":
        got, want = a.and_(b), ra & rb
    elif op == "not_":
        got, want = a.not_(b), ra - rb
    elif op == "not_rev":
        got, want = b.not_(a), rb - ra
    else:
        got, want = a.or_(b), ra | rb
    assert want.area() > 0                           # the fixture can fire
    _same_coverage(_region(got), want)


def test_xor_and_andnot_compose_on_the_route(clip_pair):
    a, b, ra, rb, _ = clip_pair
    _same_coverage(_region(a.xor(b)), ra ^ rb)
    got_and, got_not = a.andnot(b)
    _same_coverage(_region(got_and), ra & rb)
    _same_coverage(_region(got_not), ra - rb)


def test_an_empty_side(clip_pair):
    """Nothing to clip against, nothing to clip."""
    a, b, ra, _rb, layout = clip_pair
    empty = layout.read_layer(3, 0)
    assert empty.size == 0
    assert a.and_(empty).size == 0
    assert empty.not_(a).size == 0
    _same_coverage(_region(a.not_(empty)), ra)
