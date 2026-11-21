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
"""A routed selection's vertex counts, read from its own rows.

A selection on the C++ route (``area_ratio``, ``bbox_aspect_ratio``,
``without_holes``, ``select`` ...) is a reference into the merged view it
read, and that view's owner gets a registry id whose columns are built only
when something resolves the reference. ``sizes`` used to be such a thing: a
deck's circle test -- ``area_ratio(1.270, 1.276).without_holes()
.bbox_aspect_ratio(1, 1)`` and then ``select`` by vertex count -- built the
whole merged view's record of every via and contact read (56 B per row) to
count the vertices of a selection that was empty. Here the counts are the
ones the reference resolved through its owner answers, row for row, on
selections empty, partial and whole, and release 1.2.0's (frozen,
``_frozen``) where no polygon has a hole (a keyhole's cut is stitched by
each route's own export, and its vertex count is that export's); the
owner's record stays unbuilt until the resolved answer is asked for.
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the selections run on the CPU.
pytestmark = pytest.mark.host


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


def _ring(points):
    return [(int(x), int(y)) for x, y in points]


def _circle(cx, cy, r, n):
    """A regular ``n``-gon of radius ``r``: its box over area is near 4 / pi."""
    angles = np.arange(n) * 2 * np.pi / n
    return _ring(zip(cx + r * np.cos(angles), cy + r * np.sin(angles)))


def _layout(tmp_path):
    """Contacts, two near-circles (128 and 64 vertices), an L and a donut on 1/0."""
    rings = [[(x, y), (x + 160, y), (x + 160, y + 160), (x, y + 160)]
             for x in range(0, 8000, 400) for y in range(0, 8000, 400)]  # loop-ok: fixture
    rings += [_circle(20000, 20000, 3000, 128), _circle(30000, 20000, 2000, 64),
              [(0, 20000), (3000, 20000), (3000, 21000), (1000, 21000), (1000, 24000), (0, 24000)]]
    body = b"".join(g.boundary(1, 0, r) for r in rings)  # loop-ok: fixture
    body += g.boundary(1, 0, [(40000, 0), (46000, 0), (46000, 6000), (40000, 6000), (40000, 0),
                              (42000, 2000), (42000, 4000), (44000, 4000), (44000, 2000), (42000, 2000)])
    return _layoutgen.write(str(tmp_path / "refs.gds"), g.library(g.structure("TOP", body)))


#: The selections: the deck's circle filter (two rows), one that keeps
#: nothing, one that keeps the squares only and one that keeps every row.
SELECTIONS = {
    "circles": lambda a: a.area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1),
    "nothing": lambda a: a.area_ratio(5.0, 6.0),
    "squares": lambda a: a.bbox_aspect_ratio(1, 1).area_ratio(1.0, 1.0),
    "everything": lambda a: a.without_area_ratio(5.0, 6.0),
}


def _sizes(path, pick):
    """One selection's ``sizes`` and the selection."""
    layout = davinci.Layout(path)
    chosen = SELECTIONS[pick](layout.read_layer(1, 0))
    got = chosen.sizes
    return np.asarray(got).tolist(), chosen, layout


def _matches(request, got, route=None):
    """Whether an answer equals release 1.2.0's, frozen (see ``_frozen``), on any route."""
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got, route=route)
    return got == want


@pytest.mark.parametrize("pick", sorted(SELECTIONS))
def test_the_counts_are_the_resolved_ones(request, tmp_path, pick):
    from davinci.layer import Layer

    path = _layout(tmp_path)
    before = sum(cpproute.route_counts()["fallback"].values())
    have, chosen, layout = _sizes(path, pick)
    assert sum(cpproute.route_counts()["fallback"].values()) == before
    # a numpy column, as every column the route hands out
    assert isinstance(chosen.sizes, np.ndarray)
    # the owner the reference names still has no columns: nothing resolved it
    base = object.__getattribute__(chosen, "_ref_base_id")
    assert base is not None and int(base) in layout.store._pending
    # resolved through the owner (which builds its record): the same counts
    assert np.asarray(Layer.sizes.fget(chosen)).tolist() == have
    assert int(base) not in layout.store._pending
    if pick != "everything":  # the donut's keyhole is each route's own
        assert _matches(request, have)


@pytest.mark.parametrize("route", ["cpp"])
def test_the_deck_spelling_selects_the_circles(request, tmp_path, route):
    """``select`` by vertex count on the counts, as the deck does: release 1.2.0's rows (frozen)."""
    path = _layout(tmp_path)
    sizes, chosen, _ = _sizes(path, "circles")
    rows = np.nonzero(np.asarray(sizes) >= 16)[0]
    picked = chosen.select(rows)
    out = (len(rows), picked.size, str(picked.area()))
    assert out[0] == 2
    assert _matches(request, out, route)
