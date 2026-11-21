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
"""The halo map's EXACT CONTACT (zero halo) does work near-linear in the edges near each contact.

Two rows pair at a zero halo with ``exact`` only when their closed polygons share a point. That test used to place
both polygons per candidate pair and try each nearby edge of one against EVERY edge of the other: one big polygon
against k small ones, or two big polygons touching along a long edge, cost the product of their sizes -- on GF180
caravel_18100002's PL.6 (corner boxes against comp) the contact map of `inside` took 270 s. A large polygon is now
placed and band-indexed once, and only edges whose y ranges meet are tried.

THE COUNTER (``_kernel._exact_contact_segment_tests``) holds the work: each scene at n and at 10 n must cost
under 20 times as many segment tests (near-linear; the product form costs 100 times), and the pairs found are
the contacts the scene has.
"""

import klayout.db as db
import pytest

import davinci
from davinci import _kernel
from davinci._cppresolve import halo_pairs

pytestmark = pytest.mark.host

STEP = 100


def _staircase(n):
    """A staircase polygon of n steps over [0, n * STEP]^2, its steps facing down-right (2 n + 2 vertices)."""
    pts = [(0, 0)]
    for i in range(n):  # loop-ok: fixture
        pts += [((i + 1) * STEP, i * STEP), ((i + 1) * STEP, (i + 1) * STEP)]
    pts.append((0, n * STEP))
    return pts


def _below_staircase(n, gap=0):
    """The polygon below and right of the same stair line, moved ``gap`` dbu right AND down: at 0 it shares every
    step's edges with _staircase; at 1 every step's vertical and horizontal edge lies a dbu from the staircase's,
    so it follows the whole stair and touches it nowhere."""
    pts = [(STEP, 0), ((n + 1) * STEP, 0), ((n + 1) * STEP, n * STEP), (n * STEP, n * STEP)]
    for i in range(n - 1, 0, -1):  # loop-ok: fixture
        pts += [((i + 1) * STEP, i * STEP), (i * STEP, i * STEP)]
    return [(x + gap, y - gap) for x, y in pts]


def _write(path, polygons):
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for points in polygons:  # loop-ok: fixture
        top.shapes(layout.layer(1, 0)).insert(db.Polygon([db.Point(x, y) for x, y in points]))
    layout.write(str(path))
    return str(path)


def _contacts(path):
    """The exact contact map's pairs of the scene's rows, and the segment tests it made."""
    layer = davinci.Layout(path).read_layer(1, 0)
    before = _kernel._exact_contact_segment_tests()
    got = halo_pairs(layer, 0, exact=True)
    assert got is not None
    first, second, _ = got
    return sorted(zip(list(first), list(second))), _kernel._exact_contact_segment_tests() - before


def _boxes_on_steps(n):
    """One 20 x 20 box under each step's horizontal edge, touching it: n contacts with the staircase."""
    return [[(i * STEP + 40, i * STEP - 20), (i * STEP + 60, i * STEP - 20), (i * STEP + 60, i * STEP),
             (i * STEP + 40, i * STEP)] for i in range(1, n)]


def test_one_big_polygon_against_many_small_ones(tmp_path):
    counts = []
    for n in (200, 2000):  # loop-ok: the two scales
        boxes = _boxes_on_steps(n)
        pairs, tests = _contacts(_write(tmp_path / f"boxes{n}.gds", [_staircase(n)] + boxes))
        assert len(pairs) == len(boxes)  # every box touches the staircase, and no box another
        counts.append(tests)
    assert counts[0] > 0
    assert counts[1] < 20 * counts[0], f"segment tests {counts}: the product form grows 100 times"


def test_two_big_polygons_touching_along_a_long_edge_are_a_pair(tmp_path):
    pairs, _ = _contacts(_write(tmp_path / "stairs.gds", [_staircase(200), _below_staircase(200)]))
    assert len(pairs) == 1


def test_two_big_polygons_a_dbu_apart_along_a_long_edge(tmp_path):
    """No contact, so every edge near the other polygon is tried: the work must still grow near-linearly."""
    counts = []
    for n in (200, 2000):  # loop-ok: the two scales
        pairs, tests = _contacts(_write(tmp_path / f"stairs{n}.gds", [_staircase(n), _below_staircase(n, gap=1)]))
        assert pairs == []
        counts.append(tests)
    assert counts[0] > 0
    assert counts[1] < 20 * counts[0], f"segment tests {counts}: the product form grows 100 times"
