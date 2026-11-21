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
"""Spacing markers of a fill lattice, merged on the C++ route.

A lattice of wells (5 um squares, 1 um apart) with a buried layer 1 um
inside each: ``buried.separation(well, 2.2, euclidean, transparent)
.polygons()`` gives
one sloped trapezoid per neighbouring pair, the trapezoids of a gap
overlapping and those of a crossing touching at their corners, and their
merge is a few polygons holding one hole per buried square. That is the
IHP deck's NBL.d on a filled chip (UHEE628_S2024_FILL: 90,652 trapezoids
into 386 polygons and 39,347 holes), where the generated rows once went to
the Python union (since removed) and the rule ran for more than half an hour.

What is pinned, against KLayout 0.30.9 computing the same chain:

- on the C++ route ``polygons()`` answers a C++-route layer merged by the
  C++ core, with KLayout's polygon count, hole count and area to the
  dbu^2, and ``raw()`` still gives the computed trapezoids, also after
  another command has read the layer;
- the C++ merge of the trapezoids alone answers the same; it once spent
  O(n) on every two-anchor cut of a path stitched from point-touching
  pieces (on 9,065 of those trapezoids, 53 s against 0.4 s now), so both
  are also held to a time far above what they take now.
"""

import time

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings

pytestmark = pytest.mark.host

#: Lattice side: 50 x 50 wells, 9,600 trapezoids.
SIDE = 50

#: A bound far above the time either merge takes now (well under a second
#: for this lattice) and far below what the per-cut search took.
SECONDS = 20.0


def _write_lattice(path):
    """The lattice: wells on 31/0, the buried squares on 32/0; dbu 1 nm."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    well, buried = layout.layer(31, 0), layout.layer(32, 0)
    for i in range(SIDE):                             # loop-ok: fixture
        for k in range(SIDE):                         # loop-ok: fixture
            x, y = 6000 * i, 6000 * k
            top.shapes(well).insert(kdb.Box(x, y, x + 5000, y + 5000))
            top.shapes(buried).insert(kdb.Box(x + 1000, y + 1000, x + 4000, y + 4000))
    layout.write(path)
    return layout, top, well, buried


def _klayout_answer(layout, top, well, buried):
    """KLayout's merged markers: count, holes, area (dbu^2), and its raw rows."""
    wells = kdb.Region(top.begin_shapes_rec(well))
    buried_r = kdb.Region(top.begin_shapes_rec(buried))
    pairs = buried_r.separation_check(wells, 2200, whole_edges=False, metrics=kdb.Region.Euclidian,
                                      shielded=False)
    raw = pairs.polygons()
    merged = raw.merged()
    holes = sum(p.holes() for p in merged.each())
    return merged.count(), holes, merged.area(), raw.count()


@pytest.fixture(name="lattice", scope="module")
def _lattice(tmp_path_factory):
    """The lattice written once, and KLayout's answer on it."""
    path = str(tmp_path_factory.mktemp("lattice") / "lattice.gds")
    layout, top, well, buried = _write_lattice(path)
    return path, _klayout_answer(layout, top, well, buried)


@pytest.fixture(name="cpp")
def _cpp():
    """The C++ route, on the CPU."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _markers(path):
    """The deck's chain on the lattice: the separation's pair polygons.

    Transparent: a buried square's own well edge lies between it and the
    neighbouring well; the deck's check (nets of different ids) is not
    shielded by it either.
    """
    layout = davinci.Layout(path)
    buried, well = layout.read_layer(32, 0), layout.read_layer(31, 0)
    return buried.separation(well, 2.2, metric=davinci.euclidean,
                             transparent=True).polygons()


def _holes(region):
    """How many holes a flat-engine region's polygons hold."""
    _x, _y, sizes = region.hull_and_hole_rings()
    return int(sizes.shape[0]) - region.count()


def test_the_markers_merge_on_the_cpp_core(lattice, cpp):
    """A C++-route layer with KLayout's count, holes and area."""
    path, (count, holes, area, raw_count) = lattice
    started = time.perf_counter()
    markers = _markers(path)
    assert isinstance(markers, CppLayer)
    assert markers.size == count
    assert _holes(markers._handle) == holes             # noqa: SLF001
    assert int(markers.area().value) == area
    assert time.perf_counter() - started < SECONDS
    assert count < 100 and holes > 1000 and raw_count > 9000   # the scene's shape


def test_raw_gives_the_trapezoids_after_another_command(lattice, cpp):
    """``raw()`` is the computed rows, before and after a read of the layer."""
    path, (_count, _holes_n, _area, raw_count) = lattice
    markers = _markers(path)
    assert markers.raw().size == raw_count
    assert len(markers.x) > 0                         # materialises the layer
    assert markers.raw().size == raw_count


def test_the_trapezoids_merge_alone(lattice, cpp):
    """The C++ merge of the raw rows: KLayout's answer, in bounded time."""
    path, (count, holes, area, _raw_count) = lattice
    raw = _markers(path).raw()
    x, y, sizes = (np.asarray(c).astype(np.int64) for c in (raw.x, raw.y, raw.sizes))
    started = time.perf_counter()
    region = _kernel.Region.from_rings(0, x, y, sizes, merge=True)
    assert time.perf_counter() - started < SECONDS
    assert (region.count(), _holes(region), region.exact_area()) == (count, holes, area)
