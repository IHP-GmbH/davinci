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
"""The time bound of ``testing/unit/test_cpp_generated_merge.py``, moved here: performance, not correctness.

Collected only with ``--performance``. The unit tests keep every answer (KLayout's polygon count, hole
count and area); these are the two tests as they were, holding both merges to ``SECONDS`` on the unit
file's lattice as before, and now also a scaling guard (:func:`assert_scaling`) on lattices of growing
size: the bound catches a merge that became slow at this size in any way, the guard a merge whose work
grows faster than the lattice. The
merge once spent O(n) on every two-anchor cut of a path stitched from point-touching pieces (on 9,065
trapezoids, 53 s against 0.4 s now). They read the unit module's helpers and fixtures, bound below
under their own names (pytest finds a fixture by its name in the test's module).
"""

import os
import sys
import tempfile
import time
from contextlib import contextmanager
from math import ceil, sqrt

import klayout.db as kdb
import numpy as np

from davinci import _kernel
from davinci.cpproute import CppLayer

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_cpp_generated_merge as unit  # noqa: E402

_cpp = unit._cpp
_holes = unit._holes
_lattice = unit._lattice
_markers = unit._markers
pytestmark = unit.pytestmark

#: A bound far above the time either merge takes now (well under a second
#: for this lattice) and far below what the per-cut search took. An absolute
#: wall-time bound, not a scaling guard: kept beside the guards below.
SECONDS = 20.0

#: The wells of the largest lattice the scaling guards time (the unit file's lattice has 2,500).
WELLS = 3200


def _write_wells(path, count):
    """The unit file's lattice (wells on 31/0, buried squares on 32/0, dbu 1 nm) with ``count`` wells."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    well, buried = layout.layer(31, 0), layout.layer(32, 0)
    side = ceil(sqrt(count))
    for k in range(count):                            # loop-ok: fixture
        x, y = 6000 * (k % side), 6000 * (k // side)
        top.shapes(well).insert(kdb.Box(x, y, x + 5000, y + 5000))
        top.shapes(buried).insert(kdb.Box(x + 1000, y + 1000, x + 4000, y + 4000))
    layout.write(path)


@contextmanager
def _lattice_file(count):
    """The path of a lattice of ``count`` wells, removed after the sample."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "lattice.gds")
        _write_wells(path, count)
        yield path


def _raw_rows(count):
    """The raw pair rows of the deck's chain on a lattice of ``count`` wells."""
    with _lattice_file(count) as path:
        raw = _markers(path).raw()
        return tuple(np.asarray(c).astype(np.int64) for c in (raw.x, raw.y, raw.sizes))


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

    @contextmanager
    def prepare(wells):
        with _lattice_file(wells) as scene:
            def merge():
                layer = _markers(scene)
                return layer.size, _holes(layer._handle), layer.area()    # noqa: SLF001
            yield merge

    assert_scaling(prepare, 32, max_size=WELLS)


def test_the_trapezoids_merge_alone(lattice, cpp):
    """The C++ merge of the raw rows: KLayout's answer, in bounded time."""
    path, (count, holes, area, _raw_count) = lattice
    raw = _markers(path).raw()
    x, y, sizes = (np.asarray(c).astype(np.int64) for c in (raw.x, raw.y, raw.sizes))
    started = time.perf_counter()
    region = _kernel.Region.from_rings(0, x, y, sizes, merge=True)
    assert time.perf_counter() - started < SECONDS
    assert (region.count(), _holes(region), region.exact_area()) == (count, holes, area)

    def prepare(wells):
        rows = _raw_rows(wells)
        return lambda: _kernel.Region.from_rings(0, *rows, merge=True)

    assert_scaling(prepare, 32, max_size=WELLS)
