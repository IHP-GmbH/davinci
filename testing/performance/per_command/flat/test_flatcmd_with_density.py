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
"""``with_density`` -- the flat command matrix: the cost, and the count.

THE TILING IS THE WHOLE QUESTION, so this is the one command whose
performance file carries an ANSWER as well as a bound. The correctness
replay of the committed KLayout oracle is
``testing/unit/test_cmd_density.py``; what is here is a scan over a grid
big enough that the grid itself costs something, and the answer over
that grid is arithmetic:

THE SUBJECT IS A UNIFORM FILL. ``FILL`` micron squares on a ``PITCH``
micron grid, ``SIDE`` cells on a side, so the density of a window laid
on the pitch is exactly ``FILL**2 / PITCH**2`` -- and every window of
the scan, on an explicit origin and count that follow the same pitch,
must therefore be selected by a range that contains that number and
none by a range that does not. A tiling that lost a window, double
counted one, or charged a shape to its neighbour cannot produce that
answer.

AND THE COST IS A BOOLEAN PER RESIDUE CLASS. The scan is
``size // step + 1`` classes on each axis -- one boolean each, against
its own share of the windows -- so the default step pays four and the
decks' own half-step pays nine. That is what the bound is set from, and
a change that turned the scan into a per-window loop would blow it by
three orders of magnitude rather than by a margin.

THE WALL BOUNDS ASSUME A QUIET MACHINE, and on this one that is not a
formality. One multi-threaded op over a 200-element array cost 56 ms at
24 threads and 0 ms at 1 when the host was oversubscribed -- measured
2026-09-04 at a load average of 155 with six agents sharing 24 cores,
on the engine of that date -- and the boolean called it about thirty
times. The same scan that ran in 0.87 s alone took 8.6 s there. A red
gate here is a reason to look at the load average before looking at
the code.
"""

import os
import resource
import sys
import time

import pytest

# Four dirnames up from this file is ``davinci/testing``: the helper it
# borrows is the unit suite's own, and both live inside the repo. The
# performance tree has no conftest that puts it on the path, so the
# module that wants it says so, as `_scalar_batch` already does.
TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if not os.path.isdir(UNIT):
    raise RuntimeError("unit-suite helpers not found at " + UNIT)
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen                                                # noqa: E402
from davinci.layout import Layout                             # noqa: E402

LAYER, DATATYPE, TOP = 1, 0, "TOP"
#: The fill grid: 2 um squares on a 4 um pitch, 200 x 200 of them.
FILL, PITCH, SIDE = 2000, 4000, 200
#: The window and its grid, in microns -- 100 x 100 windows.
WINDOW_UM, WINDOWS = 8, 100
#: The density every window on the pitch reads: 4 um^2 in 16 um^2.
DENSITY = 0.25

#: 3.0 s measured on the calibration host for the default step, tripled.
TIME_BUDGET_S = 9.0
#: The half-step scan is nine booleans rather than four.
TIME_BUDGET_HALF_S = 20.0
#: How much the process peak may grow, absolute.
MEMORY_BUDGET_GB = 1.5


def peak_gb():
    """This process's peak resident set so far, in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def write_case(path):
    """Write the perf subject, streamed rather than assembled.

    Parameters
    ----------
    path : str
        Destination GDS.

    Returns
    -------
    str
        The path written.
    """
    head = (_gdsgen.library(b"", end_library=False)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(head)
        for j in range(SIDE):                          # loop-ok: slab
            y = j * PITCH
            handle.write(b"".join(
                _gdsgen.boundary(LAYER, DATATYPE,
                                 [(i * PITCH, y), (i * PITCH + FILL, y),
                                  (i * PITCH + FILL, y + FILL),
                                  (i * PITCH, y + FILL)])
                for i in range(SIDE)))                 # loop-ok: slab
        handle.write(tail)
    return path


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject on disk, removed when the module is done."""
    root = str(tmp_path_factory.mktemp("density_flatcmd"))
    path = write_case(os.path.join(root, "density_perf.gds"))
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture(scope="module")
def big_layer(big):
    """The perf subject's merged polygon layer, read once."""
    return Layout(big).read_layer(LAYER, DATATYPE).merged()


def _timed(call, label, budget):
    """Run one scan against its wall and memory bounds."""
    before = peak_gb()
    started = time.perf_counter()
    got = call()
    elapsed = time.perf_counter() - started
    grew = max(0.0, peak_gb() - before)
    assert elapsed <= budget, (
        f"{label} over {WINDOWS ** 2} windows took {elapsed:.3f} s "
        f"against a budget of {budget:.3f} s")
    assert grew <= MEMORY_BUDGET_GB, (
        f"{label} grew the process peak by {grew:.3f} GiB against a "
        f"budget of {MEMORY_BUDGET_GB:.3f} GiB")
    return got


class TestTheScanAtScale:
    """What the tiling costs, and what it must answer while costing it."""

    def test_the_subject_is_the_shape_it_was_calibrated_for(self, big_layer):
        assert big_layer.size == SIDE * SIDE
        assert big_layer.bbox.coords_dbu == (
            0, 0, (SIDE - 1) * PITCH + FILL, (SIDE - 1) * PITCH + FILL)

    def test_every_window_reads_the_fill_s_own_density(self, big_layer):
        """A range around 25 % takes ALL 10 000 windows; one below takes
        none. The windows sit on the fill's own pitch, so the answer is
        arithmetic and a tiling defect cannot produce it."""
        got = _timed(
            lambda: big_layer.with_density(
                DENSITY, DENSITY, tile_size=WINDOW_UM,
                tile_origin=(0, 0), tile_count=(WINDOWS, WINDOWS)),
            "with_density at the exact density", TIME_BUDGET_S)
        assert got.size == WINDOWS * WINDOWS

    def test_a_range_that_excludes_it_takes_nothing(self, big_layer):
        got = big_layer.with_density(
            0.0, 0.2, tile_size=WINDOW_UM, tile_origin=(0, 0),
            tile_count=(WINDOWS, WINDOWS))
        assert got.size == 0

    def test_the_complement_is_the_whole_grid(self, big_layer):
        got = big_layer.without_density(
            0.0, 0.2, tile_size=WINDOW_UM, tile_origin=(0, 0),
            tile_count=(WINDOWS, WINDOWS))
        assert got.size == WINDOWS * WINDOWS

    def test_the_half_step_scan_stays_inside_its_own_budget(self, big_layer):
        """The decks' own spelling: nine booleans, not four, and twice
        the grid on each axis."""
        n = 2 * WINDOWS - 1
        got = _timed(
            lambda: big_layer.with_density(
                DENSITY, DENSITY, tile_size=WINDOW_UM,
                tile_step=WINDOW_UM // 2, tile_origin=(0, 0),
                tile_count=(n, n)),
            "with_density at half step", TIME_BUDGET_HALF_S)
        assert got.size == n * n

    def test_the_windows_are_the_size_that_was_asked_for(self, big_layer):
        got = big_layer.with_density(
            DENSITY, DENSITY, tile_size=WINDOW_UM, tile_origin=(0, 0),
            tile_count=(WINDOWS, WINDOWS))
        pts = got.vertices_of(0)
        xs = {int(p[0]) for p in pts}
        ys = {int(p[1]) for p in pts}
        assert max(xs) - min(xs) == WINDOW_UM * 1000
        assert max(ys) - min(ys) == WINDOW_UM * 1000
