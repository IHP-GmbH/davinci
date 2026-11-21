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
"""``evaluate_nets`` -- the flat command battery: a program per net.

THE ANSWER IS KNOWN BY CONSTRUCTION, so no second engine is needed. A
K x K grid of independent cells, each one gate square under one metal
bar that overlaps it and nothing else, gives exactly ``K * K`` nets,
one gate row each, and a metal-to-gate area ratio that is the SAME
integer for every one of them. So the assertion is a single number
repeated ``K * K`` times, and a per-net evaluation that leaked a
neighbour's area into a net would break it.

THE COST HALF is a wall bound on the extraction plus the evaluation,
generous on purpose; see the calibration note.
"""

import os
import sys
import time

import pytest

# THE UNIT SUITE'S GENERATORS, reached the way the batch holders beside
# this file reach them: the performance tree has no conftest of its own
# putting testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    "..", "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen      # noqa: E402
import _layoutgen   # noqa: E402

import davinci      # noqa: E402

G, M = (60, 0), (62, 0)
K, PITCH = 40, 10000
CELLS = K * K
# The gate is 1 x 1 um and the metal over it 4 x 1 um, so every net's
# ratio is exactly 4.0 and every net has exactly one gate row.
RATIO = 4.0
# MEASURED 2026-09-04 on a quiet machine (load average 3): the whole
# command -- the extraction over 3 200 rows, two per-net integer
# reductions and one numpy pass -- takes 0.032 s over 1 600 nets. The
# bound is 5 s, which is that times 150: wide, because the extraction
# is the part that would regress and a wall bound on a shared box has
# to survive some noise, and still three orders below the 120 s
# ceiling a loaded measurement would have justified.
WALL_S = 5.0


def _box(x0, y0, x1, y1):
    """A four-vertex axis-parallel ring.

    Parameters
    ----------
    x0, y0, x1, y1 : int
        Corners in dbu.

    Returns
    -------
    list of tuple
        The ring.
    """
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def write_grid(path):
    """The K x K gate-and-metal grid as a flat GDS at 1 nm.

    Parameters
    ----------
    path : str
        Where to write.

    Returns
    -------
    str
        The path written.
    """
    body = []
    for row in range(K):                              # loop-ok: fixpoint
        for col in range(K):                          # loop-ok: fixpoint
            x, y = col * PITCH, row * PITCH
            body.append(_gdsgen.boundary(
                G[0], G[1], _box(x, y, x + 1000, y + 1000)))
            body.append(_gdsgen.boundary(
                M[0], M[1], _box(x, y + 500, x + 4000, y + 1500)))
    blob = _gdsgen.library(_gdsgen.structure("TOP", b"".join(body)),
                           user_per_db=0.001, metres_per_db=1e-9)
    return _layoutgen.write(path, blob)


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """The grid, opened, with its two layers connected.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    tuple
        ``(gate, metal)``, the file removed when the module ends.
    """
    root = str(tmp_path_factory.mktemp("evaluate_nets_flatcmd"))
    path = write_grid(os.path.join(root, "evaluate_nets_perf.gds"))
    layout = davinci.Layout(path)
    gate = layout.read_layer(*G)
    metal = layout.read_layer(*M)
    layout.connectivity().connect(gate, metal)
    yield gate, metal
    if os.path.exists(path):
        os.unlink(path)


class TestAtScale:
    """The cost and the by-construction answer, on 1 600 nets."""

    def test_every_net_reads_its_own_ratio_within_budget(self, grid):
        gate, metal = grid
        started = time.perf_counter()
        got = davinci.evaluate_nets(gate, {"m": metal},
                                    "put('ar', area(m) / area)")
        elapsed = time.perf_counter() - started
        assert got.size == CELLS
        assert got.props["ar"] == [RATIO] * CELLS
        assert elapsed <= WALL_S, (
            f"evaluate_nets over {CELLS} nets took {elapsed:.3f} s "
            f"against a ceiling of {WALL_S:.1f} s")
