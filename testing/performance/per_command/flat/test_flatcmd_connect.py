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
"""``connect`` / ``nets`` -- the flat command battery: net extraction at scale.

THE ANSWER IS KNOWN BY CONSTRUCTION, so no second engine is needed. A
K x K grid of unit cells -- a metal1 bar, a via1 inside it and a metal2
bar over the via -- with a metal1 strap joining every cell to its right
neighbour except at every ``CHAIN``-th cell, so each row is ``K / CHAIN``
nets; and one floating metal2 island per cell that touches nothing. The
net count is therefore ``K * K / CHAIN + K * K`` exactly, every cell's
three shapes share one id, and every island has its own.

THE COST HALF is a wall bound on the extraction alone, generous enough
to survive a loaded machine: the measured number is recorded beside the
literal so a later calibration has something to move from.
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

M1, V1, M2 = (7, 0), (8, 0), (9, 0)
K, CHAIN, PITCH = 60, 4, 10000
CELLS = K * K
EXPECTED_NETS = CELLS // CHAIN + CELLS
# NOT YET CALIBRATED ON A QUIET MACHINE. The only run so far
# (2026-09-04) was on a box at load ~250, where a 2,000-polygon
# extraction took 144 s and measured the load, not the engine. 60 s is
# a ceiling from the extraction's cost class -- one interaction join
# and one component pass over 17,100 rows -- and is to be replaced by
# a measured number the first time this runs quiet.
WALL_S = 60.0


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def write_stack(path):
    """The K x K stack as a flat GDS at 1 nm.

    Parameters
    ----------
    path : str
        Where to write it.

    Returns
    -------
    str
        ``path``.
    """
    parts = []
    for j in range(K):                                          # loop-ok: args
        for i in range(K):                                      # loop-ok: args
            x, y = i * PITCH, j * PITCH
            parts.append(_gdsgen.boundary(*M1, _box(x, y, x + 4000, y + 1000)))
            parts.append(_gdsgen.boundary(*V1, _box(x + 500, y + 200, x + 900, y + 800)))
            parts.append(_gdsgen.boundary(*M2, _box(x + 300, y, x + 1100, y + 4000)))
            parts.append(_gdsgen.boundary(*M2, _box(x + 2000, y + 2000, x + 3000, y + 3000)))
            if i % CHAIN != CHAIN - 1 and i + 1 < K:
                parts.append(_gdsgen.boundary(
                    *M1, _box(x + 3900, y + 400, x + PITCH + 100, y + 600)))
    blob = _gdsgen.library(_gdsgen.structure("TOP", b"".join(parts)),
                           user_per_db=1e-3, metres_per_db=1e-9)
    return _layoutgen.write(path, blob)


@pytest.fixture(scope="module")
def subject(tmp_path_factory):
    """The at-scale stack, written once for this module."""
    root = tmp_path_factory.mktemp("connect")
    return write_stack(os.path.join(str(root), "stack.gds"))


class TestTheCommand:
    """The partition at scale, and its cost."""

    def test_the_net_count_is_the_constructed_one_inside_the_budget(self, subject):
        import davinci

        layout = davinci.Layout(subject)
        m1, v1, m2 = (layout.read_layer(*M1), layout.read_layer(*V1),
                      layout.read_layer(*M2))
        assert m1.size == CELLS + K * (K - K // CHAIN)
        assert v1.size == CELLS and m2.size == 2 * CELLS
        c = layout.connectivity()
        c.connect(m1, v1)
        c.connect(v1, m2)
        started = time.perf_counter()
        c.extract()
        wall = time.perf_counter() - started
        ids = {int(v) for layer in (m1, v1, m2)                   # loop-ok: fixed
               for v in c.nets(layer).net_ids.tolist()}
        assert ids == set(range(EXPECTED_NETS))
        first = (int(c.nets(m1).net_ids[0]), int(c.nets(v1).net_ids[0]),
                 int(c.nets(m2).net_ids[0]))
        assert len(set(first)) == 1, "one cell's three shapes are one net"
        assert int(c.nets(m2).net_ids[1]) != first[0], "the island is its own"
        assert wall < WALL_S, f"extraction took {wall:.1f} s"
