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
"""``first_edges`` -- the flat command battery: the cost of the first edge of every pair.

WHAT THIS FILE IS. One of the per-command files this suite discovers by
glob, a calibrated wall/RSS bound for one conversion on
``_conv_batch``'s seeded subject -- 1,000 narrow wires, a quarter of
them sloped, two vertices each off the grid -- under two producers,
``width(0.5)`` (one plain quadrangle per wire) and ``ongrid(0.005)``
(two point pairs per wire), through ``_conv_batch.ConversionCheck``,
which inherits the oracle half from the unit suite's
``_flatoracle.PairConversionOracle``.

THE CHECK IS SETUP. The pairs are produced outside the timer; what is
bounded is the conversion alone. The correctness replay is
``testing/unit/test_flatoracle_first_edges.py`` and runs on every change.
"""

import pytest

import _conv_batch as cv
import davinci


# MEASURED 2026-09-04 on THIS subject through this file, the engine's
# default thread count, on a machine at load average 150-300 (other
# agents' runs): 10 ms per 1,000 pairs and per 2,000 point pairs (10 us/pair). The budget sits above the measurement
# because the default thread pool costs milliseconds per operation
# under load and the number is a regression
# guard, not a target; at one thread the same call is 10 us per pair.
PER_PAIR_US = 300.0
MEMORY_GB = 0.5

CHECK = cv.ConversionCheck("first_edges", tuple(f"layer_{201 + 8 * p + 6}_0" for p in range(20)), PER_PAIR_US, MEMORY_GB)


@pytest.fixture(scope="module")
def produced(tmp_path_factory):
    """The at-scale pairs of both producers, made once for this module."""
    root = tmp_path_factory.mktemp("g12first_edges")
    layout = davinci.Layout(cv.write_case(str(root / "perf.gds")))
    a = layout.read_layer(*cv.LAYER).merged()
    return a.width(0.5), a.ongrid(cv.GRID_UM)


class TestTheCommand:
    """The cost at scale, on the quadrangles and on the point pairs."""

    def test_it_stays_inside_its_budget(self, produced):
        pairs, _points = produced
        assert pairs.size == cv.CELLS * cv.WIDTH_PAIRS_PER_CELL
        got = CHECK.assert_cost(lambda: pairs.first_edges(), "first_edges at scale", pairs.size)
        assert got.lay_type == "edge" and got.size == pairs.size
        assert got.edge_owner_id == pairs.lay_id

    def test_the_point_pairs_stay_inside_their_budget(self, produced):
        _pairs, points = produced
        got = CHECK.assert_cost(lambda: points.first_edges(), "first_edges on points", points.size)
        assert got.size == points.size == cv.CELLS * cv.ONGRID_PAIRS_PER_CELL
