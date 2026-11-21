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
"""``polygons`` -- the flat command battery: the cost of the polygon between each pair's edges, enlarged.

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
``testing/unit/test_flatoracle_polygons.py`` and runs on every change.
"""

import pytest

import _conv_batch as cv
import davinci
from test_flatoracle_polygons import ADJUDICATED


# MEASURED 2026-09-04 on THIS subject through this file, the engine's
# default thread count, on a machine at load average 150-300 (other
# agents' runs): 1.4 s per 1,000-pair call of polygons(0.001) and of polygons() (1,400 us/pair) and 1.9 s per 2,000 point pairs. The budget sits above the measurement
# because the default thread pool costs milliseconds per operation
# under load and the number is a regression
# guard, not a target; at one thread the same call is 10 us per pair.
PER_PAIR_US = 3000.0
MEMORY_GB = 0.5

CHECK = cv.ConversionCheck("polygons", tuple(f"layer_{v}_0" for p in range(20) for v in range(201 + 8 * p, 207 + 8 * p)), PER_PAIR_US, MEMORY_GB, adjudicated=ADJUDICATED)


@pytest.fixture(scope="module")
def produced(tmp_path_factory):
    """The at-scale pairs of both producers, made once for this module."""
    root = tmp_path_factory.mktemp("g12polygons")
    layout = davinci.Layout(cv.write_case(str(root / "perf.gds")))
    a = layout.read_layer(*cv.LAYER).merged()
    return a.width(0.5), a.ongrid(cv.GRID_UM)


class TestTheCommand:
    """The cost at scale, on the quadrangles and on the point pairs."""

    def test_it_stays_inside_its_budget(self, produced):
        pairs, _points = produced
        assert pairs.size == cv.CELLS * cv.WIDTH_PAIRS_PER_CELL
        got = CHECK.assert_cost(lambda: pairs.polygons(0.001), "polygons(0.001) at scale", pairs.size)
        assert got.lay_type == "polygon" and got.size == pairs.size
        assert got.area().value > 0
        bare = CHECK.assert_cost(lambda: pairs.polygons(), "polygons() at scale", pairs.size)
        assert bare.size == pairs.size and bare.area().value < got.area().value

    def test_the_point_pairs_stay_inside_their_budget(self, produced):
        _pairs, points = produced
        assert points.size == cv.CELLS * cv.ONGRID_PAIRS_PER_CELL
        got = CHECK.assert_cost(lambda: points.polygons(0.001), "polygons(0.001) on points", points.size)
        assert got.size == points.size and got.area().value == 4 * points.size
        assert points.polygons().size == 0
