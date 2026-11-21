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
"""Breadth: the later draws of the unit suite's random sweeps.

    pytest --performance --perf-group=breadth

A random sweep asks one question of many random inputs. The unit suite
asks it of the first four draws, which run the same lines as the rest; the
draws here (4 to 15) are the same question on more random data -- a fuzz,
not a benchmark, kept where a run asks for breadth by name:

* every boolean of a random hierarchy against KLayout, on the three deep
  paths (``testing/unit/test_deep_lift.py``);
* random sloped crossings, every computed vertex at the nearest grid point
  of the crossing it stands for -- the exact oracle
  (``testing/unit/test_cpproute_regressions.py``). The unit draws also
  compare each answer with a frozen one, which exists only for the four
  draws they run; the later draws are held to the exact oracle alone.

NO CORPUS: every draw is generated, so this runs on a bare checkout.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "unit"))

# pylint: disable=wrong-import-position
import test_deep_lift as _deep_lift  # noqa: E402
from test_cpproute_regressions import (  # noqa: E402
    _F9_OPS, _nearest_crossings, _random_overlapping_triangles, _rings,
    _two_operands)

#: The unit module's fixture, collected here under its own name.
route = _deep_lift.route
_lift_draw = _deep_lift.test_random_hierarchies_answer_the_flat_booleans

#: The draws the unit suite does not run.
LATER_DRAWS = range(4, 16)


@pytest.mark.parametrize("seed", LATER_DRAWS)
def test_random_hierarchies_answer_the_flat_booleans(tmp_path, seed,
                                                     route):  # pylint: disable=redefined-outer-name
    """Every boolean of one random hierarchy is the reference coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    seed : int
        The draw.
    route : str
        Which deep path answers (the unit module's fixture).
    """
    _lift_draw(tmp_path, seed, route)


@pytest.mark.parametrize("seed", LATER_DRAWS)
def test_random_crossings_land_on_the_nearest_grid_point(tmp_path, seed):
    """Random sloped crossings: each computed vertex at its nearest grid point.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    seed : int
        The draw, seeded as the unit module seeds its own.
    """
    rng = np.random.default_rng(20261020 + seed)
    mine, theirs = _random_overlapping_triangles(rng)
    a, b, both = _two_operands(tmp_path, f"random{seed}", [mine], [theirs])
    allowed = _nearest_crossings([mine, theirs])
    for op, call in _F9_OPS.items():  # loop-ok: five operations
        crossings = {v for ring in _rings(call(a, b, both)) for v in ring} \
            - set(mine) - set(theirs)
        assert crossings <= allowed, (op, crossings - allowed)
