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
"""The timing guards of ``testing/unit/test_wave_vtx_antenna.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel as core

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_vtx_antenna as unit  # noqa: E402

_scene = unit._scene


def _one_violator(nets):
    """The masked merge of one flagged net among ``nets`` single-box nets."""
    x, y, sizes, net = _scene(nets, 1, np.int64, seed=nets)
    wanted = np.zeros(nets, bool)
    wanted[nets // 2] = True
    assert len(np.asarray(core.port_p5_net_geometry(x, y, sizes, net, nets, False, wanted=wanted)[1])) == 1
    return lambda: core.port_p5_net_geometry(x, y, sizes, net, nets, False, wanted=wanted)


def test_a_few_violators_scale_with_the_layer_not_with_merges():
    """Ten times the nets with one violator costs no more per net."""
    assert_scaling(_one_violator, 20000)
