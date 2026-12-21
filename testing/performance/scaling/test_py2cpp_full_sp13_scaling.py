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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp13.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager

import numpy as np
import davinci
from davinci import checks
from davinci.connectivity import default_for

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _cmdnets as cn  # noqa: E402
import test_py2cpp_full_sp13 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def test_registration_and_presence_scale(tmp_path):
    layout = cn.opened(str(tmp_path))
    a, b, _ = cn.layers(layout)
    netter = layout.connectivity()

    def sweep(repeats):
        for _ in range(repeats):
            netter.connect(a, b)
            assert default_for(layout) is netter
        layer = netter.nets(a)
        for _ in range(repeats):
            checks._require_nets("space", davinci.props_eq, layer, None)

    sweep(2)
    assert_scaling(lambda n: (lambda: sweep(n)), 50)


def test_stack_pair_snapshot_growth(tmp_path):
    from davinci import _kernel

    layout = cn.opened(str(tmp_path))
    original = cn.layers(layout)[0]

    @contextmanager
    def prepare(count):
        netter = layout.connectivity()
        layers = [original.select(np.array([0], np.int64)) for _ in range(count)]
        for a, b in zip(layers, layers[1:]):
            netter.connect(a, b)
        wanted = {(i, i) for i in range(count)} | {(i, i + 1) for i in range(count - 1)}
        frozen = _kernel._stack_declarations(netter)
        assert list(frozen) == sorted(wanted)

        def snapshot():
            assert frozen <= _kernel._stack_declarations(netter)

        yield snapshot
        netter.clear_connections()
        assert list(frozen) == sorted(wanted)

    assert_scaling(prepare, 64)
