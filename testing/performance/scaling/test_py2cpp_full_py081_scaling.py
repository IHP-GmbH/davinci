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
"""The scaling guard of ``testing/unit/test_py2cpp_full_py081.py``: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file, whose
helpers and fixture are bound below under their own names.
"""

import os
import sys

from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py081 as unit  # noqa: E402

pytestmark = unit.pytestmark


def test_nonempty_regions_scaling():
    empty, box = _kernel.Region.empty(0), unit.box_region(0, 0, 10, 10)

    def prepare(n):
        regions = [empty, box] * (n // 2)
        return lambda: _kernel.p7_nonempty_regions(regions)

    assert_scaling(prepare, 20000)
