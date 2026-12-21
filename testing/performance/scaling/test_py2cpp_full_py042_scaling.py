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
"""The timing guards of ``testing/unit/test_py2cpp_full_py042.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppboxes as boxes, _cpphier as hier

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py042 as unit  # noqa: E402

cpu = unit.cpu
pin = unit.pin
pytestmark = unit.pytestmark


scaling = assert_scaling


def test_box_kernel_scaling():
    def prepare(n):
        values = pin(np.tile([0, 0, 10, 2], (n, 1)))
        return lambda: boxes._ring_boxes(*boxes._box_rings(values, _native=True), _native=True)
    scaling(prepare, 32_000)


def test_cached_refusal_scaling():
    class Receiver:
        _lay_type = "edge"

    def prepare(n):
        # The same read twice yields a cached refusal. Each lookup scans zero other reads.
        live = [Receiver() for _ in range(n)]
        for value in live:
            hier.audit_entry(value)

        def lookup():
            for value in live:
                hier.audit_entry(value)
        return lookup
    scaling(prepare, 4000)


def test_read_admission_and_expiry_scaling():
    class Receiver:
        _lay_type, _raw, _props, _net, _layout, _valid = "polygon", False, None, None, object(), False

    def prepare(n):
        def admit():
            live = [Receiver() for _ in range(n)]
            for value in live:
                hier.audit_entry(value)
            # Dropping the readers also exercises removal from a cache of size n.
        return admit
    scaling(prepare, 1600)
