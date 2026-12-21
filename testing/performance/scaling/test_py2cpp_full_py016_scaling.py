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
"""The timing guards of ``testing/unit/test_py2cpp_full_py016.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci import _flatlog

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py016 as unit  # noqa: E402

Operand = unit.Operand
cpu = unit.cpu
measurements = unit.measurements


def test_admission_retirement_scaling():
    def prepare(n):
        reads = [Operand() for _ in range(n)]
        for read in reads:
            _flatlog.note(read, "remembered", True)

        def release():
            for i in range(n):
                reads[i] = None
        return release

    assert_scaling(prepare, 512, fresh=True)


def test_attribution_and_measurement_scaling(measurements):
    # Increase the number of distinct operands and events together. A linear
    # search for a note or copying all accumulated totals would be quadratic.
    def prepare(n):
        reads = [Operand() for _ in range(n)]

        def run():
            with _flatlog.command("outer", reads[0]):
                for read in reads:
                    _flatlog.note(read, "accepted", remember=True)
                    ticket = _flatlog.start(read)
                    _flatlog._finish(ticket, 1, 4, 128, .125, 12.125)
            measurements.clear()
        return run

    assert_scaling(prepare, 256)
