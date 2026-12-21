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
"""The timing guards of ``testing/unit/test_py2cpp_full_py044.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.arrays import EdgePairArray

from test_py2cpp_full_py042_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py042 import read, rectangle  # noqa: E402
import test_py2cpp_full_py044 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark
table = unit.table


def test_boolean_dispatch_scaling(tmp_path, monkeypatch):
    from davinci import cpproute

    _, layer = read(tmp_path / "dispatch.gds", [rectangle()])
    view = hier.hier_view(layer)
    monkeypatch.setattr(cover, "placed_partner_answer", lambda *args: None)
    monkeypatch.setattr(cpproute, "region_of", lambda other: other)
    monkeypatch.setattr(type(view), "_hier_disjoint", lambda self, other: None)
    monkeypatch.setattr(type(view), "_hier_partial", lambda self, other, op, region: self)

    def prepare(n):
        def dispatch():
            for _ in range(n):
                hier.hier_boolean(view, layer, "and")
        return dispatch
    scaling(prepare, 1000)


@pytest.mark.parametrize("what", ["placement", "pairs"])
def test_table_scaling(what):
    def prepare(n):
        if what == "placement":
            records = table(np.arange(n) // 2, owned=True)
            return lambda: hier._untied(records)
        # The input uses the same CPU pair owner as a distance-check answer.
        a = _kernel.port_p3_constant(n * 4, 12, _owned=True)
        b = _kernel.port_p3_constant(n * 4, -5, _owned=True)
        array = EdgePairArray._from_native(_kernel._p3_marker_pairs(a, b, False))
        layer = SimpleNamespace(edge_pair_array=array)
        return lambda: hier._pair_columns(layer, _native=True)
    scaling(prepare, 8000 if what == "placement" else 64000)
