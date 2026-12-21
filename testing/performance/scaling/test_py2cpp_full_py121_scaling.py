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
"""The timing guards of ``testing/unit/test_py2cpp_full_py121.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import cppnets

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py121 as unit  # noqa: E402

pytestmark = unit.pytestmark


def rank_call(n):
    groups = n // 2 + 1
    roots = (np.arange(n, dtype=np.int64) * 7919) % groups
    fresh = (np.arange(n, dtype=np.int64) * 104729) % groups
    result = cppnets._first_ring_order(n, roots, fresh, groups)
    assert len(result) == groups
    return lambda: cppnets._first_ring_order(n, roots, fresh, groups)


def carry_call(n):
    nets = n // 2 + 1
    rename = (np.arange(n, dtype=np.int64) * 7919) % nets
    layers = {k: (np.arange(n, dtype=np.int64) % 101, np.arange(n, dtype=np.int64) % 103, True) for k in range(4)}
    assert len(cppnets._carried_totals(dict(layers), rename, nets, set(layers))) == 4
    return lambda: cppnets._carried_totals(dict(layers), rename, nets, set(layers))


def gather_call(n):
    rename = (np.arange(n, dtype=np.int64) * 7919) % (n // 2 + 1)
    rings = {k: {"net": np.arange(n, dtype=np.int64) % n, "area": k} for k in range(4)}
    assert len(cppnets._renamed_rings(rings, rename)) == 4
    return lambda: cppnets._renamed_rings(rings, rename)


@pytest.mark.parametrize("prepare", [rank_call, carry_call, gather_call], ids=["rank", "carry", "gather"])
def test_extension_column_kernels_scale_linearly(prepare):
    assert_scaling(prepare, 8192)
