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
"""The timing guards of ``testing/unit/test_py2cpp_full_py122.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import cppnets

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py122 as unit  # noqa: E402

pytestmark = unit.pytestmark


def relabel_call(n):
    """Three earlier layers (one renamed, one torn, one forced per copy) and two new ones, ``n`` rows each."""
    rows = n
    copies = 2 * n
    source = (np.arange(copies, dtype=np.int64) * 7919) % rows
    dense = (np.arange(5 * copies, dtype=np.int64) // 3) % (n // 2 + 1)
    cb = [0, copies, 2 * copies, 3 * copies, 4 * copies, 5 * copies]
    old_cb = cb[:4]
    copies_record = dict(cbounds=old_cb, bounds=np.array([0, rows, 2 * rows, 3 * rows], dtype=np.int64),
                         torn_sources={1: source, 2: source})
    labels = [np.arange(rows, dtype=np.int64) % (n // 2 + 1), np.zeros(copies, dtype=np.int64),
              np.zeros(copies, dtype=np.int64)]
    remap = np.arange(n // 2 + 1, dtype=np.int64)
    new = ([None, None], [source, source], [rows, rows], [])
    answer = cppnets._relabelled(labels, copies_record, remap, dense, cb, new, {2})
    assert len(answer[0]) == 5 and answer[1].shape == (5 * rows,)
    return lambda: cppnets._relabelled(labels, copies_record, remap, dense, cb, new, {2})


def test_relabelling_scales_linearly():
    assert_scaling(relabel_call, 4096)
