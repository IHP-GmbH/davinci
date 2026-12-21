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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp03.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci._command_bodies import labels
from davinci.arrays import TextArray

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_sp03 as unit  # noqa: E402

read = unit.read


def test_native_column_import_scales():
    def prepare(n):
        x = np.arange(n, dtype=np.int32)
        ids = np.zeros(n, np.uint32)
        return lambda: TextArray(ids, x, x[::-1], list)

    assert_scaling(prepare, 98_304)


@pytest.mark.parametrize("export", [False, True])
def test_reference_gather_scales(tmp_path, export):
    def prepare(n):
        layer = read(tmp_path, gds.text(5, 0, 0, 0, "bus") * n)
        selected = layer.select(np.arange(n, dtype=np.int64))
        return (lambda: selected.text_array.text) if export else (lambda: labels.label_rows(selected, "b*", True))

    assert_scaling(prepare, 16_384)


@pytest.mark.parametrize("public,glob", [(False, False), (False, True), (True, False), (True, True)])
def test_matching_scales(tmp_path, public, glob):
    record = gds.text(5, 0, 0, 0, "north_power")

    def prepare(n):
        layer = read(tmp_path, record * n)
        if public:
            assert len(layer.text_array.text) == n
        return lambda: labels.label_rows(layer, "n*[er]" if glob else "north_power", glob)

    assert_scaling(prepare, 32_768)
