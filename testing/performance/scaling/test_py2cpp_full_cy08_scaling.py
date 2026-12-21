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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy08.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from davinci import _core

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy08 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def square_layer(count, dtype=np.int32):
    shift = (10 * np.arange(count, dtype=dtype))[:, None]
    x = (np.array([0, 100, 100, 0], dtype)[None, :] + shift).ravel()
    return x, np.tile(np.array([0, 0, 100, 100], dtype), count), np.full(count, 4, np.int64)


def test_oasis_scaling_is_linear_between_n_and_10n(tmp_path):
    @contextmanager
    def prepare(count):
        columns = square_layer(count)
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            yield lambda: _core.write_oasis_native(str(folder / "s.oas"), "TOP", 1000, [(1, 0, *columns)], 1)
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 100000, cached=False)
