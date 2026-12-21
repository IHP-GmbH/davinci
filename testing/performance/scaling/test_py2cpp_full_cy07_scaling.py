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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy07.py``, moved here: performance, not correctness.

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

from test_py2cpp_full_cy05 import design  # noqa: E402
import test_py2cpp_full_cy07 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def bulk_columns(count):
    """Four-vertex squares, one ring each, built with whole-array operations."""
    steps = np.arange(count + 1, dtype=np.uint64)
    shift = 10 * np.arange(count, dtype=np.int32)[:, None]
    xs = (np.array([0, 100, 100, 0], np.int32)[None, :] + shift).ravel()
    ys = np.tile(np.array([0, 0, 100, 100], np.int32), count)
    return (steps[:-1].astype(np.uint32) % 2, steps, 4 * steps, xs, ys)


def test_scaling_is_linear_between_n_and_10n(tmp_path):
    core = design(tmp_path)

    @contextmanager
    def prepare(count):
        """A report of its own in a folder of its own: adding the same columns again would pile them up."""
        columns = bulk_columns(count)
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        held = [_core.Report(folder / "r.lyrdb", core, "t", 1)]
        try:
            yield lambda: held[0].add_output_arrays("A", "", *columns)
        finally:
            held.clear()
            shutil.rmtree(folder)

    assert_scaling(prepare, 15000, fresh=True)
