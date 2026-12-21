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
"""The timing guards of ``testing/unit/test_wave_c1_growth_pixels.py``, moved here: performance, not correctness.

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

import davinci
from hiercorpus.compare import snapshot, kl_snapshot

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c1_growth_pixels as unit  # noqa: E402

_kl_sized = unit._kl_sized
_rings_file = unit._rings_file
_sized_counted = unit._sized_counted
native_route = unit.native_route
pytestmark = unit.pytestmark


def _centres(count):
    return [(1000 * (k % 20), 1000 * (k // 20)) for k in range(count)]


def test_growth_noding_scales_with_the_rings(tmp_path):
    """N against 10N rings: the noding is filed per cell, not per pair.

    The shared scaling guard on the C++ route's whole sizing (the layer is read and sized once before
    the timed calls); both answers at 40 and 400 rings are checked against the reference.
    """
    for count in (40, 400):
        path = _rings_file(tmp_path / f"rings{count}.gds", _centres(count))
        a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
        got = _sized_counted(a, 0.017)
        assert snapshot(got, properties=False, merged=True) == \
            kl_snapshot(_kl_sized(path, 17), merged=True)

    @contextmanager
    def prepare(count):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            path = _rings_file(folder / "rings.gds", _centres(count))
            a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
            a.sized(0.017)
            yield lambda: _sized_counted(a, 0.017)
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 40, cached=True)
