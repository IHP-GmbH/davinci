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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy16.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy16 as unit  # noqa: E402

OPS = unit.OPS
_cached_router = unit._cached_router
_forms = unit._forms
profile = unit.profile
router = unit.router


def _scaled_call(router, method, n):
    values = np.arange(n, dtype=np.int64)
    grid = (values % 64).reshape(-1, 4)
    args = {
        "sort_keys": (values[::-1],), "exclusive_scan": (values,), "reduce": (values,),
        "segmented_sum": (np.arange(n + 1), values.astype(np.uint32), values),
        "connected_components": (n, values.astype(np.uint32)), "window_sum_2d": (grid, (2, 2), (2, 1)),
        "orientation_signs": (grid.astype(np.int32), grid[:, :2].astype(np.int32)),
        "arg_sort": (grid,), "dense_gemm": (grid, np.ones((4, 1))),
        "npu_window_sum_exact": (grid, (2, 2), (2, 1)),
    }
    if method == "text_list":
        names, empty = ["雪"] * n, np.empty(0, np.int64)
        return lambda: _kernel.port_p5_take_texts(names, empty)
    call = _kernel.npu_window_sum_exact if method == "npu_window_sum_exact" else getattr(router, method)
    selected = args[method]
    return lambda: call(*selected)


@pytest.mark.parametrize("method", OPS + ("text_list", "npu_window_sum_exact"))
def test_column_scaling(router, method):
    assert_scaling(lambda n: _scaled_call(router, method, n), 8192)


def test_forms_scaling(profile, tmp_path):
    """Ten times as many cached CPU forms traverse the same registry and serializer."""
    def prepare(n):
        router = _cached_router(profile, tmp_path / f"forms-{n}.json", n)
        assert router.forms(lane=False) == _forms(False, n)
        return lambda: router.forms(lane=False)

    assert_scaling(prepare, 8)
