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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy41.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy41 as unit  # noqa: E402

_cpu = unit._cpu
_label_layout = unit._label_layout
_scaling_inputs = unit._scaling_inputs
pytestmark = unit.pytestmark


@pytest.mark.parametrize("name", [
    "audited_filter", "audited_ratio", "audited_lengths_any", "window_mask", "square_rings", "grids_aligned",
    "filter", "cell_frame_total", "relation", "grid", "merged_corners", "corners", "combine", "complement",
    "checked", "agreed"])
def test_scaling(name):
    """Time each entry point independently so cheap commands cannot hide a regression."""
    def prepare(n):
        return partial(getattr(kernel, "port_p3_" + name), *_scaling_inputs(name, n))

    assert_scaling(prepare, 512)


@pytest.mark.parametrize("name", ["markers", "index", "projection", "variant"])
def test_handle_consumer_scaling(name, tmp_path):
    """Measure the native row validation, pair transpose and hierarchy projection separately."""
    from davinci._core import _p3_project_labels
    from davinci.placement import layout_tree

    @contextmanager
    def prepare(n):
        rows = np.arange(n, dtype=np.int64)
        if name == "markers":
            coords = kernel.port_p3_grid(*_scaling_inputs("grid", n), _owned=True)
            command = partial(kernel._p3_marker_pairs, coords, coords, False)
        elif name == "index":
            checked = kernel.port_p3_checked(n, rows, _owned=True)
            command = partial(kernel._p3_select_index, checked, n)
        elif name == "variant":
            command = partial(kernel._p3_variant_constant, n, 9)
        else:
            layout = _label_layout(tmp_path, n)
            labels = layout.read_labels(27, 0)
            array = labels.text_array
            points = kernel.port_p3_points(array.x, array.y, array.cell_trans_id, [0], _owned=True)
            command = partial(_p3_project_labels, layout_tree(labels._layout), points)
        yield command

    assert_scaling(prepare, 512)
