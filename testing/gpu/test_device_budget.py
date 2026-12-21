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
"""``settings.max_gpu_memory_gb`` bounds the device memory the lane may hold.

THE RULE (G3, the run's resources include the GPU's memory): the lane holds
at most three quarters of a device's memory, and never more than
``settings.max_gpu_memory_gb``; the setting reaches the lane at each request
(``davinci._cppgpu._budget_bytes``, ``_kernel.lane_device_budget``). A check
whose buffers do not fit is declined -- answered whole by the CPU kernels --
and the answer is the CPU's either way.

HOW IT IS SHOWN, on the session's GPU: one distance check large enough for
the lane, run with a ceiling of 1 MiB (the lane declines it, the counters say
so, the rows are the CPU's), then with no ceiling (the lane answers it, the
same rows).
"""

import numpy as np
import pytest

import _gdsgen as g  # pylint: disable=import-error
import _layoutgen  # pylint: disable=import-error

import davinci
from davinci import _kernel
from davinci.settings import settings

SIDE, PITCH, GRID = 100, 150, 64


def _box(x, y):
    """One box as a ring's four corners, clockwise from its lower left.

    Returns
    -------
    list of tuple
        The corners.
    """
    return [(x, y), (x, y + SIDE), (x + SIDE, y + SIDE), (x + SIDE, y)]


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """A GRID x GRID grid of boxes 50 dbu apart on 1/0, as GDS.

    Returns
    -------
    str
        The file's path.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("budget") / "grid.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _rows(layer):
    """An edge-pair layer's rows as one sorted integer array.

    Returns
    -------
    numpy.ndarray
        ``(rows, 8)`` int64, sorted.
    """
    a = layer.edge_pair_array
    rows = np.stack([np.asarray(c, dtype=np.int64) for c in (    # loop-ok: eight columns
        a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)], axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def _space(grid, device, ceiling):
    """One space check at a device and a GPU-memory ceiling, with the lane's counters' growth.

    Returns
    -------
    tuple
        ``(rows, counters' growth)``.
    """
    settings.device, settings.gpu_distance_min_edges, settings.max_gpu_memory_gb = device, 1, ceiling
    before = _kernel.lane_counters()
    rows = _rows(davinci.Layout(grid).read_layer(1, 0).space(0.06))
    after = _kernel.lane_counters()
    return rows, {key: after[key] - before[key] for key in ("calls", "declined")}


def test_the_ceiling_bounds_the_lane(on_the_gpu, grid):
    """1 MiB: declined, the CPU's rows; no ceiling: on the device, the same rows."""
    saved = settings.device, settings.gpu_distance_min_edges, settings.max_gpu_memory_gb
    try:
        on_cpu, _idle = _space(grid, "cpu", None)
        capped, lane = _space(grid, "gpu", 1 / 1024)
        assert _kernel.lane_device_budget() == 1 << 20
        assert lane == {"calls": 0, "declined": 1}, (on_the_gpu, lane)
        free, lane = _space(grid, "gpu", None)
        assert _kernel.lane_device_budget() == 0
        assert lane == {"calls": 1, "declined": 0}, (on_the_gpu, lane)
    finally:
        settings.device, settings.gpu_distance_min_edges, settings.max_gpu_memory_gb = saved
        _kernel.lane_device_budget(0)
    assert len(on_cpu) > 0 and np.array_equal(capped, on_cpu) and np.array_equal(free, on_cpu)


def test_a_negative_ceiling_is_refused():
    """The binding refuses a negative cap and keeps the one in force."""
    with pytest.raises(ValueError, match="0 or positive"):
        _kernel.lane_device_budget(-1)
    assert _kernel.lane_device_budget() == 0
