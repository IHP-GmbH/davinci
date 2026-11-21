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
"""The probe: ONE test that says whether the GPU is there and works.

``testing/gpu_checks.py`` RUNS THIS ALONE, BEFORE THE DEVICE SUITE. That
OpenCL lists a GPU says a device is CLAIMED, not that it works: a driver
in an error state lists one and fails on the first allocation, and a suite
of forty thousand tests run against such a device reports thousands of
failures that say nothing about the engine. So the device is asked to do
one piece of work end to end, through the engine's own OpenCL lane --
the edges uploaded into device buffers, the kernels run, the queue
finished and the rows read back -- and only when that answer is right
does the suite run.

HOW IT FAILS. The root conftest sets the lane up on the run's GPU
(``testing/_gpulane.py``); a selector that names no device
(``DAVINCI_OPENCL_DEVICE=9:9``) or a lane that will not build stops the
run there, as a usage error. Past that, this test fails when the lane
declines the check, hands its subjects back to the CPU, cannot read its
rows back (``DAVINCI_LANE_FAIL_READ_BACK=1`` forces that), or answers rows
other than the CPU kernels'.

WHAT IT DOES NOT PROVE. That the engine's commands use the device: that is
the suite's job, under the run-wide device trace. This is the
precondition for asking that question.
"""

import numpy as np

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _cppgpu, _kernel
from davinci.settings import settings

#: Boxes per side of the probe's grid: GRID**2 boxes, 4 edges each.
GRID = 48
#: Box side and pitch in dbu (1 nm): neighbours stand 50 dbu apart.
SIDE, PITCH = 100, 150


def _grid(path):
    """Write a GRID x GRID grid of boxes 50 dbu apart on layer 1/0.

    Parameters
    ----------
    path : str
        Where the GDS goes.

    Returns
    -------
    str
        The path.
    """
    body = b"".join(
        g.boundary(1, 0, [(x, y), (x, y + SIDE), (x + SIDE, y + SIDE), (x + SIDE, y)])
        for x in range(0, GRID * PITCH, PITCH)        # loop-ok: fixture
        for y in range(0, GRID * PITCH, PITCH))       # loop-ok: fixture
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _rows(layer):
    """An edge-pair layer's rows as one sorted integer array.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The answer.

    Returns
    -------
    numpy.ndarray
        ``(rows, 8)`` int64, the two edges of each pair, rows sorted.
    """
    a = layer.edge_pair_array
    rows = np.stack([np.asarray(c, dtype=np.int64) for c in (    # loop-ok: eight columns
        a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)], axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def test_the_gpu_answers(on_the_gpu, tmp_path):
    """Upload, compute, synchronise and read back on the GPU, through the lane.

    Parameters
    ----------
    on_the_gpu : str
        The lane's device; the fixture asserted it is a GPU.
    tmp_path : pathlib.Path
        Where the grid is written.
    """
    path = _grid(str(tmp_path / "probe.gds"))
    before = settings.device, settings.gpu_distance_min_edges
    lane0, route0 = _kernel.lane_counters(), sum(_cppgpu.device_counts().values())
    try:
        settings.device, settings.gpu_distance_min_edges = "gpu", 1
        on_gpu = _rows(davinci.Layout(path).read_layer(1, 0).space(0.06))
        lane1, route1 = _kernel.lane_counters(), sum(_cppgpu.device_counts().values())
        settings.device = "cpu"
        on_cpu = _rows(davinci.Layout(path).read_layer(1, 0).space(0.06))
    finally:
        settings.device, settings.gpu_distance_min_edges = before
    moved = {key: lane1[key] - lane0[key] for key in lane0}
    assert moved["calls"] == 1 and route1 - route0 == 1, (
        f"the GPU ({on_the_gpu}) did not answer the check: {moved}; {_kernel.lane_choice()}")
    assert moved["declined"] == 0 and moved["read_back_failures"] == 0, moved
    assert moved["host_subjects"] == 0, f"the GPU handed subjects back to the CPU: {moved}"
    assert moved["rejected_answers"] == 0, f"the GPU's rows failed validation: {moved}"
    # every neighbour pair of the grid, once: (GRID - 1) gaps per row and
    # column, both axes; the diagonal neighbours stand 70.7 dbu apart
    assert len(on_cpu) == 2 * GRID * (GRID - 1)
    assert moved["device_markers"] == len(on_cpu)
    assert np.array_equal(on_gpu, on_cpu)
