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
"""The work the OpenCL lane takes runs in the lane, and answers the CPU's rows.

THE RULE: a GPU run computes on the C++ route, on the host, except two
operations the route hands to its OpenCL device lane
(``src/kernel/checks/lane/lane.hpp``):

* a one-layer distance check (``space``, ``isolated``: the "self" pool)
  whose merged operand holds at least ``settings.gpu_distance_min_edges``
  edges -- on a flat layer one lane call per check, on a hierarchical one
  the pass's problems of at least that many edges in one call;
* the net extraction's joins (``Connectivity.nets``), the stack uploaded
  once and each join's touching ring pairs found on the device.

What re-running the suite on the GPU cannot show, shown here, for each of
them: the lane answered the call (its counters, ``_kernel.lane_counters``,
and the route's, ``_cppgpu.device_counts``), it declined nothing and
handed no subject back, and its answer equals the CPU kernels' answer
exactly -- the same rows, compared as sorted integer arrays, from a CPU
run of the same command in the same process. Below the threshold, a
two-layer check and a CPU run, the lane is not asked, and the counters say
so.
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _cppgpu, _kernel
from davinci.settings import settings

#: Boxes per side of the flat grid: GRID**2 boxes, 4 edges each.
GRID = 160
#: Box side and pitch in dbu (1 nm): neighbours stand 50 dbu apart.
SIDE, PITCH = 100, 150
#: The threshold the tests set: between half and all of the grid's edges.
THRESHOLD = 3 * GRID * GRID


def _box(x, y, w=SIDE, h=SIDE):
    """One box as a ring's four corners, clockwise from its lower left.

    Returns
    -------
    list of tuple
        The corners.
    """
    return [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """A flat GRID x GRID grid of boxes 50 dbu apart on 1/0, and a frame on 2/0.

    Returns
    -------
    str
        The file's path.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    # layer 2: a bar right of every column, 10 dbu from it and 35 dbu from
    # the next column, for a two-layer check of 20 dbu
    body += b"".join(g.boundary(2, 0, _box(x + SIDE + 10, 0, 5, span))
                     for x in range(0, span, PITCH))          # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devdist") / "grid.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


@pytest.fixture(scope="module")
def tiled(tmp_path_factory):
    """A hierarchical grid: a 16 x 16 tile of boxes, arrayed 8 x 8.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    The tiles abut at the box pitch, so the pairs across a tile boundary
    are the pass's context problems and those inside a tile its cell
    problems -- the deep route's distance pass answers both.
    """
    tile = 16 * PITCH
    cell = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, tile, PITCH)            # loop-ok: fixture
                    for y in range(0, tile, PITCH))           # loop-ok: fixture
    top = g.aref("TILE", 0, 0, 8, 8, tile, tile)
    path = str(tmp_path_factory.mktemp("devdist") / "tiled.gds")
    return _layoutgen.write(path, g.library(
        g.structure("TILE", cell) + g.structure("TOP", top)))


@pytest.fixture()
def gpu_run(on_the_gpu):
    """A GPU run at the test's threshold; device and threshold restored after.

    Yields
    ------
    str
        The lane's device.
    """
    before = settings.device, settings.gpu_distance_min_edges
    yield on_the_gpu
    settings.device, settings.gpu_distance_min_edges = before


def _rows(layer):
    """An edge-pair layer's rows as one sorted integer array.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The answer.

    Returns
    -------
    numpy.ndarray
        ``(rows, 8)`` int64: the two edges of each pair, rows sorted.
    """
    a = layer.edge_pair_array
    rows = np.stack([np.asarray(c, dtype=np.int64) for c in (    # loop-ok: eight columns
        a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)], axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def _measured(device, threshold, command):
    """Run one command at one device and threshold, with the counters around it.

    Parameters
    ----------
    device : str
        ``"gpu"`` or ``"cpu"``.
    threshold : int or None
        ``settings.gpu_distance_min_edges``.
    command : callable
        ``command() -> answer``; reads its layout itself.

    Returns
    -------
    tuple
        ``(answer, lane, route, fallback)``: the lane's counters' growth,
        the route's per-command lane calls' growth and its per-command
        host answers' growth.
    """
    settings.device, settings.gpu_distance_min_edges = device, threshold
    lane0 = _kernel.lane_counters()
    route0, fall0 = _cppgpu.device_counts(), _cppgpu.fallback_counts()
    answer = command()
    lane1 = _kernel.lane_counters()
    route1, fall1 = _cppgpu.device_counts(), _cppgpu.fallback_counts()
    lane = {key: lane1[key] - lane0[key] for key in lane0}
    route = {k: v - route0.get(k, 0) for k, v in route1.items() if v != route0.get(k, 0)}
    fallback = {k: v - fall0.get(k, 0) for k, v in fall1.items() if v != fall0.get(k, 0)}
    return answer, lane, route, fallback


def _assert_on_the_lane(lane, device):
    """The lane answered every subject of the calls it took, cleanly.

    Parameters
    ----------
    lane : dict
        The lane counters' growth.
    device : str
        The lane's device, for the message.
    """
    assert lane["calls"] >= 1, f"the lane ({device}) answered nothing: {lane}"
    assert lane["declined"] == 0 and lane["read_back_failures"] == 0, lane
    assert lane["rejected_answers"] == 0, lane
    assert lane["device_markers"] > 0, lane


@pytest.mark.parametrize("check", ["space", "isolated"])
def test_a_large_check_runs_on_the_lane(gpu_run, grid, check):
    def command():
        return _rows(getattr(davinci.Layout(grid).read_layer(1, 0), check)(0.06))

    on_gpu, lane, route, fallback = _measured("gpu", THRESHOLD, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", THRESHOLD, command)
    _assert_on_the_lane(lane, gpu_run)
    assert lane["calls"] == 1 and route == {check: 1} and fallback == {}
    assert lane["host_subjects"] == 0 and lane["device_markers"] == len(on_cpu)
    assert idle["calls"] == idle["declined"] == 0
    # every neighbour pair of the grid, once
    assert len(on_cpu) == 2 * GRID * (GRID - 1)
    assert np.array_equal(on_gpu, on_cpu)


#: Options of a space check the lane implements, each as the deck writes it.
OPTIONS = {
    "square": lambda: (davinci.square,),
    "projection": lambda: (davinci.projection,),
    "projection_limits": lambda: (davinci.projection_limits(0.05, 0.2),),
    "angle_limit": lambda: (davinci.angle_limit(80.0),),
    "transparent": lambda: (davinci.transparent,),
}


@pytest.mark.parametrize("option", sorted(OPTIONS))
def test_the_options_of_a_space_check(gpu_run, grid, option):
    """Every option the lane implements answers the CPU's rows on the GPU."""
    def command():
        layer = davinci.Layout(grid).read_layer(1, 0)
        return _rows(layer.space(0.06, *OPTIONS[option]()))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, _idle, _route, _fallback = _measured("cpu", 1, command)
    _assert_on_the_lane(lane, gpu_run)
    assert len(on_cpu) > 0 and np.array_equal(on_gpu, on_cpu)


def test_a_small_check_stays_in_cpp(gpu_run, grid):
    def command():
        return _rows(davinci.Layout(grid).read_layer(1, 0).space(0.06))

    on_gpu, lane, route, fallback = _measured("gpu", 4 * GRID * GRID + 1, command)
    on_cpu, _lane, _route, _fallback = _measured("cpu", None, command)
    assert lane["calls"] == lane["declined"] == 0 and route == {} and fallback == {}
    assert np.array_equal(on_gpu, on_cpu)


def test_no_threshold_never_asks_the_lane(gpu_run, grid):
    def command():
        return _rows(davinci.Layout(grid).read_layer(1, 0).space(0.06))

    _answer, lane, route, fallback = _measured("gpu", None, command)
    assert lane["calls"] == lane["declined"] == 0 and route == {} and fallback == {}


def test_a_two_layer_check_is_answered_on_the_host(gpu_run, grid):
    """Not on the lane yet: asked of the device, answered by the C++ kernels, counted."""
    def command():
        layout = davinci.Layout(grid)
        return _rows(layout.read_layer(1, 0).separation(layout.read_layer(2, 0), 0.02))

    on_gpu, lane, route, fallback = _measured("gpu", 1, command)
    on_cpu, _lane, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == 0 and route == {}
    assert sum(fallback.values()) == 1, fallback
    # every box's right edge against the bar beside it
    assert len(on_cpu) == GRID * GRID and np.array_equal(on_gpu, on_cpu)


def test_the_hierarchical_pass_runs_its_problems_on_the_lane(gpu_run, tiled, monkeypatch):
    from davinci import _cpphier

    # the read router keeps a layer this small flat (F_SMALL flat rows)
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)

    def command():
        return _rows(davinci.Layout(tiled).read_layer(1, 0).space(0.06))

    passes = _cpphier.route_counts()["hier"].get("space", 0)
    on_gpu, lane, route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    # both runs took the hierarchical pass, not a flattened layer
    assert _cpphier.route_counts()["hier"].get("space", 0) == passes + 2
    _assert_on_the_lane(lane, gpu_run)
    assert route.get("space", 0) == 1 and idle["calls"] == 0
    side = 16 * 8
    assert len(on_cpu) == 2 * side * (side - 1)
    assert np.array_equal(on_gpu, on_cpu)


def _canonical(labels):
    """Net labels renumbered by first appearance, so two partitions compare equal.

    Parameters
    ----------
    labels : array_like
        One net id per row.

    Returns
    -------
    numpy.ndarray
        int64 labels 0, 1, ... in order of first appearance.
    """
    labels = np.asarray(labels, dtype=np.int64)
    _values, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse]


@pytest.fixture(scope="module")
def straps(tmp_path_factory):
    """Boxes on 1/0 and straps on 2/0 joining every other row of them.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    120 x 120 boxes and 60 straps: about 14,500 rings, past the size from
    which the lane takes a join.
    """
    n = 120
    body = b"".join(g.boundary(1, 0, _box(x * PITCH, y * PITCH))
                    for x in range(n) for y in range(n))     # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, _box(0, y * PITCH + 40, n * PITCH, 20))
                     for y in range(0, n, 2))                 # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devnets") / "straps.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def test_the_net_joins_run_on_the_lane(gpu_run, straps):
    def command():
        layout = davinci.Layout(straps)
        boxes, bars = layout.read_layer(1, 0), layout.read_layer(2, 0)
        conn = layout.connectivity()
        conn.connect(boxes, bars)
        return _canonical(conn.nets(boxes).net_ids)

    on_gpu, lane, route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["net_joins"] > 0 and route.get("nets", 0) == 1, (lane, route)
    assert lane["rejected_answers"] == 0 and idle["net_joins"] == 0
    # 60 strapped rows of 120 boxes, and 60 rows of single boxes
    assert len(np.unique(on_cpu)) == 60 + 60 * 120
    assert np.array_equal(on_gpu, on_cpu)
