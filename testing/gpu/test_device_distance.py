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
* a two-layer distance check (``separation``, ``enclosing``, ``overlap``,
  ``enclosed``) whose two merged operands hold at least that many edges
  together, and an own-polygon one (``width``, ``notch``) -- each under the
  options the deck writes (the metric, the projection and angle forms);
* the net extraction's joins (``Connectivity.nets``), the stack uploaded
  once and each join's touching ring pairs found on the device.

What re-running the suite on the GPU cannot show, shown here, for each of
them: the lane answered the call (its counters, ``_kernel.lane_counters``,
and the route's, ``_cppgpu.device_counts``), it declined nothing and
handed no subject back, and its answer equals the CPU kernels' answer
exactly -- the same rows, compared as sorted integer arrays, from a CPU
run of the same command in the same process. Below the threshold and on a
CPU run the lane is not asked, and the counters say so.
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


@pytest.mark.parametrize("check", ["space", "isolated"])
@pytest.mark.parametrize("option", sorted(OPTIONS))
def test_the_options_of_a_space_check(gpu_run, grid, option, check):
    """Every option the lane implements answers the CPU's rows on the GPU, for space and isolated."""
    def command():
        layer = davinci.Layout(grid).read_layer(1, 0)
        return _rows(getattr(layer, check)(0.06, *OPTIONS[option]()))

    on_gpu, lane, route, _fallback = _measured("gpu", 1, command)
    on_cpu, _idle, _route, _fallback = _measured("cpu", 1, command)
    _assert_on_the_lane(lane, gpu_run)
    assert route == {check: 1}, (check, option, route)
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


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    """The grid's boxes on 1/0, each on a plate on 3/0: 10 dbu of plate left of it, 30 elsewhere.

    Returns
    -------
    str
        The file's path.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y)) + g.boundary(3, 0, _box(x - 10, y - 30, SIDE + 40, SIDE + 60))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devdist") / "plates.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


#: The two-layer commands the lane takes, each on its scene: (fixture, call, rows at least).
TWO_LAYER = {
    # every box's right edge against the bar beside it
    "separation": ("grid", lambda lay: lay.read_layer(1, 0).separation(lay.read_layer(2, 0), 0.02), GRID * GRID),
    # every plate's left margin, at least
    "enclosing": ("plates", lambda lay: lay.read_layer(3, 0).enclosing(lay.read_layer(1, 0), 0.02), GRID * GRID),
    # a box overlaps its plate by its whole width
    "overlap": ("plates", lambda lay: lay.read_layer(1, 0).overlap(lay.read_layer(3, 0), 0.12), 0),
    # every box's left edge, 10 dbu inside its plate: the box's view of the plate's margin
    "enclosed": ("plates", lambda lay: lay.read_layer(1, 0).enclosed(lay.read_layer(3, 0), 0.02), GRID * GRID),
}


@pytest.mark.parametrize("command_name", sorted(TWO_LAYER))
def test_a_two_layer_check_runs_on_the_lane(gpu_run, command_name, request):
    """A two-layer check (separation, enclosing, overlap) is the lane's, and answers the CPU's rows."""
    fixture, call, count = TWO_LAYER[command_name]
    path = request.getfixturevalue(fixture)

    def command():
        return _rows(call(davinci.Layout(path)))

    on_gpu, lane, route, fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == lane["two_layer_calls"] == 1, (lane, gpu_run)
    assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, lane
    assert sum(route.values()) == 1 and fallback == {}, (route, fallback)
    assert idle["calls"] == idle["declined"] == 0
    assert lane["device_markers"] == len(on_cpu) >= count
    assert np.array_equal(on_gpu, on_cpu)


def test_a_width_check_runs_on_the_lane(gpu_run, grid):
    """An own-polygon check (width) is the lane's, and answers the CPU's rows."""
    def command():
        return _rows(davinci.Layout(grid).read_layer(1, 0).width(0.12))

    on_gpu, lane, route, fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == lane["own_polygon_calls"] == 1, (lane, gpu_run)
    assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, lane
    assert route == {"width": 1} and fallback == {}, (route, fallback)
    assert idle["calls"] == idle["declined"] == 0
    # every box is 100 dbu wide and tall: both of its widths
    assert lane["device_markers"] == len(on_cpu) == 2 * GRID * GRID
    assert np.array_equal(on_gpu, on_cpu)


#: The options a two-layer or an own-polygon check takes, each as the deck writes it
#: (``transparent`` belongs to the one-layer checks).
PAIR_OPTIONS = ["angle_limit", "projection", "projection_limits", "square"]


@pytest.mark.parametrize("option", PAIR_OPTIONS)
def test_the_options_of_a_two_layer_check(gpu_run, grid, option):
    """A separation under each option is the lane's and answers the CPU's rows on the GPU."""
    def command():
        layout = davinci.Layout(grid)
        return _rows(layout.read_layer(1, 0).separation(layout.read_layer(2, 0), 0.02, *OPTIONS[option]()))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, _idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == lane["two_layer_calls"] == 1, (option, lane, gpu_run)
    assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, lane
    assert len(on_cpu) >= GRID * GRID and np.array_equal(on_gpu, on_cpu)


@pytest.mark.parametrize("option", PAIR_OPTIONS)
def test_the_options_of_a_width_check(gpu_run, grid, option):
    """A width under each option is the lane's and answers the CPU's rows on the GPU."""
    def command():
        return _rows(davinci.Layout(grid).read_layer(1, 0).width(0.12, *OPTIONS[option]()))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, _idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == lane["own_polygon_calls"] == 1, (option, lane, gpu_run)
    assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, lane
    assert len(on_cpu) >= GRID * GRID and np.array_equal(on_gpu, on_cpu)


@pytest.fixture(scope="module")
def notched(tmp_path_factory):
    """The grid's boxes as U shapes: a slot 20 dbu wide and 60 deep cut into each from the top.

    Returns
    -------
    str
        The file's path.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, [(x, y), (x + SIDE, y), (x + SIDE, y + SIDE), (x + 60, y + SIDE), (x + 60, y + 40),
                                      (x + 40, y + 40), (x + 40, y + SIDE), (x, y + SIDE)])
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devdist") / "notched.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def test_a_notch_check_runs_on_the_lane(gpu_run, notched):
    """An own-polygon notch check is the lane's: every slot's two sides, the CPU's rows."""
    def command():
        return _rows(davinci.Layout(notched).read_layer(1, 0).notch(0.06))

    on_gpu, lane, route, fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["calls"] == lane["own_polygon_calls"] == 1, (lane, gpu_run)
    assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, lane
    assert route == {"notch": 1} and fallback == {}, (route, fallback)
    assert idle["calls"] == idle["declined"] == 0
    # one slot a polygon, its two sides 20 dbu apart
    assert lane["device_markers"] == len(on_cpu) == GRID * GRID
    assert np.array_equal(on_gpu, on_cpu)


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


@pytest.fixture(scope="module")
def mirrored(tmp_path_factory):
    """The 16 x 16 tile placed twice: as it is, and mirrored about the x axis beside it.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    A cell placed in more than one orientation, or in a turned or mirrored
    one, keeps its deep problems on the host: the device settles a
    one-polygon marker's leading part in the layout's frame, the CPU
    pipeline in the placement's, so the answer could differ in which part
    leads -- the host answers, with the same rows as a CPU run.
    """
    tile = 16 * PITCH
    cell = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, tile, PITCH)            # loop-ok: fixture
                    for y in range(0, tile, PITCH))           # loop-ok: fixture
    top = g.sref("TILE", 0, 0) + g.sref("TILE", 2 * tile, tile, reflect=True)
    path = str(tmp_path_factory.mktemp("devdist") / "mirrored.gds")
    return _layoutgen.write(path, g.library(g.structure("TILE", cell) + g.structure("TOP", top)))


def test_a_mirrored_placement_keeps_its_problems_on_the_host(gpu_run, mirrored, monkeypatch):
    """A cell placed as it is and mirrored: the pass answers on the host, the rows a CPU run's."""
    from davinci import _cpphier

    # the read router keeps a layer this small flat (F_SMALL flat rows) and flattens a cell
    # placed fewer than MIN_REUSE times: both lowered, so the two placements stay a deep layer
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)

    def command():
        return _rows(davinci.Layout(mirrored).read_layer(1, 0).space(0.06))

    passes = _cpphier.route_counts()["hier"].get("space", 0)
    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert _cpphier.route_counts()["hier"].get("space", 0) == passes + 2
    assert lane["device_markers"] == 0 and lane["rejected_answers"] == 0, (lane, gpu_run)
    assert idle["calls"] == 0
    # each tile's own neighbour pairs, twice
    assert len(on_cpu) == 2 * (2 * 16 * (16 - 1))
    assert np.array_equal(on_gpu, on_cpu)


@pytest.fixture(scope="module")
def tiled_plates(tmp_path_factory):
    """The tiled grid's boxes on 1/0, each on a plate on 3/0 (10 dbu of plate left of it, 30
    elsewhere), the 16 x 16 tile arrayed 8 x 8.

    Returns
    -------
    str
        The file's path.
    """
    tile = 16 * PITCH
    cell = b"".join(g.boundary(1, 0, _box(x, y)) + g.boundary(3, 0, _box(x - 10, y - 30, SIDE + 40, SIDE + 60))
                    for x in range(0, tile, PITCH)            # loop-ok: fixture
                    for y in range(0, tile, PITCH))           # loop-ok: fixture
    top = g.aref("TILE", 0, 0, 8, 8, tile, tile)
    path = str(tmp_path_factory.mktemp("devdist") / "tiled_plates.gds")
    return _layoutgen.write(path, g.library(g.structure("TILE", cell) + g.structure("TOP", top)))


def test_the_hierarchical_enclosed_pass_runs_its_problems_on_the_lane(gpu_run, tiled_plates, monkeypatch):
    """Deep mode's two-layer pass (enclosed): its problems are two-layer lane calls, the CPU's rows."""
    from davinci import _cpphier

    # the read router keeps a layer this small flat (F_SMALL flat rows)
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)

    def command():
        layout = davinci.Layout(tiled_plates)
        return _rows(layout.read_layer(1, 0).enclosed(layout.read_layer(3, 0), 0.02))

    passes = _cpphier.route_counts()["hier"].get("enclosed", 0)
    on_gpu, lane, route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    # both runs took the hierarchical pass, not a flattened layer
    assert _cpphier.route_counts()["hier"].get("enclosed", 0) == passes + 2
    assert lane["two_layer_calls"] >= 1 and lane["declined"] == lane["rejected_answers"] == 0, lane
    assert route.get("enclosed", 0) == 1 and idle["calls"] == 0, (route, idle)
    # every box's left margin, once
    side = 16 * 8
    assert len(on_cpu) == side * side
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


@pytest.mark.parametrize("constraint, count", [("props_eq", 60 * 119), ("props_ne", 120 * 119 + 60 * 119)])
def test_a_net_constrained_space_runs_on_the_lane(gpu_run, straps, constraint, count):
    """A space between nets answers under props_eq / props_ne is the lane's, and the CPU's rows.

    The strapped rows are one net each and every other box its own: props_eq
    pairs the strapped rows' neighbours, props_ne every other neighbour pair.
    """
    def command():
        layout = davinci.Layout(straps)
        boxes, bars = layout.read_layer(1, 0), layout.read_layer(2, 0)
        conn = layout.connectivity()
        conn.connect(boxes, bars)
        return _rows(conn.nets(boxes).space(0.06, prop_constraint=getattr(davinci, constraint)))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["net_check_calls"] == 1, (lane, gpu_run)
    assert lane["rejected_answers"] == lane["read_back_failures"] == lane["host_subjects"] == 0, lane
    assert idle["net_check_calls"] == idle["calls"] == 0, idle
    assert lane["device_markers"] == len(on_cpu) == count
    assert np.array_equal(on_gpu, on_cpu)


@pytest.fixture(scope="module")
def bridged(tmp_path_factory):
    """The grid's boxes on 1/0 and bars on 2/0, and on 4/0 a via joining box and bar in every even column.

    Returns
    -------
    str
        The file's path.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, _box(x + SIDE + 10, 0, 5, span))
                     for x in range(0, span, PITCH))          # loop-ok: fixture
    body += b"".join(g.boundary(4, 0, _box(x + SIDE - 5, y + 40, 25, 20))
                     for x in range(0, span, 2 * PITCH)       # loop-ok: fixture
                     for y in range(0, span, PITCH))          # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devnets") / "bridged.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


@pytest.mark.parametrize("constraint", ["props_eq", "props_ne"])
def test_a_net_constrained_separation_runs_on_the_lane(gpu_run, bridged, constraint):
    """A separation between two nets answers under a constraint is the lane's, the CPU's rows.

    An even column's boxes and its bar are one net, an odd column's boxes and
    bar each their own: props_eq pairs the even columns' boxes with their
    bars, props_ne the odd columns'.
    """
    def command():
        layout = davinci.Layout(bridged)
        boxes, bars, vias = (layout.read_layer(n, 0) for n in (1, 2, 4))  # loop-ok: three layers
        conn = layout.connectivity()
        conn.connect(boxes, vias)
        conn.connect(vias, bars)
        return _rows(conn.nets(boxes).separation(conn.nets(bars), 0.02,
                                                 prop_constraint=getattr(davinci, constraint)))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["net_check_calls"] == lane["two_layer_calls"] == 1, (lane, gpu_run)
    assert lane["rejected_answers"] == lane["read_back_failures"] == lane["host_subjects"] == 0, lane
    assert idle["net_check_calls"] == idle["calls"] == 0, idle
    assert lane["device_markers"] == len(on_cpu) == GRID * GRID // 2
    assert np.array_equal(on_gpu, on_cpu)


@pytest.fixture(scope="module")
def gated_straps(tmp_path_factory):
    """The straps scene, and on 3/0 a 20 x 20 gate inside every seventh box.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    A strapped row is one net of 120 boxes (1.2 million dbu^2 of metal) over
    about 17 gates; every other box is a net of its own (10,000 dbu^2), under
    a gate or not.
    """
    n = 120
    body = b"".join(g.boundary(1, 0, _box(x * PITCH, y * PITCH))
                    for x in range(n) for y in range(n))     # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, _box(0, y * PITCH + 40, n * PITCH, 20))
                     for y in range(0, n, 2))                 # loop-ok: fixture
    body += b"".join(g.boundary(3, 0, _box(x * PITCH + 10, y * PITCH + 10, 20, 20))
                     for x in range(n) for y in range(n) if (x + y) % 7 == 0)  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devnets") / "gated_straps.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _polygon_rows(layer):
    """An answer's polygons as sorted (doubled area, bounding box) rows.

    Returns
    -------
    list of tuple
        One row per polygon, blind to ring start and keyhole spelling.
    """
    flat = layer.as_flat()
    rows = []
    for i in range(int(flat.size)):                          # loop-ok: answer rows
        v = np.asarray(flat.vertices_of(i)).astype(np.int64)
        x, y = v[:, 0], v[:, 1]
        twice = abs(int((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        rows.append((twice, int(x.min()), int(y.min()), int(x.max()), int(y.max())))
    return sorted(rows)


def test_an_antenna_check_joins_its_nets_on_the_lane(gpu_run, gated_straps):
    """An antenna check's extraction joins on the device; the violating metal is the CPU's."""
    def command():
        layout = davinci.Layout(gated_straps)
        metal, straps, gates = (layout.read_layer(k, 0) for k in (1, 2, 3))  # loop-ok: three layers
        conn = layout.connectivity()
        conn.connect(gates, metal)
        conn.connect(metal, straps)
        return _polygon_rows(conn.antenna_check(gates, metal, 50))

    on_gpu, lane, _route, _fallback = _measured("gpu", 1, command)
    on_cpu, idle, _route, _fallback = _measured("cpu", 1, command)
    assert lane["net_joins"] > 0 and lane["rejected_answers"] == 0, (lane, gpu_run)
    assert idle["net_joins"] == idle["calls"] == 0, idle
    # the strapped rows' metal violates (about 17 gates under 1.2 million dbu^2 each), no lone box does
    assert len(on_cpu) > 0 and on_gpu == on_cpu
