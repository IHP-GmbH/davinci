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
"""Device association: which work of a GPU run goes to the GPU, and that the answer does not depend on it.

THE QUESTION THIS FILE ANSWERS. The rest of the suite, run with
``--device=gpu``, shows the ANSWERS are right. It cannot show which work
the GPU did. Three things here can, over one representative of every
command family of the flat surface:

1. WHERE THE WORK RAN. A GPU run's work goes to the OpenCL lane only for
   the lane's operations -- here ``space`` and ``isolated``, one-layer
   distance checks; the lane's counters must grow for those, and for no
   other family. A distance check of a polygon's own edges (``width``) is
   asked of the device and answered on the host by the route's rule
   (``_cppgpu.fallback_counts``).
2. WHERE THE RESULT LIVES. The lane hands its rows back to the C++ route,
   which builds the answer: every family's own columns are host memory
   (numpy arrays), on a GPU run as on a CPU run.
3. THE ANSWER DOES NOT DEPEND ON THE DEVICE. Each command runs on the GPU
   and on the CPU in one process, on one generated case, and the two
   records are compared as exact integers -- kind, row count and every
   coordinate. A divergence is a defect, never a tolerance to widen.

THE SUBJECT IS THE SHARED ORACLE CASE, the nineteen rings the command
builder suites replay, so the commands are exercised on the geometry their
KLayout answers were measured against.
"""

import numpy as np
import pytest

import _cmdbuilders as cb

from davinci import _cppgpu, _kernel
from davinci.settings import settings

# Every command family the flat surface has, one representative each.
# The families differ in WHAT THEY RETURN -- an owning polygon layer, a
# reference, an edge layer, an edge-pair layer.
COMMANDS = {
    "and": lambda a, b: a & b,
    "not": lambda a, b: a - b,
    "or": lambda a, b: a | b,
    "merged": lambda a, b: a.merged(),
    "sized": lambda a, b: a.sized(0.1),
    "extents": lambda a, b: a.extents(),
    "holes": lambda a, b: a.holes(),
    "corners": lambda a, b: a.corners(90.0),
    "to_edges": lambda a, b: a.to_edges(),
    "width": lambda a, b: a.merged().width(0.5),
    "space": lambda a, b: a.merged().space(0.5),
    "isolated": lambda a, b: a.merged().isolated(0.5),
    "separation": lambda a, b: a.separation(b, 0.5),
    "with_area": lambda a, b: a.with_area(0.0, 1e9),
    "interacting": lambda a, b: a.interacting(b),
    "not_interacting": lambda a, b: a.not_interacting(b),
    "covering": lambda a, b: a.covering(b),
    "inside": lambda a, b: a.inside(b),
    "outside": lambda a, b: a.outside(b),
    "overlapping": lambda a, b: a.overlapping(b),
}

#: The families the lane answers: one-layer distance checks (the "self" pool).
ON_THE_LANE = {"space", "isolated"}

#: The distance families asked of the device and answered on the host by
#: the route's rule: a polygon's own edges (``width``) and two layers
#: (``separation``) are not on the lane.
ASKED_ON_THE_HOST = {"width", "separation"}

ORACLE = cb.load("and")


@pytest.fixture
def gpu_run(on_the_gpu):
    """A GPU run where the lane takes every call it can (threshold 1).

    Yields
    ------
    str
        The lane's device.
    """
    before = settings.device, settings.gpu_distance_min_edges
    settings.device, settings.gpu_distance_min_edges = "gpu", 1
    yield on_the_gpu
    settings.device, settings.gpu_distance_min_edges = before


def _run(name, device, root):
    """One family on the oracle case, on one device, with the counters around it.

    Parameters
    ----------
    name : str
        The family.
    device : str
        ``"gpu"`` or ``"cpu"``.
    root : str
        A folder of its own for the case's files.

    Returns
    -------
    tuple
        ``(answer layer, lane counters' growth, route lane calls' growth,
        route host answers' growth)``.
    """
    settings.device = device
    layout = cb.opened(ORACLE, root)
    a, b, _edges = cb.receivers(ORACLE, layout)
    lane0, route0, fall0 = _kernel.lane_counters(), _cppgpu.device_counts(), _cppgpu.fallback_counts()
    got = COMMANDS[name](a, b)
    lane1, route1, fall1 = _kernel.lane_counters(), _cppgpu.device_counts(), _cppgpu.fallback_counts()
    lane = {key: lane1[key] - lane0[key] for key in lane0}
    route = sum(route1.values()) - sum(route0.values())
    fallback = sum(fall1.values()) - sum(fall0.values())
    return got, lane, route, fallback


def _owned_columns(layer):
    """Every array this layer OWNS, by name.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A command result.

    Returns
    -------
    dict
        Name to array. A reference owns only its index: its coordinates
        are its owner's.
    """
    if layer.lay_type.endswith("_ref"):
        return {"index_ref": layer.index_ref}
    if layer.lay_type == "edge":
        edges = layer.edge_array
        return {"x1": edges.x1, "y1": edges.y1, "x2": edges.x2, "y2": edges.y2}
    if layer.lay_type == "edge_pair":
        pairs = layer.edge_pair_array
        return {"a_x1": pairs.a_x1, "a_y1": pairs.a_y1, "a_x2": pairs.a_x2, "a_y2": pairs.a_y2,
                "b_x1": pairs.b_x1, "b_y1": pairs.b_y1, "b_x2": pairs.b_x2, "b_y2": pairs.b_y2}
    return {"x": layer.x, "y": layer.y, "sizes": layer.sizes}


def _record(layer):
    """One result as exact integers, comparable across devices.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A command result.

    Returns
    -------
    tuple
        Kind, row count and the geometry itself, SORTED: row order is not
        part of any command's contract. Only integers are compared.
    """
    kind = layer.lay_type
    columns = [np.asarray(c).tolist() for c in _owned_columns(layer).values()]  # loop-ok: columns
    if kind.endswith("_ref"):
        return kind, layer.size, sorted(columns[0])
    if kind == "polygon":
        return kind, layer.size, sorted(zip(*columns[:2])), columns[2]
    return kind, layer.size, sorted(zip(*columns))


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_the_work_goes_where_the_route_sends_it(name, gpu_run, tmp_path):
    """The lane takes the lane's families and nothing else."""
    _got, lane, route, fallback = _run(name, "gpu", str(tmp_path))
    assert lane["rejected_answers"] == 0 and lane["read_back_failures"] == 0, lane
    if name in ON_THE_LANE:
        # the lane may hand a subject it cannot decide exactly back to the
        # CPU kernels in the same call (host_subjects); that is its design
        assert lane["calls"] == 1 and route == 1 and fallback == 0, (gpu_run, lane)
        assert lane["declined"] == 0, lane
    elif name in ASKED_ON_THE_HOST:
        assert lane["calls"] == 0 and route == 0 and fallback == 1, lane
    else:
        assert lane["calls"] == lane["declined"] == lane["net_joins"] == 0, lane
        assert route == fallback == 0


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_the_result_lives_on_the_host(name, gpu_run, tmp_path):
    got, _lane, _route, _fallback = _run(name, "gpu", str(tmp_path))
    columns = _owned_columns(got)
    assert columns, f"{name} returned a layer owning nothing"
    where = {key: type(col).__name__ for key, col in columns.items()}
    assert all(isinstance(col, np.ndarray) for col in columns.values()), where


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_the_two_devices_agree_exactly(name, gpu_run, tmp_path):
    on_gpu, lane, _route, _fallback = _run(name, "gpu", str(tmp_path / "gpu"))
    on_cpu, idle, _route, _fallback = _run(name, "cpu", str(tmp_path / "cpu"))
    assert idle["calls"] == idle["declined"] == 0, "a CPU run asked the lane"
    assert lane["rejected_answers"] == 0
    assert _record(on_gpu) == _record(on_cpu)
