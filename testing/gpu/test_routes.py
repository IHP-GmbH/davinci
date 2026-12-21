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
"""Every device route the machine has answers the CPU kernels' rows, on its own device.

THE ROUTES (the owner's decisions 128-130). The lane reaches a device by one
of four device routes: 1 OpenCL on a GPU, 2 CUDA without unified memory
(buffers in the card's memory), 3 CUDA with unified memory (managed memory,
one address space), 5 OpenCL on a CPU device; the native C++ kernels are
route 6, and ``DAVINCI_GPU_ROUTE`` narrows which routes the lane is offered.

HOW IT IS SHOWN. For each device route, a fresh process names the route and
the session's GPU (its PCI address; any CPU device for route 5), sets the
lane up there, and runs every kind of distance check the lane takes on a
grid of boxes -- space and isolated (one layer), separation (two layers),
width (a polygon's own edges), a props_ne space and a props_eq separation
between ``nets`` answers -- a net extraction of two layers of random
rectangles, and an ``interacting`` selection between two merged, hole-free
grids of boxes (the nets' device join; the relations), first with the device
on and then with the gpu switch off. The device's answers must
equal the CPU kernels' row for row, the lane's counters must show that it
answered (distance calls, net joins, relation calls) with nothing declined or rejected, and
the lane's device description must name the route's platform -- so the
work ran where the route says.

WHICH ROUTES EXIST is asserted, never skipped: route 1 wherever the probe
lists an OpenCL view of the GPU, routes 2 and 3 wherever it lists a CUDA
view and the package build compiled the CUDA kernels (its decision is the
package's ``cuda-routes.txt``: ``python/_cudabuild.py``), route 3 only
where the build built it too (the record's route 3 line) and that view
reads pageable host memory (HMM) with managed memory, and route 5 wherever
it lists an OpenCL CPU device. A route the machine or the build lacks must
be refused by the lane, and a refused route 3 must say why.

ROUTE 3's MEMORY FORMS (``DAVINCI_CUDA_UVM_FORM``, src/kernel/port/runtime/
cuda_lane.cpp) each run the same kernels with the memory placed
differently -- ``cuda-uvm`` offers the three placed forms and the lane takes
the one it measures best; ``cuda-uvm-advised`` (placement hints, prefetches,
in-place transfers), ``cuda-uvm-mapped`` (as advised, the inputs kept in host
memory mapped for the card), ``cuda-uvm-staged`` (hints, the staged copies),
``cuda-uvm-system`` (HMM zero-copy: the host's pageable memory) and
``cuda-uvm-managed`` (no hints) name one -- and each must answer the CPU's
rows.

THE TANDEM (route 4) is the OpenCL GPU and the CPU pipeline on one check at
once: named (``opencl,tandem``) with a fixed share (a third of the edges to
the CPU), each one-layer check without a net constraint must run in tandem --
the counters say how many subjects the CPU half took -- and every check must
still answer the CPU kernels' rows.
"""

import json
import os
import subprocess
import sys

import pytest

import _gdsgen as g  # pylint: disable=import-error
import _layoutgen  # pylint: disable=import-error

SIDE, PITCH, GRID = 100, 150, 48
HANG_S = 900

#: Each distance case and the counter of its kind (None: a plain one-layer check).
KINDS = {"space": None, "isolated": None, "separation": "two_layer_calls", "width": "own_polygon_calls",
         "netspace": "net_check_calls", "netseparation": "net_check_calls", "interacting": "relation_calls"}

#: The platform each device route's lane descriptions start with ("" for any OpenCL platform).
PLATFORMS = {"opencl": "", "cuda": "CUDA driver, device memory", "cuda-uvm": "CUDA driver, unified memory",
             "cuda-uvm-advised": "CUDA driver, unified memory", "cuda-uvm-managed": "CUDA driver, unified memory",
             "cuda-uvm-staged": "CUDA driver, unified memory", "cuda-uvm-system": "CUDA driver, unified memory",
             "cuda-uvm-mapped": "CUDA driver, unified memory",
             "opencl-cpu": "", "tandem": ""}

#: The route filter each case names (the tandem: the OpenCL GPU with the CPU pipeline; route 3's
#: forms: route 3).
FILTERS = {"tandem": "opencl,tandem", "cuda-uvm-advised": "cuda-uvm", "cuda-uvm-managed": "cuda-uvm",
           "cuda-uvm-staged": "cuda-uvm", "cuda-uvm-system": "cuda-uvm", "cuda-uvm-mapped": "cuda-uvm"}

#: Route 3's memory form each case names (DAVINCI_CUDA_UVM_FORM; unset: the four placed forms).
FORMS = {"cuda-uvm-advised": "advised", "cuda-uvm-managed": "managed", "cuda-uvm-staged": "staged",
         "cuda-uvm-mapped": "mapped", "cuda-uvm-system": "system"}

CHILD = r"""
CHECKS = ("space", "isolated", "separation", "width", "netspace", "netseparation", "interacting")
import json, sys
import numpy as np
import davinci
from davinci import _kernel, cppnets
from davinci.settings import settings

selector, any_device, grid = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
ready, reason = _kernel.lane_configure(any_device, selector=selector, threads=2, deferred=False)
out = {"ready": ready, "reason": reason, "space": _kernel.lane_device("space"),
       "nets": _kernel.lane_device("nets"), "cases": {}}
KEYS = ("calls", "declined", "rejected_answers", "read_back_failures", "device_markers", "net_joins",
        "tandem_calls", "tandem_subjects", "two_layer_calls", "own_polygon_calls", "net_check_calls",
        "relation_calls")


def rows(layer):
    a = layer.edge_pair_array
    r = np.stack([np.asarray(c, dtype=np.int64) for c in (  # loop-ok: eight columns
        a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)], axis=1)
    return r[np.lexsort(r.T[::-1])]


def rects(seed, n, span):
    rng = np.random.default_rng(seed)
    w, h = rng.integers(20, 400, n), rng.integers(20, 400, n)
    x0, y0 = rng.integers(0, span - 400, n), rng.integers(0, span - 400, n)
    xs = np.stack([x0, x0 + w, x0 + w, x0], axis=1).ravel().astype(np.int32)
    ys = np.stack([y0, y0, y0 + h, y0 + h], axis=1).ravel().astype(np.int32)
    return xs, ys, np.full(n, 4, dtype=np.int64)


def counted(call):
    before = _kernel.lane_counters()
    answer = call()
    after = _kernel.lane_counters()
    return answer, {k: after[k] - before[k] for k in KEYS}


def nets_of(layout):
    boxes, bars, vias = (layout.read_layer(n, 0) for n in (1, 2, 4))  # loop-ok: three layers
    conn = layout.connectivity()
    conn.connect(boxes, vias)
    conn.connect(vias, bars)
    return conn.nets(boxes), conn.nets(bars)


def boxes(x0, y0, x1, y1):
    xs = np.stack([x0, x1, x1, x0], axis=1).ravel().astype(np.int64)
    ys = np.stack([y0, y0, y1, y1], axis=1).ravel().astype(np.int64)
    return _kernel.Region.from_rings(7 << 16, xs, ys, np.full(len(x0), 4, dtype=np.int64), merge=True)


def relation():
    # 2 x 120 x 120 boxes, each inside its cell's reach (merged, no hole): past the device join's minimum
    rng, n, pitch = np.random.default_rng(5), 120, 200
    x, y = (np.indices((n, n)).reshape(2, -1) * pitch).astype(np.int64)
    dx, dy = rng.integers(0, 40, (2, n * n))
    w, h = rng.integers(20, 100, (2, n * n))
    a = boxes(x + dx, y + dy, x + dx + w, y + dy + h)
    ax, ay, s = x + 100 + rng.integers(0, 60, n * n), y + 100 + rng.integers(0, 60, n * n), rng.integers(10, 95, n * n)
    b = boxes(ax, ay, ax + s, ay + s)
    top = (1 << 63) - 1
    if settings.gpu == "on":
        got = a.interacting_device(b, 1, top, False, 1 << 30, 1)
        return np.asarray([-1]) if got is None else np.asarray(a.selection_rows(got))
    return np.asarray(a.selection_rows(a.interacting(b, 1, top, False)))


def check(case):
    if case == "interacting":
        return relation()
    layout = davinci.Layout(grid)
    if case in ("space", "isolated"):
        return rows(getattr(layout.read_layer(1, 0), case)(0.06))
    if case == "separation":
        return rows(layout.read_layer(1, 0).separation(layout.read_layer(2, 0), 0.02))
    if case == "width":
        return rows(layout.read_layer(1, 0).width(0.12))
    boxes, bars = nets_of(layout)
    if case == "netspace":
        return rows(boxes.space(0.06, prop_constraint=davinci.props_ne))
    return rows(boxes.separation(bars, 0.02, prop_constraint=davinci.props_eq))


if ready:
    settings.gpu_distance_min_edges = 1
    stack, links = [rects(1, 40000, 120000), rects(2, 40000, 120000)], [(0, 0), (1, 1), (0, 1)]
    answers = {}
    for device, switch in (("gpu", "on"), ("cpu", "off")):  # loop-ok: the two arms
        settings.device, settings.gpu = device, switch
        for case in CHECKS:  # loop-ok: the distance checks
            answers[(case, device)] = counted(lambda: check(case))
        (labels, _stats), lane = counted(lambda: cppnets._net_components(stack, links, 2))
        answers[("nets", device)] = (labels, lane)
    for case in CHECKS + ("nets",):  # loop-ok: the cases
        on, lane = answers[(case, "gpu")]
        off, idle = answers[(case, "cpu")]
        out["cases"][case] = {"equal": bool(np.array_equal(on, off)), "count": int(len(off)),
                              "declined": case == "interacting" and on.tolist() == [-1],
                              "lane": lane, "cpu_lane": idle}
print(json.dumps(out))
"""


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
    """A GRID x GRID grid of boxes 50 dbu apart on 1/0, a bar beside each column on 2/0, as GDS.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    Each bar stands 10 dbu right of its column; on 4/0 a via joins every even
    column's boxes to its bar, so an even column and its bar are one net and
    an odd column's boxes and bar each their own.
    """
    span = GRID * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, [(x + SIDE + 10, 0), (x + SIDE + 10, span), (x + SIDE + 15, span),
                                       (x + SIDE + 15, 0)])
                     for x in range(0, span, PITCH))          # loop-ok: fixture
    body += b"".join(g.boundary(4, 0, [(x + SIDE - 5, y + 40), (x + SIDE - 5, y + 60), (x + SIDE + 20, y + 60),
                                       (x + SIDE + 20, y + 40)])
                     for x in range(0, span, 2 * PITCH)       # loop-ok: fixture
                     for y in range(0, span, PITCH))          # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("routes") / "grid.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


@pytest.fixture(scope="module")
def machine_routes(on_the_gpu):
    """The device routes the machine probe says this machine has, and the GPU's selector.

    Returns
    -------
    tuple
        ``(routes, selector, built)``: the set of route names, the session
        GPU's PCI selector (``pci:<address>``) and the build's decision about
        the CUDA routes.
    """
    import davinci
    from davinci import machine

    import _gpulane  # pylint: disable=import-error

    gpus = _gpulane.opencl_gpus()
    assert gpus, "the session runs on a GPU the probe does not list"
    selector = gpus[0]["key"]
    address = selector.split(":", 1)[1] if selector.startswith("pci:") else ""
    records = machine.probe(accelerators=True, calibrate=False).accelerators
    with open(os.path.join(os.path.dirname(davinci.__file__), "cuda-routes.txt"), encoding="utf-8") as handle:
        built = handle.read().strip()
    routes = {"opencl", "tandem"}
    lines = built.splitlines()
    unified = len(lines) > 1 and lines[1].startswith("route 3 (cuda-uvm, unified memory): built")
    for record in records:  # loop-ok: the machine's few accelerator records
        if record.get("api") == "cuda" and record.get("pci_address") == address and built.startswith("built"):
            routes.add("cuda")
            if unified and all(record.get(k) for k in ("pageable_memory_access", "managed_memory",
                                                       "concurrent_managed_access")):
                routes.update(name for name in PLATFORMS if name.startswith("cuda-uvm"))
        if record.get("api") == "opencl" and record.get("kind") == "cpu" and record.get("fp64_ok"):
            routes.add("opencl-cpu")
    return routes, selector, built


def _run(route, selector, grid, cache):
    """One route's process: the lane set up on it, the cases run on and off the device.

    Returns
    -------
    dict
        The child's report.
    """
    env = dict(os.environ)
    for name in ("DAVINCI_OPENCL_ANY_DEVICE", "DAVINCI_OPENCL_RECALIBRATE", "DAVINCI_OPENCL_DEVICE",  # loop-ok
                 "DAVINCI_GPU_DISTANCE_MIN_EDGES", "DAVINCI_GPU_NETS_MIN_RINGS", "DAVINCI_LANE_RUN_COSTS",
                 "DAVINCI_LANE_HAND_BACK", "DAVINCI_LANE_NET_HAND_BACK", "DAVINCI_LANE_WORK_GROUP"):
        env.pop(name, None)
    env.pop("DAVINCI_LANE_TANDEM_SHARE", None)
    env.pop("DAVINCI_CUDA_UVM_FORM", None)
    env.update(DAVINCI_OPENCL_CACHE=str(cache), DAVINCI_GPU_ROUTE=FILTERS.get(route, route),
               DAVINCI_LANE_CALIBRATION_DIVISOR="64")
    if route in FORMS:
        env["DAVINCI_CUDA_UVM_FORM"] = FORMS[route]
    if route == "tandem":
        env["DAVINCI_LANE_TANDEM_SHARE"] = "0.33"
    cpu_device = route == "opencl-cpu"
    done = subprocess.run([sys.executable, "-c", CHILD, "" if cpu_device else selector,
                           "1" if cpu_device else "0", grid],
                          env=env, capture_output=True, text=True, timeout=HANG_S, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("route", sorted(PLATFORMS))
def test_each_route_answers_the_cpu_rows_on_its_device(machine_routes, grid, tmp_path, route):
    """A route the machine has runs every case on its device, row for row the CPU's."""
    routes, selector, built = machine_routes
    report = _run(route, selector, grid, tmp_path / "cache")
    if route not in routes:
        assert not report["ready"], (route, report["space"], report["nets"], built)
        if route.startswith("cuda-uvm") and "cuda" in routes:
            # the CUDA driver opened but route 3 is not offered: the lane says why
            assert "route 3 (cuda-uvm) not offered: " in report["reason"], (route, report["reason"], built)
        return
    assert report["ready"], (report["reason"], built)
    # ROUTE 3 WITH EVERY FORM OFFERED is the lane's MEASURED pick among the forms and the CPU: an
    # operation no form beat in this process (the GPU suite runs it beside its other workers)
    # stays on the CPU, said in the choice line; the named-form cases hold each form to the card
    picked_cpu = set()
    for op in ("space", "nets"):  # loop-ok: the two operations
        description = report[op]
        if route == "cuda-uvm" and description == "cpu":
            assert f"{op}: cpu; " in report["reason"], (route, op, report["reason"])
            picked_cpu.add(op)
            continue
        assert description != "cpu", (route, op, report["reason"])
        if PLATFORMS[route]:
            assert description.startswith(PLATFORMS[route]), (route, op, description)
        else:  # an OpenCL route: never the CUDA driver
            assert not description.startswith("CUDA driver"), (route, op, description)
        if route in FORMS:  # the device route 3 ran on is the named form's
            assert f"[unified memory: {FORMS[route]}]" in description, (route, op, description)
        assert ("(cpu," in description) == (route == "opencl-cpu"), (route, op, description)
    assert set(report["cases"]) == set(KINDS) | {"nets"}, report["cases"].keys()
    for case, result in report["cases"].items():  # loop-ok: the cases
        if result["declined"] and "nets" in picked_cpu:
            # the relation's device join declined the call: the measured pick left the nets' join on
            # the CPU in this process (above); the relation's rows are the CPU's by its own path
            continue
        assert result["equal"], (route, case)
        assert result["count"] > 0, (route, case)
        lane = result["lane"]
        took = lane["net_joins"] if case == "nets" else lane["relation_calls"] if case == "interacting" else lane["calls"]
        if not picked_cpu:  # a measured CPU pick runs that operation's cases on the host, rows equal
            assert took >= 1, (route, case, lane)
            if KINDS.get(case):
                assert lane[KINDS[case]] >= 1, (route, case, lane)
        assert lane["declined"] == lane["rejected_answers"] == lane["read_back_failures"] == 0, (route, case, lane)
        idle = result["cpu_lane"]
        assert idle["calls"] == idle["net_joins"] == idle["relation_calls"] == 0, (route, case)
        # the tandem's one-layer checks without a net constraint ran with the CPU pipeline's half
        # at once; no other check or route did
        in_tandem = route == "tandem" and case in ("space", "isolated")
        assert (lane["tandem_calls"] == lane["calls"]) if in_tandem else lane["tandem_calls"] == 0, (route, case, lane)
        assert (lane["tandem_subjects"] > 0) == in_tandem, (route, case, lane)
