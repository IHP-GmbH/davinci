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
"""Device "auto" splits the work: the GPU takes what it wins, the CPU the rest.

THE RULE (the owner's rulings 8 and 8b): a run with ``settings.device =
"auto"`` and ``settings.gpu = "auto"`` -- the defaults -- offers the OpenCL
lane every call it takes, and the lane answers on the GPU exactly the calls
its measured cost lines predict it wins; the CPU kernels answer the rest;
and the answers are a CPU run's, row for row.

HOW IT IS SHOWN. The session's own lane is set up for the test GPU without
the speed test (``testing/_gpulane.py``), which is not an automatic run, so
the run happens in fresh processes, each with a private OpenCL cache:

1. a CALIBRATION process measures every route to the session's GPU (named
   by its address; each route's exactness verified) on the calibration
   workloads, divided by 64 to stay quick, and caches its evidence;
2. an AUTOMATIC process reads that evidence (no driver is opened until a
   call pays) with its cost lines fixed by ``DAVINCI_LANE_RUN_COSTS``, so
   the crossover is known: 10 us per edge or ring on the CPU against 50 ms
   (distance checks) or 500 ms (net extraction) per call on the GPU, i.e.
   5,000 edges and 50,000 rings. Its small cases sit below the crossover
   and must stay on the CPU (no lane call, nothing declined); its large
   ones sit far above and must go to the GPU -- a ``space``, a two-layer
   ``separation``, an own-polygon ``width``, a ``props_ne`` space between
   ``nets`` answers (the owner's migration rule: an exact device path runs
   on the GPU even where it is not faster); then every case again with the
   gpu switch ``"off"``, whose answers the automatic ones must equal.

The small net stack is still above the extraction's per-join size gate
(16,384 rings), so what keeps it on the CPU is the cost line, not the gate.

WHICH ROUTE HOLDS THE CARD follows the owner's optimization curve (W222:
memory may grow only as speed grows, from 1.5x faster): with every route
measured alike, the automatic run opens the card through the lighter route
(the CUDA driver alone, where the build has it: no OpenCL loader, vendor
implementations or just-in-time compiler in the process), and the OpenCL
route is taken only where its device time is at least 1.5x shorter.

AND A NEW BUILD IS MEASURED: an automatic process that finds no evidence
for this engine build measures the GPU once, through a child process of its
own (it never loads the OpenCL library itself), and a second process reads
that evidence without measuring again.
"""

import json
import os
import subprocess
import sys

import pytest

# the unit suite's writers, put on the path by testing/gpu/conftest.py
import _gdsgen as g  # pylint: disable=import-error
import _layoutgen  # pylint: disable=import-error

#: Box side and pitch in dbu (1 nm): neighbours stand 50 dbu apart.
SIDE, PITCH = 100, 150
#: Boxes per side of the small (3,600 edges) and the large (102,400 edges) grid.
SMALL, LARGE = 30, 160
#: The fixed cost lines: CPU fixed, CPU per element, GPU fixed, GPU per element, start-up.
COSTS = "space=0,1e-5,0.05,0,0;nets=0,1e-5,0.5,0,0"
#: The calibration workloads' divisor (part of the evidence's key: both processes use it).
DIVISOR = "64"
#: A process that takes longer is hung, not slow.
HANG_S = 900

CALIBRATE = r"""
import json, sys
from davinci import _kernel
ready, reason = _kernel.lane_configure(False, selector=sys.argv[1], threads=2, deferred=False)
print(json.dumps({"ready": ready, "reason": reason, "space": _kernel.lane_device("space"),
                  "nets": _kernel.lane_device("nets")}))
"""

AUTOMATIC = r"""
import json, sys
import numpy as np
import davinci
from davinci import _kernel, cppnets
from davinci.settings import settings

paths = json.loads(sys.argv[1])
settings.device, settings.gpu, settings.gpu_distance_min_edges = "auto", "auto", 0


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


pair_links = [(0, 0), (1, 1), (0, 1)]
stacks = {"small": ([rects(1, 9000, 60000), rects(2, 9000, 60000)], pair_links),
          "large": ([rects(3, 80000, 170000)], [(0, 0)]),
          "chain": ([rects(5 + k, 40000, 120000) for k in range(6)], [(k, k + 1) for k in range(5)])}


def counted(call):
    before = _kernel.lane_counters()
    answer = call()
    after = _kernel.lane_counters()
    return answer, {k: after[k] - before[k]
                    for k in ("calls", "declined", "net_joins", "two_layer_calls", "own_polygon_calls",
                      "net_check_calls")}


def separation(path):
    layout = davinci.Layout(path)
    return rows(layout.read_layer(1, 0).separation(layout.read_layer(2, 0), 0.02))


def net_space(path):
    layout = davinci.Layout(path)
    boxes = layout.read_layer(1, 0)
    conn = layout.connectivity()
    conn.connect(boxes, layout.read_layer(2, 0))
    return rows(conn.nets(boxes).space(0.06, prop_constraint=davinci.props_ne))


out = {}
for switch in ("auto", "off"):  # loop-ok: the two runs
    settings.gpu = switch
    for name, path in paths.items():  # loop-ok: the two layers
        got, lane = counted(lambda: rows(davinci.Layout(path).read_layer(1, 0).space(0.06)))
        out[f"space {name} {switch}"] = {"lane": lane, "rows": got}
        got, lane = counted(lambda: separation(path))
        out[f"separation {name} {switch}"] = {"lane": lane, "rows": got}
        got, lane = counted(lambda: rows(davinci.Layout(path).read_layer(1, 0).width(0.12)))
        out[f"width {name} {switch}"] = {"lane": lane, "rows": got}
        got, lane = counted(lambda: net_space(path))
        out[f"netspace {name} {switch}"] = {"lane": lane, "rows": got}
    for name, (stack, links) in stacks.items():  # loop-ok: the three stacks
        (labels, stats), lane = counted(lambda: cppnets._net_components(stack, links, 2))
        out[f"nets {name} {switch}"] = {"lane": lane, "rows": labels, "device_joins": stats["device_joins"]}
report = {}
for key, value in out.items():  # loop-ok: the cases
    case, run = key.rsplit(" ", 1)
    if run == "auto":
        cpu = out[f"{case} off"]
        report[case] = {"lane": value["lane"], "cpu_lane": cpu["lane"],
                        "device_joins": value.get("device_joins"),
                        "cpu_device_joins": cpu.get("device_joins"),
                        "equal": bool(np.array_equal(value["rows"], cpu["rows"])),
                        "count": int(len(value["rows"]))}
report["choice"] = _kernel.lane_choice()
report["devices"] = {"space": _kernel.lane_device("space"), "nets": _kernel.lane_device("nets")}
with open("/proc/self/maps", encoding="utf-8") as maps:
    report["opencl_loaded"] = "libOpenCL" in maps.read()
print(json.dumps(report))
"""

#: An automatic run's ``interacting`` between two merged layers of one file (1/0 receives 2/0),
#: with the gpu switch automatic and then off: the lane's relation calls each made and the
#: selections' polygon counts.
RELATION_AUTO = r"""
import json, sys
import davinci
from davinci import _kernel
from davinci.settings import settings
settings.device = "auto"
out = {}
for switch in ("auto", "off"):  # loop-ok: the two runs
    settings.gpu = switch
    layout = davinci.Layout(sys.argv[1])
    before = _kernel.lane_counters()["relation_calls"]
    kept = layout.read_layer(1, 0).interacting(layout.read_layer(2, 0), 1)
    out[switch] = {"relation_calls": _kernel.lane_counters()["relation_calls"] - before, "count": int(kept.count())}
print(json.dumps(out))
"""

#: An automatic run's one large check: the lane calls it took, the device that answered it and
#: whether the process loaded the OpenCL library.
ROUTE_PICK = r"""
import json, sys
import davinci
from davinci import _kernel
from davinci.settings import settings
settings.device, settings.gpu, settings.gpu_distance_min_edges = "auto", "auto", 0
before = _kernel.lane_counters()["calls"]
davinci.Layout(sys.argv[1]).read_layer(1, 0).space(0.06)
with open("/proc/self/maps", encoding="utf-8") as maps:
    loaded = "libOpenCL" in maps.read()
print(json.dumps({"calls": _kernel.lane_counters()["calls"] - before, "space": _kernel.lane_device("space"),
                  "opencl_loaded": loaded}))
"""


#: An automatic run's large check, twice: once at start, once after a line on its input; it
#: prints the lane calls each took (it holds the device, if it got it, until it exits).
HOLDER = r"""
import json, sys
import davinci
from davinci import _kernel
from davinci.settings import settings
settings.device, settings.gpu, settings.gpu_distance_min_edges = "auto", "auto", 0


def calls():
    before = _kernel.lane_counters()["calls"]
    davinci.Layout(sys.argv[1]).read_layer(1, 0).space(0.06)
    return _kernel.lane_counters()["calls"] - before


print(json.dumps({"calls": calls()}), flush=True)
sys.stdin.readline()
print(json.dumps({"calls": calls()}), flush=True)
"""

#: An automatic setup on a build with no evidence: it measures (in a child of its own) and
#: reads what the child cached, without loading the OpenCL library itself.
AUTO_MEASURE = r"""
import json
from davinci import _cppgpu, _kernel
from davinci.settings import settings
settings.device, settings.gpu = "auto", "auto"
ready = _cppgpu.lane_ready()
with open("/proc/self/maps", encoding="utf-8") as maps:
    loaded = "libOpenCL" in maps.read()
print(json.dumps({"ready": ready, "choice": _kernel.lane_choice(), "driver_loaded": loaded}))
"""


def _box(x, y):
    """One box as a ring's four corners, clockwise from its lower left.

    Returns
    -------
    list of tuple
        The corners.
    """
    return [(x, y), (x, y + SIDE), (x + SIDE, y + SIDE), (x + SIDE, y)]


def _grid(folder, n):
    """An n x n grid of boxes 50 dbu apart on 1/0, and a bar 10 dbu right of every column on 2/0.

    Returns
    -------
    str
        The file's path.
    """
    span = n * PITCH
    body = b"".join(g.boundary(1, 0, _box(x, y))
                    for x in range(0, span, PITCH)            # loop-ok: fixture
                    for y in range(0, span, PITCH))           # loop-ok: fixture
    body += b"".join(g.boundary(2, 0, [(x + SIDE + 10, 0), (x + SIDE + 10, span), (x + SIDE + 15, span),
                                       (x + SIDE + 15, 0)])
                     for x in range(0, span, PITCH))          # loop-ok: fixture
    return _layoutgen.write(str(folder / f"grid{n}.gds"), g.library(g.structure("TOP", body)))


def _environment(cache, selector):
    """A child's environment: a private OpenCL cache, the test GPU named, the defaults' switches.

    The session's route filter (``testing/_gpulane.py`` names ``opencl`` for the suite) is
    dropped: an automatic run is offered every route the machine has, and chooses among them.

    Returns
    -------
    dict
        The environment.
    """
    env = dict(os.environ)
    for name in ("DAVINCI_OPENCL_ANY_DEVICE", "DAVINCI_OPENCL_RECALIBRATE", "DAVINCI_GPU_ROUTE",   # loop-ok: fixed
                 "DAVINCI_GPU_DISTANCE_MIN_EDGES", "DAVINCI_GPU_NETS_MIN_RINGS", "DAVINCI_LANE_RUN_COSTS",
                 "DAVINCI_LANE_HAND_BACK", "DAVINCI_LANE_NET_HAND_BACK", "DAVINCI_LANE_WORK_GROUP",
                 "DAVINCI_LANE_DEVICE_SLOTS"):
        env.pop(name, None)
    env.update(DAVINCI_OPENCL_CACHE=str(cache), DAVINCI_OPENCL_DEVICE=selector,
               DAVINCI_LANE_CALIBRATION_DIVISOR=DIVISOR, DAVINCI_DEVICE="auto", DAVINCI_GPU="auto")
    return env


def _child(script, args, env):
    """Run one child process; its last output line is JSON.

    Returns
    -------
    dict
        The child's answer.
    """
    done = subprocess.run([sys.executable, "-c", script, *args], env=env, capture_output=True,
                          text=True, timeout=HANG_S, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def split(on_the_gpu, tmp_path_factory):
    """The automatic run's report, after its GPU was calibrated in a private cache.

    Returns
    -------
    dict
        Per case (``"space small"``, ``"space large"``, ``"nets small"``,
        ``"nets large"``, ``"nets chain"``): the lane counters' growth in the automatic run and in
        the run with the gpu switch off, the device joins of each, whether the
        answers are equal and how many rows they hold; ``"choice"``: the lane's
        report.
    """
    import _gpulane  # pylint: disable=import-error  # testing/, on the path in a test run

    selector, reason = _gpulane.selector()
    assert selector, reason
    folder = tmp_path_factory.mktemp("autosplit")
    cache = folder / "opencl"
    calibrated = _child(CALIBRATE, [selector], _environment(cache, selector))
    # the explicit calibration measures every route of the session's GPU and must find each
    # exact; on the 1/64 workloads a route may lose to the CPU (the nets' join, a
    # few thousand rings), which the automatic run's fixed cost lines below do not depend on
    lines = calibrated["reason"].splitlines()
    assert len(lines) >= 2, calibrated
    for line in lines[:2]:  # loop-ok: the two operations' reports
        assert "; calibrated" in line and "ineligible" not in line, line[:600]
    paths = {"small": _grid(folder, SMALL), "large": _grid(folder, LARGE)}
    env = _environment(cache, selector)
    env["DAVINCI_LANE_RUN_COSTS"] = COSTS
    report = _child(AUTOMATIC, [json.dumps(paths)], env)
    assert "test costs" in report["choice"], report["choice"]
    report["_env"], report["_large"] = env, paths["large"]
    return report


def test_a_small_check_stays_on_the_cpu(split):
    """3,600 edges, below the 5,000-edge crossover: no lane call, nothing declined."""
    case = split["space small"]
    assert case["lane"]["calls"] == case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == 2 * SMALL * (SMALL - 1)


def test_a_large_check_goes_to_the_gpu(split):
    """102,400 edges, far above the crossover: one lane call, the CPU's rows."""
    case = split["space large"]
    assert case["lane"]["calls"] == 1 and case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == 2 * LARGE * (LARGE - 1)


def test_a_small_extraction_stays_on_the_cpu(split):
    """18,000 rings, below the 50,000-ring crossover (above the join gate): no device join."""
    case = split["nets small"]
    assert case["device_joins"] == 0 and case["lane"]["net_joins"] == 0, case
    assert case["equal"] and case["count"] == 18000


def test_a_large_extraction_joins_on_the_gpu(split):
    """80,000 rings in one layer, above the crossover: its self join runs on the device; the CPU's labels.

    The one layer is searched by its own join, so the host join holds its box tree (about 54 B
    a ring, 4 MiB) while the device path holds the ring columns and pairs (36 B a ring, 3 MiB):
    the device path costs no more host memory, and the cost lines send the join there. A stack
    of two equal layers would stay on the host at these costs: once a layer's self join is done
    it only asks the cross join, and its box tree goes (12 B a ring from then on), so the host
    join holds 66 B a ring pair against the device path's 72.
    """
    case = split["nets large"]
    assert case["device_joins"] > 0 and case["lane"]["net_joins"] > 0, case
    assert case["equal"] and case["count"] == 80000


def test_an_extraction_that_costs_host_memory_stays_on_the_cpu(split):
    """240,000 rings in a chain of six layers, far above the time crossover: the CPU's labels.

    The host join holds a searched layer and an asking one at a time (54 and 12 B a ring, about
    2.5 MiB), the device path every layer's ring columns and pairs (36 B a ring, about 8 MiB) for
    the whole extraction, so the automatic run keeps it on the host -- the owner's optimization
    curve (decision W222): at the same speed no more memory, and the device path is not the 1.5x
    faster the curve asks before memory may grow -- though the device is open and the time costs
    alone would send it there. The one-layer large stack, whose device path holds less than its
    host join, still joins on the device.
    """
    case = split["nets chain"]
    assert split["nets large"]["device_joins"] > 0, split["nets large"]
    assert case["device_joins"] == 0 and case["lane"]["net_joins"] == 0, case
    assert case["equal"] and case["count"] == 240000


def _holder(split, slots=None):
    """Start one automatic process of the card-slot tests, with `slots` slots on the card.

    The card has as many slots as the machine has processor threads when `slots` is not
    given (``DAVINCI_LANE_DEVICE_SLOTS`` fixes the count).

    Returns
    -------
    subprocess.Popen
        The process, its first line not read yet.
    """
    env = dict(split["_env"])
    if slots is not None:
        env["DAVINCI_LANE_DEVICE_SLOTS"] = str(slots)
    return subprocess.Popen([sys.executable, "-c", HOLDER, split["_large"]], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _end(processes):
    """Kill what still runs of `processes`."""
    for process in processes:  # loop-ok: the test's two processes
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


def _line(process):
    """The next JSON line of a holder.

    Returns
    -------
    dict
        Its answer.
    """
    line = process.stdout.readline()
    assert line, process.stderr.read()[-3000:]
    return json.loads(line)


def test_the_processes_of_a_run_share_the_card(split):
    """Two automatic processes hold the card at once, a slot each: the second does not wait.

    The card has as many slots as the machine has processor threads (lock files in the lane's
    cache folder, one per holder, the holder's pid inside) and its room is divided among the
    live holders at each call, so a deck run's table workers all use the card and together
    stay within its share. The second process starts while the first still holds its slot,
    takes the card on its first call and keeps its slot when the first exits.
    """
    first = _holder(split)
    second = None
    try:
        assert _line(first) == {"calls": 1}
        second = _holder(split)
        assert _line(second) == {"calls": 1}, "the second process did not take a slot of its own"
        first.communicate("\n", timeout=HANG_S)
        assert first.returncode == 0
        second.stdin.write("\n")
        second.stdin.flush()
        assert _line(second) == {"calls": 1}, "the second process lost its slot when the first exited"
    finally:
        _end((first, second))


def test_a_card_with_one_slot_is_held_by_one_process_at_a_time(split):
    """With one slot on the card the second process waits on the CPU until the first exits.

    A process that finds every slot held answers on the CPU, with the same rows, without
    loading the device library, and asks again at its next call: once the holder has exited
    its slot is free and the second process takes the card (``DAVINCI_LANE_DEVICE_SLOTS=1``
    here; a context costs a process 100-200 MiB of host memory, W153).
    """
    first = _holder(split, slots=1)
    second = None
    try:
        assert _line(first) == {"calls": 1}
        second = _holder(split, slots=1)
        assert _line(second) == {"calls": 0}, "the second process opened the device the first holds"
        first.communicate("\n", timeout=HANG_S)
        assert first.returncode == 0
        second.stdin.write("\n")
        second.stdin.flush()
        assert _line(second) == {"calls": 1}, "the device was not taken over once the first exited"
    finally:
        _end((first, second))


@pytest.fixture(scope="module")
def cuda_route(on_the_gpu):
    """Whether the CUDA route with the data on the card (route 2) reaches the session's GPU.

    Returns
    -------
    bool
        True where the machine probe lists a CUDA view of the session's GPU and the package
        build compiled the CUDA kernels (``cuda-routes.txt``), as ``testing/gpu/test_routes.py``
        decides it.
    """
    import davinci
    from davinci import machine

    import _gpulane  # pylint: disable=import-error  # testing/, on the path in a test run

    selector = _gpulane.opencl_gpus()[0]["key"]
    address = selector.split(":", 1)[1] if selector.startswith("pci:") else ""
    with open(os.path.join(os.path.dirname(davinci.__file__), "cuda-routes.txt"), encoding="utf-8") as handle:
        built = handle.read().strip().startswith("built")
    return built and any(record.get("api") == "cuda" and record.get("pci_address") == address
                         for record in machine.probe(accelerators=True, calibrate=False).accelerators)


def test_equal_routes_hold_the_card_through_the_lighter_one(split, cuda_route):
    """Every route measured alike: the run opens the card through the CUDA driver alone where it can.

    The owner's optimization curve (decision W222): memory may grow only as speed grows, from
    1.5x faster. A process that opens the OpenCL route loads the loader, every installed
    vendor's implementation and the program's just-in-time compiler (about 0.2 GiB on the GPU
    machine); the CUDA route opens one library. With the test's equal cost lines neither route
    is 1.5x faster, so both operations take the lighter route and the OpenCL library is never
    loaded -- or, on a machine without the CUDA route, the OpenCL route as before.
    """
    devices = split["devices"]
    if cuda_route:
        assert all(d.startswith("CUDA driver, device memory") for d in devices.values()), devices
        assert not split["opencl_loaded"], devices
    else:
        assert all(d != "cpu" and not d.startswith("CUDA driver") for d in devices.values()), devices


@pytest.mark.parametrize("opencl_fixed, lighter", [("0.02", False), ("0.04", True)],
                         ids=["opencl 2.5x faster: taken", "opencl 1.25x faster: the lighter route"])
def test_a_heavier_route_needs_one_and_a_half_times_the_speed(split, cuda_route, opencl_fixed, lighter):
    """The OpenCL route is taken over the CUDA route only where it is at least 1.5x faster.

    The same large check with the routes' device costs set apart (``space/1=...`` sets the
    OpenCL route's): at 20 ms against the CUDA route's 50 ms (2.5x) the heavier route earns
    its memory; at 40 ms (1.25x) it does not, and the lighter route takes the call. Without a
    CUDA route the OpenCL route takes it either way.
    """
    env = dict(split["_env"])
    env["DAVINCI_LANE_RUN_COSTS"] = COSTS + f";space/1=0,1e-5,{opencl_fixed},0,0"
    report = _child(ROUTE_PICK, [split["_large"]], env)
    assert report["calls"] == 1, report
    expect_cuda = cuda_route and lighter
    assert report["space"].startswith("CUDA driver, device memory") == expect_cuda, report
    assert report["opencl_loaded"] == (not expect_cuda), report


#: Receivers per side of the relation scenes: 10,000 receivers and as many arguments, past the
#: device join's 16,384-ring minimum whatever the receivers' shape.
RELATION_GRID = 100

#: The relation scenes' cost lines: the nets' crossover at 5,000 rings, below the join's minimum,
#: so the cost lines never keep a scene on the CPU.
RELATION_COSTS = "space=0,1e-5,0.05,0,0;nets=0,1e-5,0.05,0,0"


def _relation_scene(folder, holes):
    """A grid of receivers on 1/0 and an argument box on each on 2/0: 20,000 rings at least.

    Parameters
    ----------
    holes : bool
        True: every receiver is a frame (four bars merging into one polygon with a hole) and the
        argument box lies in its hole, on the hole's edge; False: every receiver is one box the
        argument overlaps.

    Returns
    -------
    str
        The file's path.
    """
    body = b""
    for i in range(RELATION_GRID):  # loop-ok: fixture
        for j in range(RELATION_GRID):  # loop-ok: fixture
            x, y = i * PITCH, j * PITCH
            if holes:
                body += b"".join(g.boundary(1, 0, ring) for ring in (  # loop-ok: four bars
                    [(x, y), (x + 100, y), (x + 100, y + 10), (x, y + 10)],
                    [(x, y + 90), (x + 100, y + 90), (x + 100, y + 100), (x, y + 100)],
                    [(x, y), (x + 10, y), (x + 10, y + 100), (x, y + 100)],
                    [(x + 90, y), (x + 100, y), (x + 100, y + 100), (x + 90, y + 100)]))
                body += g.boundary(2, 0, [(x + 10, y + 30), (x + 40, y + 30), (x + 40, y + 60), (x + 10, y + 60)])
            else:
                body += g.boundary(1, 0, _box(x, y))
                body += g.boundary(2, 0, [(x + 50, y + 50), (x + 150, y + 50), (x + 150, y + 150), (x + 50, y + 150)])
    return _layoutgen.write(str(folder / f"relation_{'holes' if holes else 'boxes'}.gds"),
                            g.library(g.structure("TOP", body)))


@pytest.mark.parametrize("holes", [False, True], ids=["hole-free", "with holes"])
def test_an_automatic_relation_runs_on_the_lane(split, tmp_path, holes):
    """An automatic run's interacting takes the lane on hole-free layers and on layers with holes alike.

    The relation between polygons with holes is exact on the lane (every pair re-derived and
    classed) and taken by default, as the hole-free one; the selection is the gpu-off run's
    either way. The fixed cost lines (``RELATION_COSTS``) place both scenes far past the
    crossover.
    """
    env = dict(split["_env"])
    env["DAVINCI_LANE_RUN_COSTS"] = RELATION_COSTS
    report = _child(RELATION_AUTO, [_relation_scene(tmp_path, holes)], env)
    assert report["auto"]["count"] == report["off"]["count"] == RELATION_GRID * RELATION_GRID, report
    assert report["off"]["relation_calls"] == 0, report
    assert report["auto"]["relation_calls"] == 1, report


def test_a_new_build_is_measured_once_by_a_child(on_the_gpu, tmp_path):
    """No evidence for this build: the first automatic setup measures, the second reads.

    The process that asks never opens the OpenCL driver itself (a child measures),
    so the table workers a deck run forks after it keep a working lane.
    """
    import _gpulane  # pylint: disable=import-error  # testing/, on the path in a test run

    selector, reason = _gpulane.selector()
    assert selector, reason
    cache = tmp_path / "opencl"
    first = _child(AUTO_MEASURE, [], _environment(cache, selector))
    assert first["ready"] and "cached device costs" in first["choice"], first
    assert not first["driver_loaded"], first
    assert list(cache.glob("lane-run-*")) and not list(cache.glob("lane-measure-failed-*"))
    before = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}  # loop-ok: a few files
    second = _child(AUTO_MEASURE, [], _environment(cache, selector))
    assert second["ready"] and not second["driver_loaded"], second
    after = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}  # loop-ok: a few files
    evidence = {k: v for k, v in before.items() if k.startswith("lane-device-") or k.startswith("lane-run-")}
    assert evidence and all(after.get(k) == v for k, v in evidence.items()), (before, after)


def test_a_small_two_layer_check_stays_on_the_cpu(split):
    """A separation of 3,720 edges, below the crossover: no lane call, nothing declined."""
    case = split["separation small"]
    assert case["lane"]["calls"] == case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == SMALL * SMALL


def test_a_large_two_layer_check_goes_to_the_gpu(split):
    """A separation of 103,040 edges, far above the crossover: one two-layer lane call, the CPU's rows."""
    case = split["separation large"]
    assert case["lane"]["calls"] == case["lane"]["two_layer_calls"] == 1, case
    assert case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == LARGE * LARGE


def test_a_net_constrained_check_goes_to_the_gpu(split):
    """A props_ne space of 102,400 edges between nets, far above the crossover: one lane call, the CPU's rows."""
    case = split["netspace large"]
    assert case["lane"]["calls"] == case["lane"]["net_check_calls"] == 1, case
    assert case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == 2 * LARGE * (LARGE - 1)


def test_an_own_polygon_check_goes_to_the_gpu(split):
    """A width check of 102,400 edges, far above the crossover: one own-polygon lane call, the CPU's rows."""
    case = split["width large"]
    assert case["lane"]["calls"] == case["lane"]["own_polygon_calls"] == 1, case
    assert case["lane"]["declined"] == 0, case
    assert case["equal"] and case["count"] == 2 * LARGE * LARGE


@pytest.mark.parametrize("case", ["space small", "space large", "nets small", "nets large", "nets chain",
                                  "separation small", "separation large", "width large", "netspace large"])
def test_the_switch_off_keeps_everything_on_the_cpu(split, case):
    """The same calls with ``gpu = "off"``: the lane is not asked at all."""
    assert split[case]["cpu_lane"] == {"calls": 0, "declined": 0, "net_joins": 0, "two_layer_calls": 0,
                                       "own_polygon_calls": 0, "net_check_calls": 0}, split[case]
    assert not split[case]["cpu_device_joins"]
