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
"""The C++ distance kernels' device lane answers the CPU kernels' rows.

``Region.distance_pairs(..., lane_budget=...)`` offers a self-pool check
to the device lane (``src/kernel/checks/lane/lane.hpp``): fused OpenCL
kernels holding a second implementation of the pair rules and of the
shielding, which answer every subject polygon they can decide and hand
the rest back to the CPU kernels in the same call. This module holds the
two to each other AS SETS of marker rows, on

* the distance scenes of ``test_cpproute_distance`` (wires, a notch,
  corner-touching boxes, 45-degree bars at a rounded near miss, a
  near-parallel needle, an acute triangle, a curved ring with a hole, a
  frame around boxes), for every metric, angle limit, zero-distance mode,
  projection window, ``whole_edges``, shielding and ``different_polygons``
  one at a time, and a seeded sample of their combinations;
* seeded random scenes of boxes, sloped triangles and convex quads, where
  the irrational near parts and the order-dependent shield verdicts the
  lane hands back occur;
* a dense comb whose shield hits come from many neighbours.

The module sets the lane up allowing a CPU OpenCL device, so a machine
without a GPU but with an OpenCL implementation on its cores runs the
very kernels a GPU runs, and every call is the lane's answer, which the
module also asserts through ``_kernel.lane_counters``; each case runs
in the implementation's own work-groups, and the kernels are also held
to the CPU rows in groups of one and in large groups. On a machine with
no OpenCL device at all the same calls run the CPU kernels alone, and the
module shows the option is inert there.
"""

import random

import numpy as np
import pytest

import test_cpproute_distance as dist

from davinci import _cppgpu, _kernel, cpproute

#: Compilation and process completion are guarded only against hangs.
HANG_GUARD_S = 600

#: Device bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The default options of one call, as ``Region.distance_pairs`` takes them.
DEFAULTS = {"faces": ("empty", "empty"), "d": 500, "different_polygons": False,
            "metric": "euclidian", "angle": 90.0, "zero_distance": "touching",
            "window": (0, -1), "shielded": True, "whole_edges": False}

#: Each option's other values, tried one at a time over the defaults.
VARIANTS = {
    "faces": [("material", "material"), ("empty", "material")],
    "d": [1, 60, 501, 1000, 1707],
    "different_polygons": [True],
    "metric": ["square", "projection"],
    "angle": [0.0, 45.0, 80.0, 135.0, 180.0],
    "zero_distance": ["never", "overlapping", "collinear_touching", "always"],
    "window": [(200, -1), (0, 600), (100, 900)],
    "shielded": [False],
    "whole_edges": [True],
}

#: The lane is set up on a real device here, so a CPU run (--device=cpu) DESELECTS this module
#: (conftest: the gpu marker) and never touches the card; unitsgpu-full (--device=gpu) runs it.
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _cpp_route():
    """The C++ route for the reads; the session's route put back after.

    Yields
    ------
    None
        Nothing.
    """
    # THE LANE ON ANY OPENCL DEVICE, a CPU one included: the kernels are what
    # is under test here, not the speed
    _kernel.lane_configure(allow_cpu_device=True)
    yield


def _region(path, layer):
    """One layer of a file as the merged region the route's kernels read.

    Returns
    -------
    davinci._kernel.Region
        The merged region.
    """
    import davinci

    return cpproute.region_of(davinci.Layout(path).read_layer(layer, 0).merged())


def _rows(region, options, lane):
    """One self-pool check of `region` as a set of marker rows.

    Parameters
    ----------
    region : davinci._kernel.Region
        The merged layer.
    options : dict
        ``DEFAULTS`` with some values replaced.
    lane : bool
        Offer the check to the device lane.

    Returns
    -------
    tuple
        ``(rows, lane calls made)``: the rows as a set of 8-tuples, and
        how many checks the lane answered during the call.
    """
    before = _kernel.lane_counters()["calls"]
    subject, partner = options["faces"]
    low, high = options["window"]
    columns = region.distance_pairs(
        None, subject, partner, "self", options["d"], False,
        options["different_polygons"], options["metric"], options["angle"],
        options["zero_distance"], low, high, options["shielded"],
        options["whole_edges"], False, lane_budget=BUDGET if lane else 0)
    rows = {tuple(int(v) for v in row) for row in np.asarray(columns).T}
    return rows, _kernel.lane_counters()["calls"] - before


def _assert_same(region, options):
    """The lane's rows are the CPU kernels' rows, and the lane answered.

    Parameters
    ----------
    region : davinci._kernel.Region
        The merged layer.
    options : dict
        The call's options.
    """
    want, untouched = _rows(region, options, lane=False)
    got, answered = _rows(region, options, lane=True)
    assert untouched == 0
    # whole-edge markers stay with the CPU kernels (lane/driver.cpp says why)
    assert answered == int(_cppgpu.lane_ready() and not options["whole_edges"])
    assert got == want, (
        f"{options}: {len(got - want)} lane-only rows "
        f"{sorted(got - want)[:3]}, {len(want - got)} CPU-only rows "
        f"{sorted(want - got)[:3]}")


def _one_at_a_time():
    """Every single-option variant over the defaults, with an id.

    Returns
    -------
    list of tuple
        ``(id, options)``.
    """
    cases = [("defaults", dict(DEFAULTS))]
    for name, values in VARIANTS.items():                     # loop-ok: fixed
        for value in values:                                  # loop-ok: fixed
            cases.append((f"{name}={value}", {**DEFAULTS, name: value}))
    return cases


def _sampled(count, seed):
    """`count` seeded combinations of every option's values.

    Returns
    -------
    list of tuple
        ``(id, options)``.
    """
    rng = random.Random(seed)
    cases = []
    for k in range(count):                                    # loop-ok: fixed
        options = {name: rng.choice([DEFAULTS[name]] + VARIANTS[name])
                   for name in DEFAULTS}                      # loop-ok: fixed
        cases.append((f"mix{k}", options))
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance scenes of ``test_cpproute_distance``, written once.

    Returns
    -------
    str
        The file's path.
    """
    return dist.write_scene(str(tmp_path_factory.mktemp("cpplane") / "scene.gds"))


@pytest.fixture(scope="module", params=[1, 2, 3])
def scene_layer(request, scene):
    """Each layer of the scenes as a merged region (1/0, 2/0, the holed ring).

    Returns
    -------
    davinci._kernel.Region
        The region.
    """
    return _region(scene, request.param)


class TestTheScenes:
    """The distance scenes, option by option and in combinations."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, scene_layer, case):
        _assert_same(scene_layer, case[1])

    @pytest.mark.parametrize("case", _sampled(24, 7), ids=lambda c: c[0])
    def test_combinations(self, scene_layer, case):
        _assert_same(scene_layer, case[1])

    def test_the_scene_fires(self, scene):
        """The differential means something only where rows are found."""
        rows, _answered = _rows(_region(scene, 1), DEFAULTS, lane=False)
        assert len(rows) >= 6
        rows, _answered = _rows(_region(scene, 1), {**DEFAULTS, "d": 1707}, lane=False)
        assert len(rows) > 20


def _random_shapes(seed, count=260, size=30000):
    """Seeded boxes, sloped triangles and convex quads in a square.

    Returns
    -------
    list of list
        Rings of ``(x, y)`` corners.
    """
    rng = random.Random(seed)
    shapes = []
    for _k in range(count):                                   # loop-ok: fixture
        x, y = rng.randrange(size), rng.randrange(size)
        kind = rng.random()
        if kind < 0.4:
            w, h = rng.randrange(40, 1500), rng.randrange(40, 1500)
            shapes.append([(x, y), (x, y + h), (x + w, y + h), (x + w, y)])
        elif kind < 0.7:
            pts = [(x + rng.randrange(-900, 900), y + rng.randrange(-900, 900))
                   for _p in range(3)]                        # loop-ok: fixture
            area = ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                    - (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1]))
            if area != 0:
                shapes.append(pts)
        else:
            import math

            r = rng.randrange(200, 1200)
            angles = sorted(rng.random() * 2 * math.pi for _p in range(4))  # loop-ok: fixture
            pts = [(x + round(r * math.cos(a)), y + round(r * math.sin(a)))
                   for a in angles]                           # loop-ok: fixture
            if len(set(pts)) == 4:
                shapes.append(pts)
    return shapes


@pytest.fixture(scope="module", params=[11, 12, 13])
def random_region(request, tmp_path_factory):
    """A seeded random scene on layer 1, as a merged region.

    Returns
    -------
    davinci._kernel.Region
        The region.
    """
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(1, 0, ring)
                    for ring in _random_shapes(request.param))  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("cpplane_random") / f"r{request.param}.gds")
    return _region(_layoutgen.write(path, g.library(g.structure("TOP", body))), 1)


class TestRandomScenes:
    """Sloped random scenes: irrational near parts, every option."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, random_region, case):
        _assert_same(random_region, case[1])

    @pytest.mark.parametrize("case", _sampled(12, 19), ids=lambda c: c[0])
    def test_combinations(self, random_region, case):
        _assert_same(random_region, case[1])


def test_a_dense_comb(tmp_path_factory):
    """Many shields per marker: a comb's teeth, every gap a space violation."""
    import _gdsgen as g
    import _layoutgen

    teeth = [[(k * 300, 200), (k * 300, 5000), (k * 300 + 150, 5000),
              (k * 300 + 150, 200)] for k in range(200)]       # loop-ok: fixture
    spine = [[(0, 0), (0, 200), (60000, 200), (60000, 0)]]
    body = b"".join(g.boundary(1, 0, ring) for ring in spine + teeth)  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("cpplane_comb") / "comb.gds")
    region = _region(_layoutgen.write(path, g.library(g.structure("TOP", body))), 1)
    for d in (160, 1000):                                     # loop-ok: two
        _assert_same(region, {**DEFAULTS, "d": d})


@pytest.fixture(scope="module")
def marker_combs(tmp_path_factory):
    """Eight separate combs, each producing many differently clipped markers."""
    import _gdsgen as g
    import _layoutgen

    rings = []
    for comb in range(8):                                    # loop-ok: fixture
        x = comb * 20000
        rings.append([(x, 0), (x, 200), (x + 7200, 200), (x + 7200, 0)])
        for tooth in range(24):                              # loop-ok: fixture
            left = x + tooth * 300
            top = 4000 + (tooth * 719) % 1000
            rings.append([(left, 200), (left, top), (left + 150, top), (left + 150, 200)])
    body = b"".join(g.boundary(1, 0, ring) for ring in rings)   # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("marker_combs") / "combs.gds")
    return _region(_layoutgen.write(path, g.library(g.structure("TOP", body))), 1)


def _ordered_rows(region, budget, pool="self"):
    """Return C++ marker rows unchanged, as a contiguous byte-comparison test view."""
    columns = region.distance_pairs(
        None, "empty", "empty", pool, 1000, False, False, "euclidian", 90.0,
        "touching", 0, -1, False, False, False, lane_budget=budget)
    return np.ascontiguousarray(np.asarray(columns).T)


@pytest.mark.parametrize("pool", ["self", "intra"])
def test_cpu_subject_rows_are_canonical(marker_combs, pool):
    """The CPU traversal is deterministic and duplicate-free without output sorting."""
    rows = _ordered_rows(marker_combs, 0, pool)
    assert len(rows) > 300
    # Uniqueness is independent of the native traversal order.
    canonical = np.unique(rows, axis=0)
    assert rows.shape == canonical.shape
    assert rows.tobytes() == _ordered_rows(marker_combs, 0, pool).tobytes()


@pytest.mark.parametrize("handoff", ["", "2", "1"])
@pytest.mark.parametrize("fail_read", [False, True])
def test_lane_row_bytes_repeat_and_equal_cpu(marker_combs, handoff, fail_read, monkeypatch):
    """Five device deliveries, including mixed and failed delivery, preserve row bytes."""
    monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", handoff)
    monkeypatch.setenv("DAVINCI_LANE_FAIL_READ_BACK", "1" if fail_read else "0")
    want = _ordered_rows(marker_combs, 0)
    assert len(want) > 300
    assert len(want) == len(np.unique(want, axis=0))
    before = _kernel.lane_counters()
    for _ in range(5):                                       # loop-ok: repetitions
        got = _ordered_rows(marker_combs, BUDGET)
        assert got.shape == want.shape
        assert got.tobytes() == want.tobytes()
    after = _kernel.lane_counters()
    ready = _kernel.lane_ready("space")
    # All subjects handed back means no row read, so the read-failure switch is inert.
    read_failed = fail_read and handoff != "1"
    assert after["calls"] - before["calls"] == 5 * int(ready and not read_failed)
    assert after["read_back_failures"] - before["read_back_failures"] == 5 * int(ready and read_failed)
    if ready and handoff and not read_failed:
        assert after["host_subjects"] > before["host_subjects"]
    if ready and handoff != "1" and not read_failed:
        assert after["device_markers"] > before["device_markers"]


def test_shuffled_lane_delivery_preserves_row_bytes(tmp_path):
    """The real C++ merge preserves order and duplicate winners without a device."""
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "distance-order"
    command = ["g++", "-std=c++20", "-O2", "-fopenmp", "-fwrapv", "-ffp-contract=off",
               "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
               "-I" + str(root / "src/kernel"),
               str(root / "src/kernel/tests/distance_order_harness.cpp"),
               str(root / "src/kernel/checks/pipeline.cpp"),
               str(root / "src/kernel/checks/pair_rules.cpp"), "-o", str(binary)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    for arguments in (["reject"], ["reject", "single"], ["reject", "mixed"]):
        run = subprocess.run([str(binary), *arguments], capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stdout + run.stderr
        assert run.stderr.count("WARNING: device answer rejected:") == 1
        unmatched = 2 if arguments[-1] == "mixed" else 1
        assert f"{unmatched} not produced by the CPU traversal -- recomputed on the CPU; please report this" in run.stderr

    run = subprocess.run([str(binary), "rect"], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr.count("WARNING: device answer rejected:") == 2


def _staggered_boxes():
    """Box pairs one above the other, shifted along x, at chosen gaps.

    Every pair is a box (0..1000 x 0..200) and one above it at gap ``h``,
    shifted by ``o`` along x, each pair in its own 6000-dbu square. With
    d = 500 the near parts end sqrt(d*d - h*h) beyond the other box's ends:
    an irrational root for most gaps, an exact one for h = 300 (r = 400)
    and h = 400 (r = 300), and offsets placed at, around and between those
    roots, so every rounding branch of the axis-parallel pair rules and
    every "reaches / does not reach" boundary is met.

    Returns
    -------
    list of list
        Rings of ``(x, y)`` corners.
    """
    gaps = [1, 99, 250, 299, 300, 301, 399, 400, 401, 498, 499]
    offsets = [-1400, -1300, -1001, -1000, -999, -700, -400, -301, -300, -299,
               0, 1, 299, 300, 301, 600, 999, 1000, 1001, 1300, 1301, 1399, 1400, 1401]
    rings = []
    for k, (h, o) in enumerate((h, o) for h in gaps for o in offsets):  # loop-ok: fixture
        x0, y0 = (k % 40) * 6000, (k // 40) * 6000
        rings.append([(x0, y0), (x0, y0 + 200), (x0 + 1000, y0 + 200), (x0 + 1000, y0)])
        width = 300 + (k * 37) % 900
        bx = x0 + o
        rings.append([(bx, y0 + 200 + h), (bx, y0 + 400 + h), (bx + width, y0 + 400 + h),
                      (bx + width, y0 + 200 + h)])
    return rings


def test_axis_parallel_pairs_at_every_rounding_boundary(tmp_path_factory):
    """Axis-parallel pairs near exact and irrational roots answer the CPU's rows."""
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(1, 0, ring) for ring in _staggered_boxes())  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("cpplane_staggered") / "staggered.gds")
    region = _region(_layoutgen.write(path, g.library(g.structure("TOP", body))), 1)
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 501},                 # loop-ok: fixture
                    {**DEFAULTS, "faces": ("material", "material")},
                    {**DEFAULTS, "window": (100, 900)}, {**DEFAULTS, "zero_distance": "never"},
                    {**DEFAULTS, "different_polygons": True}, {**DEFAULTS, "shielded": False}):
        _assert_same(region, options)
    rows, _answered = _rows(region, DEFAULTS, lane=False)
    assert len(rows) > 200


def _dense_rectangles(seed, count, size, lo, hi):
    """Seeded overlapping rectangles, half of them thin bars.

    Merged, they become rectilinear polygons with fingers and notches, where
    a marker between two edges of ONE polygon now and then has a shield
    whose verdict depends on which of the marker's parts leads.

    Returns
    -------
    list of list
        Rings of ``(x, y)`` corners.
    """
    rng = random.Random(seed)
    rings = []
    for _k in range(count):                                       # loop-ok: fixture
        x, y = rng.randrange(size), rng.randrange(size)
        w, h = rng.randrange(lo, hi), rng.randrange(lo, hi)
        if rng.random() < 0.5:
            w = rng.randrange(lo, lo + 200)
        rings.append([(x, y), (x, y + h), (x + w, y + h), (x + w, y)])
    return rings


def test_order_dependent_verdicts_of_one_polygon(tmp_path_factory):
    """One-polygon markers settled by the leading-part order answer the CPU's rows.

    The seeded scenes below make the lane settle such verdicts on the device
    (counted in ``ordered_records``): the rows must still be the CPU
    kernels', and the rule must have been met at least once.
    """
    import _gdsgen as g
    import _layoutgen

    folder = tmp_path_factory.mktemp("cpplane_order")
    ordered = _kernel.lane_counters()["ordered_records"]
    for seed in range(10):                                        # loop-ok: fixture
        for kind, shape in (("dense", (500, 20000, 100, 2500)), ("fingers", (300, 12000, 60, 1500))):  # loop-ok
            body = b"".join(g.boundary(1, 0, ring) for ring in _dense_rectangles(seed, *shape))  # loop-ok
            path = _layoutgen.write(str(folder / f"{kind}{seed}.gds"),
                                    g.library(g.structure("TOP", body)))
            region = _region(path, 1)
            for d in (200, 300, 450):                             # loop-ok: three
                _assert_same(region, {**DEFAULTS, "d": d})
    ordered = _kernel.lane_counters()["ordered_records"] - ordered
    assert (ordered > 0) == _cppgpu.lane_ready()


@pytest.mark.parametrize("every", [1, 2, 3])
def test_subjects_handed_back_are_answered_by_the_cpu(random_region, every, monkeypatch):
    """A call split between the device and the CPU pipeline answers the same.

    The random scenes are decided whole on the device; the lane's test
    switch hands back every ``every``-th subject too, which the CPU
    pipeline then answers in the same call.
    """
    monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", str(every))
    before = _kernel.lane_counters()["host_subjects"]
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707}, {**DEFAULTS, "angle": 80.0}):  # loop-ok: three
        _assert_same(random_region, options)
    handed = _kernel.lane_counters()["host_subjects"] - before
    assert (handed > 0) == _cppgpu.lane_ready()


@pytest.mark.parametrize("group", [1, 3, 64, 256])
def test_work_group_sizes_change_nothing(random_region, group, monkeypatch):
    """The kernels answer the same in groups of one, odd groups and large ones.

    ``DAVINCI_LANE_WORK_GROUP`` forces the work-items per group (within
    each kernel's limit on the device); the grid of groups then ranges
    from one group per work-item to a few large ones.
    """
    monkeypatch.setenv("DAVINCI_LANE_WORK_GROUP", str(group))
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707},             # loop-ok: three
                    {**DEFAULTS, "different_polygons": True}):
        _assert_same(random_region, options)


def test_the_lane_has_a_device_where_opencl_has_one():
    """With an OpenCL device of any kind, the lane is set up and named."""
    ready, reason = _kernel.lane_configure(allow_cpu_device=True)
    assert ready == _kernel.lane_ready()
    if ready:
        assert _kernel.lane_device()
        assert _kernel.lane_counters()["build_seconds"] >= 0.0
    else:
        assert reason and not _kernel.lane_device()


def test_without_a_budget_the_lane_is_not_asked(scene):
    """``lane_budget=0`` (the default) never reaches the lane."""
    region = _region(scene, 1)
    _rows_, answered = _rows(region, DEFAULTS, lane=False)
    assert answered == 0


#: The longest edge inside the lane's +-2**29 window is just under
#: 1,518,500,248 dbu long (a diagonal of 2**30 - 2 per axis); the lane
#: clamps a projection bound to 1,518,500,249, where its 64-bit square of
#: the bound still fits. Bounds at and past that, on either side, and past
#: 2**31, 2**32 and 2**40 (once wrong on the lane: its square overflowed).
_PAST_EVERY_EDGE = [1_518_500_249, 1_518_500_250, 1_600_000_000, 1 << 31, 1 << 32, 1 << 40]


@pytest.mark.parametrize("bound", _PAST_EVERY_EDGE)
def test_projection_bounds_past_every_edge(random_region, bound):
    """A projection bound no edge reaches: an upper one keeps every pair, a lower one none.

    The lane must answer such a check, and answer the CPU kernels' rows:
    the pairs of the open window for an upper bound, no pair for a lower
    one.
    """
    open_window, _answered = _rows(random_region, DEFAULTS, lane=False)
    assert len(open_window) > 0
    upper = {**DEFAULTS, "window": (0, bound)}
    lower = {**DEFAULTS, "window": (bound, -1)}
    _assert_same(random_region, upper)
    _assert_same(random_region, lower)
    assert _rows(random_region, upper, lane=True)[0] == open_window
    assert _rows(random_region, lower, lane=True)[0] == set()


@pytest.mark.parametrize("every", ["", "2"])
def test_a_failed_read_back_is_answered_by_the_cpu(random_region, every, monkeypatch):
    """The device answered but its rows could not be read back: the CPU's rows, no error.

    ``DAVINCI_LANE_FAIL_READ_BACK`` (the lane's test switch) makes the
    read-back report a device failure; the call then drops the device's
    rows and runs the CPU pipeline for every subject -- also the ones it
    had already answered for the device (``every``: subjects handed back
    first) -- and is counted as declined, not answered.
    """
    want, _answered = _rows(random_region, DEFAULTS, lane=False)
    if every:
        monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", every)
    monkeypatch.setenv("DAVINCI_LANE_FAIL_READ_BACK", "1")
    before = _kernel.lane_counters()
    got, answered = _rows(random_region, DEFAULTS, lane=True)
    after = _kernel.lane_counters()
    assert got == want and answered == 0
    failed = after["read_back_failures"] - before["read_back_failures"]
    assert failed == int(_kernel.lane_ready("space"))
    # Even without a device, this explicitly offered call is declined once.
    assert after["declined"] - before["declined"] == 1


#: Sets the lane up in a fresh interpreter (a process builds or loads the
#: kernels once) and says whether it is ready.
_CONFIGURE = ("from davinci import _kernel\n"
              "ready, reason = _kernel.lane_configure(allow_cpu_device=True)\n"
              "print(int(_kernel.lane_ready('space')) + int(_kernel.lane_ready('nets')))\n")


def _configure_fresh(cache):
    """Set the lane up in a new interpreter whose program cache is ``cache``.

    Returns
    -------
    int
        How many operation programs were ready there. A crash fails the test.
    """
    import os
    import subprocess
    import sys

    # the OpenCL route: its program cache is what these tests read (the CUDA routes' kernels
    # ship with the package and are never cached)
    env = {**os.environ, "DAVINCI_OPENCL_CACHE": str(cache), "DAVINCI_GPU_ROUTE": "opencl"}
    done = subprocess.run([sys.executable, "-c", _CONFIGURE], capture_output=True, text=True,
                          timeout=HANG_GUARD_S, env=env, check=False)
    assert done.returncode == 0, f"the lane's set-up died ({done.returncode}): {done.stderr[-2000:]}"
    return int(done.stdout.split()[-1])


@pytest.mark.slow
def test_a_damaged_program_cache_is_rebuilt(tmp_path):
    """A cached program cut short or damaged is never handed to the driver.

    A file cut to its first 4,096 bytes (a disk that filled while it was
    written) once crashed every later process inside the driver. The
    cache file carries its length and checksum, so each damaged copy is
    refused before the driver sees it: the next process builds the kernels
    from source, is ready, and writes a whole file again.
    """
    cache = tmp_path / "cache"
    ready = _configure_fresh(cache)
    cached = sorted(cache.glob("lane-*.bin")) if cache.exists() else []
    if not ready:
        assert not cached  # no device: nothing built, nothing cached
        return
    assert len(cached) == ready
    for program in cached:
        whole = program.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 0xFF
        for damaged in (whole[:min(4096, len(whole) // 2)], whole[:24], bytes(flipped)):
            program.write_bytes(damaged)
            assert _configure_fresh(cache) == ready
            rebuilt = program.read_bytes()
            assert rebuilt != damaged and len(rebuilt) > 24
    assert sorted(p.name for p in cache.iterdir()) == sorted(p.name for p in cached)  # no partial file left


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """A real fixture disagreement must remain visible even after CPU recovery."""
    yield
    from davinci import _kernel
    assert _kernel.lane_counters()["rejected_answers"] == 0
