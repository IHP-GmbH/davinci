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
"""The device lane's net-constrained checks answer the CPU kernels' rows, byte for byte.

``Region.distance_pairs(..., net_match=..., subject_nets=..., partner_nets=...,
lane_budget=...)`` with ``net_match`` "same" or "different" -- ``props_eq`` /
``props_ne`` between ``nets`` answers -- offers a one-layer check (space,
isolated) or a two-layer one (separation, enclosing, overlap) under its net
constraint to the device lane (``lane::SelfCheck::net_match``,
``src/kernel/checks/lane/lane.hpp``). Under "same" a subject meets only the
polygons of its own net, as partners and as shields; under "different" only
polygons of other nets are partners, a polygon's own pairs are none, and on
one layer a pair is dropped only when a shield stands in BOTH of its
polygons' views (a shield of the partner's own net hides nothing). The host
re-derives every device row with the CPU pair rules and checks its two nets.

This module holds the two AS BYTES -- the same rows in the same order -- on
seeded random scenes with seeded nets (a few nets, so both constraints find
pairs; one net; a net per polygon), every option, the two views on a scene
built for them, one-polygon verdicts whose order the CPU settles, hand-backs
and odd work-group sizes. The lane is set up allowing a CPU OpenCL device, so
every machine with any OpenCL device runs the very kernels a GPU runs; on a
machine with none, the same calls run the CPU kernels alone.
"""

import random

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cpproute

#: Device bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The default options of one call, as ``Region.distance_pairs`` takes them.
DEFAULTS = {"faces": ("empty", "empty"), "d": 500, "different_polygons": False, "metric": "euclidian",
            "angle": 90.0, "zero_distance": "touching", "window": (0, -1), "shielded": True,
            "whole_edges": False}

#: Each option's other values, tried one at a time over the defaults.
VARIANTS = {
    "faces": [("material", "material"), ("empty", "material")],
    "d": [1, 60, 501, 1707],
    "different_polygons": [True],
    "metric": ["square", "projection"],
    "angle": [0.0, 80.0, 135.0],
    "zero_distance": ["never", "overlapping", "always"],
    "window": [(200, -1), (100, 900)],
    "shielded": [False],
    "whole_edges": [True],
}

#: The lane is set up on a real device here, so a CPU run (--device=cpu) DESELECTS this module
#: (conftest: the gpu marker) and never touches the card; unitsgpu-full (--device=gpu) runs it.
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _any_device():
    """The lane on any OpenCL device, a CPU one included: the kernels are under test."""
    _kernel.lane_configure(allow_cpu_device=True)


def _write(tmp_path_factory, name, layers):
    """Write rings per layer into one flat file.

    Parameters
    ----------
    layers : dict
        ``{layer: [ring, ...]}``.

    Returns
    -------
    str
        The file's path.
    """
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(layer, 0, ring) for layer, rings in layers.items()  # loop-ok: fixture
                    for ring in rings)                                          # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("cpplane_nets") / f"{name}.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _region(path, layer):
    """One layer of a file as the merged region the route's kernels read.

    Returns
    -------
    davinci._kernel.Region
        The merged region.
    """
    import davinci

    return cpproute.region_of(davinci.Layout(path).read_layer(layer, 0).merged())


def _nets(region, seed, count):
    """Seeded nets, one per polygon of `region`, drawn from `count` values.

    Returns
    -------
    numpy.ndarray
        int64 nets; ``count`` 0 gives every polygon a net of its own.
    """
    if count == 0:
        return np.arange(region.count(), dtype=np.int64) * 7 + 3
    return np.random.default_rng(seed).integers(0, count, region.count()).astype(np.int64) * 11 - 5


def _rows(subject, other, nets, match, options, budget):
    """One check under a net constraint, as its marker rows in the kernels' order.

    Returns
    -------
    tuple
        ``(rows, net-constrained lane calls made)``: ``(n, 8)`` int64 rows as
        the call returns them.
    """
    before = _kernel.lane_counters()["net_check_calls"]
    first, second = options["faces"]
    low, high = options["window"]
    columns = subject.distance_pairs(
        other, first, second, "self" if other is None else "two_layer", options["d"], False,
        options["different_polygons"] and other is None, options["metric"], options["angle"],
        options["zero_distance"], low, high, options["shielded"], options["whole_edges"], True,
        net_match=match, subject_nets=nets[0], partner_nets=nets[1], lane_budget=budget)
    rows = np.ascontiguousarray(np.asarray(columns, dtype=np.int64).T)
    return rows, _kernel.lane_counters()["net_check_calls"] - before


def _assert_same(subject, other, nets, match, options):
    """The lane's rows are the CPU kernels' rows, byte for byte, and the lane answered.

    Returns
    -------
    numpy.ndarray
        The CPU kernels' rows.
    """
    want, untouched = _rows(subject, other, nets, match, options, 0)
    got, answered = _rows(subject, other, nets, match, options, BUDGET)
    assert untouched == 0
    # whole-edge markers stay with the CPU kernels (lane/driver.cpp says why)
    assert answered == int(_cppgpu.lane_ready() and not options["whole_edges"])
    assert got.shape == want.shape, f"{match} {options}: {len(got)} lane rows, {len(want)} CPU rows"
    assert got.tobytes() == want.tobytes(), f"{match} {options}: same count, different rows or order"
    return want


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
    return [(f"mix{k}", {name: rng.choice([DEFAULTS[name]] + VARIANTS[name]) for name in DEFAULTS})  # loop-ok
            for k in range(count)]                                                               # loop-ok


def _random_shapes(rng, count, size):
    """Seeded boxes, sloped triangles and convex quads in a square.

    Returns
    -------
    list of list
        Rings of ``(x, y)`` corners.
    """
    import math

    shapes = []
    for _k in range(count):                                   # loop-ok: fixture
        x, y = rng.randrange(size), rng.randrange(size)
        kind = rng.random()
        if kind < 0.45:
            w, h = rng.randrange(40, 1500), rng.randrange(40, 1500)
            shapes.append([(x, y), (x, y + h), (x + w, y + h), (x + w, y)])
        elif kind < 0.75:
            pts = [(x + rng.randrange(-900, 900), y + rng.randrange(-900, 900)) for _p in range(3)]  # loop-ok
            if (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) != (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1]):
                shapes.append(pts)
        else:
            r = rng.randrange(200, 1200)
            angles = sorted(rng.random() * 2 * math.pi for _p in range(4))  # loop-ok: fixture
            pts = [(x + round(r * math.cos(a)), y + round(r * math.sin(a))) for a in angles]  # loop-ok: fixture
            if len(set(pts)) == 4:
                shapes.append(pts)
    return shapes


@pytest.fixture(scope="module", params=[31, 32])
def scene(request, tmp_path_factory):
    """A seeded random scene on layers 1 and 2, as two merged regions with seeded nets.

    Returns
    -------
    tuple
        ``(subject, intruder, subject nets, intruder nets)``; three nets
        shared by both layers, so both constraints find pairs.
    """
    rng = random.Random(request.param)
    path = _write(tmp_path_factory, f"r{request.param}",
                  {1: _random_shapes(rng, 240, 30000), 2: _random_shapes(rng, 240, 30000)})
    subject, intruder = _region(path, 1), _region(path, 2)
    return subject, intruder, _nets(subject, request.param, 3), _nets(intruder, request.param + 100, 3)


@pytest.mark.parametrize("match", ["same", "different"])
class TestOneLayer:
    """``space`` / ``isolated`` under a net constraint: every option, the CPU's rows."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, scene, match, case):
        _assert_same(scene[0], None, (scene[2], None), match, case[1])

    @pytest.mark.parametrize("case", _sampled(10, 37), ids=lambda c: c[0])
    def test_combinations(self, scene, match, case):
        _assert_same(scene[0], None, (scene[2], None), match, case[1])

    @pytest.mark.parametrize("count", [1, 0])
    def test_one_net_and_a_net_each(self, scene, match, count):
        """One net for all (no pairs under "different") and a net per polygon."""
        rows = _assert_same(scene[0], None, (_nets(scene[0], 5, count), None), match, DEFAULTS)
        if match == "different" and count == 1:
            assert len(rows) == 0


@pytest.mark.parametrize("match", ["same", "different"])
class TestTwoLayers:
    """``separation`` / ``enclosing`` / ``overlap`` under a net constraint."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, scene, match, case):
        _assert_same(scene[0], scene[1], (scene[2], scene[3]), match, case[1])

    @pytest.mark.parametrize("case", _sampled(10, 41), ids=lambda c: c[0])
    def test_combinations(self, scene, match, case):
        _assert_same(scene[0], scene[1], (scene[2], scene[3]), match, case[1])


def test_the_scenes_fire(scene):
    """The differential means something only where each constraint finds rows."""
    for match in ("same", "different"):                       # loop-ok: two
        one, _calls = _rows(scene[0], None, (scene[2], None), match, DEFAULTS, 0)
        two, _calls = _rows(scene[0], scene[1], (scene[2], scene[3]), match, DEFAULTS, 0)
        assert len(one) > 10 and len(two) > 10


def _box(x0, y0, x1, y1):
    """A box ring, clockwise from the lower left.

    Returns
    -------
    list of tuple
        Four corners.
    """
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


@pytest.fixture(scope="module")
def row_of_three(tmp_path_factory):
    """Rows of three boxes A, S, B side by side: S, taller, stands between A and B.

    Returns
    -------
    tuple
        ``(region, role)``: forty rows, each its own 3000-dbu strip, and per
        polygon of the merged region (its own order) 0 for A, 1 for S, 2 for
        B, read from its left edge.
    """
    rings = []
    for k in range(40):                                       # loop-ok: fixture
        y = k * 3000
        rings += [_box(0, y, 100, y + 100), _box(200, y - 50, 300, y + 150), _box(400, y, 500, y + 100)]
    region = _region(_write(tmp_path_factory, "three", {1: rings}), 1)
    x, _y, sizes = region.rings()
    starts = np.concatenate([[0], np.cumsum(np.asarray(sizes))[:-1]]).astype(np.int64)
    lefts = np.minimum.reduceat(np.asarray(x, dtype=np.int64), starts)
    return region, np.searchsorted(np.array([0, 200, 400]), lefts)


def _nets_of_roles(row_of_three, nets_of_three):
    """The nets of A, S and B given per role, laid on the region's polygons.

    Returns
    -------
    numpy.ndarray
        int64 net per polygon.
    """
    return np.asarray(nets_of_three, dtype=np.int64)[row_of_three[1]]


@pytest.mark.parametrize("nets_of_three, want_ab", [((1, 2, 2), True), ((1, 3, 2), False), ((1, 1, 2), True)])
def test_a_shield_counts_in_the_views_that_hold_it(row_of_three, nets_of_three, want_ab):
    """Under "different", A-B is dropped only when S hides it in both A's and B's views.

    S of B's own net stands in A's view only, S of A's own net in B's view
    only: A-B stays (as the reference reports it). S of a third net stands in
    both: A-B goes. The lane's rows are the CPU's bytes either way.
    """
    nets = _nets_of_roles(row_of_three, nets_of_three)
    rows = _assert_same(row_of_three[0], None, (nets, None), "different", {**DEFAULTS, "d": 450})
    # A-B rows: a marker edge on x = 100 facing one on x = 400
    sides = {tuple(sorted((min(r[0], r[2]), min(r[4], r[6])))) for r in rows.tolist()}  # loop-ok: rows
    assert ((100, 400) in sides) == want_ab


def test_a_shield_of_another_net_hides_nothing_under_same(row_of_three):
    """Under "same", S of another net is not in A's pool: A-B of one net is reported."""
    nets = _nets_of_roles(row_of_three, (4, 9, 4))
    rows = _assert_same(row_of_three[0], None, (nets, None), "same", {**DEFAULTS, "d": 450})
    assert len(rows) == 40


def _dense_rectangles(seed, count, size, lo, hi):
    """Seeded overlapping rectangles, half of them thin bars (fingers and notches once merged).

    Returns
    -------
    list of list
        Rings of ``(x, y)`` corners.
    """
    rng = random.Random(seed)
    rings = []
    for _k in range(count):                                   # loop-ok: fixture
        x, y = rng.randrange(size), rng.randrange(size)
        w, h = rng.randrange(lo, hi), rng.randrange(lo, hi)
        if rng.random() < 0.5:
            w = rng.randrange(lo, lo + 200)
        rings.append([(x, y), (x, y + h), (x + w, y + h), (x + w, y)])
    return rings


def test_order_dependent_verdicts_of_one_polygon_go_to_the_cpu(tmp_path_factory):
    """Under "same" a one-polygon verdict whose order matters is the CPU's: the same rows.

    The scenes are test_cpplane.py's, where the plain lane settles such
    verdicts on the device; under "same" the subject goes back to the CPU,
    whose scan set holds only its net's neighbours.
    """
    before = _kernel.lane_counters()["host_subjects"]
    for seed in range(10):                                    # loop-ok: fixture
        for kind, shape in (("dense", (500, 20000, 100, 2500)), ("fingers", (300, 12000, 60, 1500))):  # loop-ok
            region = _region(_write(tmp_path_factory, f"{kind}{seed}", {1: _dense_rectangles(seed, *shape)}), 1)
            for count in (1, 2):                              # loop-ok: one net, two nets
                for d in (200, 300, 450):                     # loop-ok: three
                    _assert_same(region, None, (_nets(region, seed, count), None), "same", {**DEFAULTS, "d": d})
    assert (_kernel.lane_counters()["host_subjects"] > before) == _cppgpu.lane_ready()


@pytest.mark.parametrize("every", [1, 3])
def test_subjects_handed_back_are_answered_by_the_cpu(scene, every, monkeypatch):
    """A call split between the device and the CPU pipeline answers the same bytes."""
    monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", str(every))
    before = _kernel.lane_counters()["host_subjects"]
    for match in ("same", "different"):                       # loop-ok: two
        _assert_same(scene[0], None, (scene[2], None), match, DEFAULTS)
        _assert_same(scene[0], scene[1], (scene[2], scene[3]), match, DEFAULTS)
    assert (_kernel.lane_counters()["host_subjects"] > before) == _cppgpu.lane_ready()


@pytest.mark.parametrize("group", [1, 3, 256])
def test_work_group_sizes_change_nothing(scene, group, monkeypatch):
    """The kernels answer the same in groups of one, odd groups and large ones."""
    monkeypatch.setenv("DAVINCI_LANE_WORK_GROUP", str(group))
    for match in ("same", "different"):                       # loop-ok: two
        _assert_same(scene[0], None, (scene[2], None), match, {**DEFAULTS, "d": 1707})
        _assert_same(scene[0], scene[1], (scene[2], scene[3]), match, DEFAULTS)


def test_a_net_past_int32_is_answered_by_the_cpu(scene):
    """The device compares nets as int32: a wider net declines the call, the CPU answers."""
    nets = scene[2].copy()
    nets[0] = 1 << 40
    want, _untouched = _rows(scene[0], None, (nets, None), "different", DEFAULTS, 0)
    before = _kernel.lane_counters()["declined"]
    got, answered = _rows(scene[0], None, (nets, None), "different", DEFAULTS, BUDGET)
    assert answered == 0
    assert got.tobytes() == want.tobytes()
    if _cppgpu.lane_ready():
        assert _kernel.lane_counters()["declined"] - before == 1


@pytest.fixture(scope="module", autouse=True)
def no_rejected_device_answers():
    """A device row the CPU rules or nets do not produce must stay visible, even after recovery."""
    before = _kernel.lane_counters()["rejected_answers"]
    yield
    assert _kernel.lane_counters()["rejected_answers"] == before
