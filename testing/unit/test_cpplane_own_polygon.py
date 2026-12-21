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
"""The device lane's own-polygon checks answer the CPU kernels' rows, byte for byte.

``Region.distance_pairs(None, ..., "intra", ..., lane_budget=...)`` offers
an own-polygon check (``width``, ``notch``: a polygon's edges against its own
edges) to the device lane (``lane::run_self_check`` with
``SelfCheck::own_polygon``). The self-pool kernels take it with a subject's
partners, shields and scan set limited to its own polygon's edges; the host
puts the device's rows in the CPU pipeline's order, re-deriving each row's
marker (``key_device_subject`` with an own-polygon pool).

This module holds the two AS BYTES -- the same rows in the same order -- on
seeded random scenes of boxes, sloped triangles and convex quads merged into
one layer (every option one at a time and in combinations), on combs whose
teeth make many width and notch markers of one polygon (a pool past the 64
edges the CPU scans directly, so its grid orders the rows), and through
hand-backs, a failed read-back and odd work-group sizes. The lane is set up
allowing a CPU OpenCL device; on a machine with no OpenCL device the calls
run the CPU kernels alone and the option is shown inert.
"""

import random

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cpproute

#: Device bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The default options of one call, as ``Region.distance_pairs`` takes them (a width check).
DEFAULTS = {"faces": ("material", "material"), "d": 500, "metric": "euclidian", "angle": 90.0,
            "zero_distance": "touching", "window": (0, -1), "shielded": True, "whole_edges": False}

#: Each option's other values, tried one at a time over the defaults.
VARIANTS = {
    "faces": [("empty", "empty"), ("empty", "material")],
    "d": [1, 60, 501, 1707],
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
def _any_device():
    """The lane on any OpenCL device, a CPU one included: the kernels are under test."""
    _kernel.lane_configure(allow_cpu_device=True)


def _region(rings, tmp_path_factory, name):
    """Rings on 1/0 written to a file, read back as the merged region the kernels read.

    Returns
    -------
    davinci._kernel.Region
        The merged region.
    """
    import _gdsgen as g
    import _layoutgen

    import davinci

    body = b"".join(g.boundary(1, 0, ring) for ring in rings)  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("cpplane_own") / f"{name}.gds")
    _layoutgen.write(path, g.library(g.structure("TOP", body)))
    return cpproute.region_of(davinci.Layout(path).read_layer(1, 0).merged())


def _rows(region, options, budget):
    """One own-polygon check as its marker rows, in the kernels' order.

    Returns
    -------
    tuple
        ``(rows, own-polygon lane calls made)``.
    """
    before = _kernel.lane_counters()["own_polygon_calls"]
    first, second = options["faces"]
    low, high = options["window"]
    columns = region.distance_pairs(
        None, first, second, "intra", options["d"], False, False, options["metric"],
        options["angle"], options["zero_distance"], low, high, options["shielded"],
        options["whole_edges"], True, lane_budget=budget)
    rows = np.ascontiguousarray(np.asarray(columns, dtype=np.int64).T)
    return rows, _kernel.lane_counters()["own_polygon_calls"] - before


def _assert_same(region, options):
    """The lane's rows are the CPU kernels' rows, byte for byte, and the lane answered.

    Returns
    -------
    numpy.ndarray
        The CPU kernels' rows.
    """
    want, untouched = _rows(region, options, 0)
    got, answered = _rows(region, options, BUDGET)
    assert untouched == 0
    # whole-edge markers stay with the CPU kernels (lane/driver.cpp says why)
    assert answered == int(_cppgpu.lane_ready() and not options["whole_edges"])
    assert got.shape == want.shape, f"{options}: {len(got)} lane rows, {len(want)} CPU rows"
    assert got.tobytes() == want.tobytes(), f"{options}: same count, different rows or order"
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
    cases = []
    for k in range(count):                                    # loop-ok: fixed
        options = {name: rng.choice([DEFAULTS[name]] + VARIANTS[name])
                   for name in DEFAULTS}                      # loop-ok: fixed
        cases.append((f"mix{k}", options))
    return cases


def _random_shapes(rng, count, size):
    """Seeded boxes, sloped triangles and convex quads in a square (they merge into larger polygons).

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
            pts = [(x + rng.randrange(-900, 900), y + rng.randrange(-900, 900))
                   for _p in range(3)]                        # loop-ok: fixture
            area = ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                    - (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1]))
            if area != 0:
                shapes.append(pts)
        else:
            r = rng.randrange(200, 1200)
            angles = sorted(rng.random() * 2 * math.pi for _p in range(4))  # loop-ok: fixture
            pts = [(x + round(r * math.cos(a)), y + round(r * math.sin(a)))
                   for a in angles]                           # loop-ok: fixture
            if len(set(pts)) == 4:
                shapes.append(pts)
    return shapes


@pytest.fixture(scope="module", params=[31, 32, 33])
def random_layer(request, tmp_path_factory):
    """A seeded random scene on 1/0, merged (overlaps make larger, notched polygons).

    Returns
    -------
    davinci._kernel.Region
        The region.
    """
    rng = random.Random(request.param)
    return _region(_random_shapes(rng, 400, 20000), tmp_path_factory, f"r{request.param}")


class TestRandomScenes:
    """Sloped random scenes: irrational near parts, every option."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, random_layer, case):
        _assert_same(random_layer, case[1])

    @pytest.mark.parametrize("case", _sampled(16, 37), ids=lambda c: c[0])
    def test_combinations(self, random_layer, case):
        _assert_same(random_layer, case[1])

    def test_the_scenes_fire(self, random_layer):
        """The differential means something only where rows are found."""
        rows, _answered = _rows(random_layer, DEFAULTS, 0)
        assert len(rows) > 50


@pytest.fixture(scope="module")
def combs(tmp_path_factory):
    """Six combs on 1/0, each one polygon of 40 teeth of varied width, height and gap.

    Returns
    -------
    davinci._kernel.Region
        The region.

    Notes
    -----
    Each comb is a spine and its teeth merged into one polygon of over 160
    edges, past the 64 the CPU scans directly: its pool grid orders the
    rows. Teeth narrower than the rule are width markers; gaps narrower
    than it, notch markers.
    """
    rng = random.Random(41)
    rings = []
    for comb in range(6):                                     # loop-ok: fixture
        x0 = comb * 30000
        rings.append([(x0, 0), (x0, 300), (x0 + 24000, 300), (x0 + 24000, 0)])
        left = x0
        for _tooth in range(40):                              # loop-ok: fixture
            width = rng.randrange(80, 700)
            top = rng.randrange(1500, 6000)
            rings.append([(left, 250), (left, top), (left + width, top), (left + width, 250)])
            left += width + rng.randrange(60, 600)
    return _region(rings, tmp_path_factory, "combs")


@pytest.mark.parametrize("faces", [("material", "material"), ("empty", "empty")])
@pytest.mark.parametrize("d", [150, 500, 1707])
def test_combs_keep_the_cpu_order(combs, faces, d):
    """Many markers of one polygon, a gridded pool: the CPU's order, byte for byte."""
    rows = _assert_same(combs, {**DEFAULTS, "faces": faces, "d": d})
    assert len(rows) > 0


@pytest.mark.parametrize("every", [1, 2, 3])
def test_subjects_handed_back_are_answered_by_the_cpu(random_layer, every, monkeypatch):
    """A call split between the device and the CPU pipeline answers the same bytes."""
    monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", str(every))
    before = _kernel.lane_counters()["host_subjects"]
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707}, {**DEFAULTS, "faces": ("empty", "empty")}):  # loop-ok: three
        _assert_same(random_layer, options)
    handed = _kernel.lane_counters()["host_subjects"] - before
    assert (handed > 0) == _cppgpu.lane_ready()


def test_a_failed_read_back_is_answered_by_the_cpu(random_layer, monkeypatch):
    """A device lost while its rows are read back: the CPU pipeline answers every subject."""
    monkeypatch.setenv("DAVINCI_LANE_FAIL_READ_BACK", "1")
    before = _kernel.lane_counters()
    want, _untouched = _rows(random_layer, DEFAULTS, 0)
    got, answered = _rows(random_layer, DEFAULTS, BUDGET)
    after = _kernel.lane_counters()
    assert got.tobytes() == want.tobytes()
    assert answered == 0
    assert after["read_back_failures"] - before["read_back_failures"] == int(_cppgpu.lane_ready())


@pytest.mark.parametrize("group", [1, 3, 64, 256])
def test_work_group_sizes_change_nothing(random_layer, group, monkeypatch):
    """The kernels answer the same in groups of one, odd groups and large ones."""
    monkeypatch.setenv("DAVINCI_LANE_WORK_GROUP", str(group))
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707}, {**DEFAULTS, "metric": "projection"}):  # loop-ok: three
        _assert_same(random_layer, options)


@pytest.fixture(scope="module", autouse=True)
def no_rejected_device_answers():
    """A device row the CPU rules do not produce must stay visible, even after recovery."""
    before = _kernel.lane_counters()["rejected_answers"]
    yield
    assert _kernel.lane_counters()["rejected_answers"] == before
