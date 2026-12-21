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
"""The device lane's two-layer checks answer the CPU kernels' rows, byte for byte.

``Region.distance_pairs(other, ..., "two_layer", ..., lane_budget=...)``
offers a two-layer check (separation, enclosing, overlap: the subject
layer's edges against the other layer's) to the device lane
(``lane::run_two_layer_check``, ``src/kernel/checks/lane/lane.hpp``). Its
kernels pair the subject's edges with the intruder's over one edge grid and
shield each marker with the subject polygon's own edges and its pool; the
host puts the device's rows in the CPU pipeline's order -- subject, subject
edge, the cell of the subject's pool grid, partner edge -- and checks each
against the CPU pair rules. A subject whose CPU pool is gathered near its
edges only (a hollow one) is the CPU's from the start.

This module holds the two AS BYTES -- the same rows in the same order -- on
seeded random scenes of boxes, sloped triangles and convex quads (every
option one at a time and in combinations), on a spine whose pool is gridded
and whose partners are written out of order, on a frame (a hollow subject)
around boxes, and through hand-backs, a failed read-back and odd work-group
sizes. The lane is set up allowing a CPU OpenCL device, so every machine with
any OpenCL device runs the very kernels a GPU runs; on a machine with none,
the same calls run the CPU kernels alone and the option is shown inert.
"""

import random

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cpproute

#: Device bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The default options of one call, as ``Region.distance_pairs`` takes them.
DEFAULTS = {"faces": ("empty", "empty"), "d": 500, "metric": "euclidian", "angle": 90.0,
            "zero_distance": "touching", "window": (0, -1), "shielded": True, "whole_edges": False}

#: Each option's other values, tried one at a time over the defaults.
VARIANTS = {
    "faces": [("material", "material"), ("empty", "material"), ("material", "empty")],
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
    path = str(tmp_path_factory.mktemp("cpplane2") / f"{name}.gds")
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


def _rows(subject, other, options, budget):
    """One two-layer check as its marker rows, in the kernels' order.

    Returns
    -------
    tuple
        ``(rows, two-layer lane calls made)``: ``(n, 8)`` int64 rows as
        the call returns them, and how many two-layer checks the lane
        answered during the call.
    """
    before = _kernel.lane_counters()["two_layer_calls"]
    first, second = options["faces"]
    low, high = options["window"]
    columns = subject.distance_pairs(
        other, first, second, "two_layer", options["d"], False, False, options["metric"],
        options["angle"], options["zero_distance"], low, high, options["shielded"],
        options["whole_edges"], True, lane_budget=budget)
    rows = np.ascontiguousarray(np.asarray(columns, dtype=np.int64).T)
    return rows, _kernel.lane_counters()["two_layer_calls"] - before


def _assert_same(subject, other, options):
    """The lane's rows are the CPU kernels' rows, byte for byte, and the lane answered.

    Returns
    -------
    numpy.ndarray
        The CPU kernels' rows.
    """
    want, untouched = _rows(subject, other, options, 0)
    got, answered = _rows(subject, other, options, BUDGET)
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


@pytest.fixture(scope="module", params=[21, 22, 23])
def random_pair(request, tmp_path_factory):
    """A seeded random scene on layers 1 and 2, as two merged regions.

    Returns
    -------
    tuple
        ``(subject, intruder)`` regions.
    """
    rng = random.Random(request.param)
    path = _write(tmp_path_factory, f"r{request.param}",
                  {1: _random_shapes(rng, 220, 30000), 2: _random_shapes(rng, 220, 30000)})
    return _region(path, 1), _region(path, 2)


class TestRandomScenes:
    """Sloped random scenes: irrational near parts, every option."""

    @pytest.mark.parametrize("case", _one_at_a_time(), ids=lambda c: c[0])
    def test_one_option_at_a_time(self, random_pair, case):
        _assert_same(*random_pair, case[1])

    @pytest.mark.parametrize("case", _sampled(16, 29), ids=lambda c: c[0])
    def test_combinations(self, random_pair, case):
        _assert_same(*random_pair, case[1])

    def test_the_scenes_fire(self, random_pair):
        """The differential means something only where rows are found."""
        rows, _answered = _rows(*random_pair, DEFAULTS, 0)
        assert len(rows) > 50


@pytest.fixture(scope="module")
def spine(tmp_path_factory):
    """A long spine on 1/0 under 120 teeth on 2/0, the teeth written out of order.

    Returns
    -------
    tuple
        ``(subject, intruder)`` regions.

    Notes
    -----
    The spine's top edge faces every tooth's bottom edge 100 dbu above it,
    so the spine's pool holds every tooth edge near it -- far more than the
    64 the CPU scans directly -- and the CPU meets the pairs of that one
    subject edge cell by cell of the pool's grid, then by partner edge
    within a cell. The teeth are shuffled in the file, so that order is not
    the partner edges' order: the device's rows must be put in the CPU's.
    """
    rng = random.Random(5)
    teeth = [[(k * 300, 300), (k * 300, 2000 + (k * 719) % 900),
              (k * 300 + 150, 2000 + (k * 719) % 900), (k * 300 + 150, 300)]
             for k in range(120)]                             # loop-ok: fixture
    rng.shuffle(teeth)
    path = _write(tmp_path_factory, "spine", {1: [[(0, 0), (0, 200), (36000, 200), (36000, 0)]], 2: teeth})
    return _region(path, 1), _region(path, 2)


def test_a_gridded_pool_keeps_the_cpu_order(spine):
    """One subject edge, many partners in many cells: the CPU's order, byte for byte."""
    rows = _assert_same(*spine, {**DEFAULTS, "d": 150})
    assert len(rows) == 120
    # the CPU's order is the pool grid's, not the file's: the rows are not in tooth order
    lefts = rows[:, 4:8:2].min(axis=1)
    assert np.all(np.diff(lefts) > 0), "the spine's rows follow its pool grid's cells from the left"
    for d in (101, 400, 1707):                                # loop-ok: three
        _assert_same(*spine, {**DEFAULTS, "d": d})
    _assert_same(*spine[::-1], {**DEFAULTS, "d": 150})


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    """A frame on 1/0 (a hollow subject) around boxes on 2/0, and boxes on 1/0 beside them.

    Returns
    -------
    tuple
        ``(subject, intruder)`` regions.

    Notes
    -----
    A frame 60,000 dbu wide and 400 thick is hollow for d up to 468 (its box
    grown by d is more than 8x its edges' boxes grown by d: 60,000 > 128 d).
    """
    outer = [(0, 0), (0, 60000), (60000, 60000), (60000, 0)]
    inner = [(400, 400), (59600, 400), (59600, 59600), (400, 59600)]
    boxes = [[(x, y), (x, y + 500), (x + 500, y + 500), (x + 500, y)]
             for x in range(600, 59000, 2800) for y in range(600, 59000, 2800)]  # loop-ok: fixture
    beside = [[(x + 700, y), (x + 700, y + 300), (x + 1000, y + 300), (x + 1000, y)]
              for x in range(600, 59000, 2800) for y in range(600, 59000, 2800)]  # loop-ok: fixture
    path = _write(tmp_path_factory, "frame", {1: [outer + [outer[0]] + inner + [inner[0]]] + beside, 2: boxes})
    return _region(path, 1), _region(path, 2)


def test_a_hollow_subject_is_the_cpus(frame):
    """The frame's pool is the CPU grid's to say: the CPU answers it, the device the rest."""
    before = _kernel.lane_counters()["host_subjects"]
    for d in (250, 450):                                      # loop-ok: two
        rows = _assert_same(*frame, {**DEFAULTS, "d": d})
        assert len(rows) > 0
    handed = _kernel.lane_counters()["host_subjects"] - before
    assert (handed >= 2) == _cppgpu.lane_ready()


@pytest.mark.parametrize("every", [1, 2, 3])
def test_subjects_handed_back_are_answered_by_the_cpu(random_pair, every, monkeypatch):
    """A call split between the device and the CPU pipeline answers the same bytes."""
    monkeypatch.setenv("DAVINCI_LANE_HAND_BACK", str(every))
    before = _kernel.lane_counters()["host_subjects"]
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707}, {**DEFAULTS, "faces": ("material", "material")}):  # loop-ok: three
        _assert_same(*random_pair, options)
    handed = _kernel.lane_counters()["host_subjects"] - before
    assert (handed > 0) == _cppgpu.lane_ready()


def test_a_failed_read_back_is_answered_by_the_cpu(random_pair, monkeypatch):
    """A device lost while its rows are read back: the CPU pipeline answers every subject."""
    monkeypatch.setenv("DAVINCI_LANE_FAIL_READ_BACK", "1")
    before = _kernel.lane_counters()
    want, _untouched = _rows(*random_pair, DEFAULTS, 0)
    got, answered = _rows(*random_pair, DEFAULTS, BUDGET)
    after = _kernel.lane_counters()
    assert got.tobytes() == want.tobytes()
    ready = _cppgpu.lane_ready()
    assert answered == 0
    assert after["read_back_failures"] - before["read_back_failures"] == int(ready)


@pytest.mark.parametrize("group", [1, 3, 64, 256])
def test_work_group_sizes_change_nothing(random_pair, group, monkeypatch):
    """The kernels answer the same in groups of one, odd groups and large ones."""
    monkeypatch.setenv("DAVINCI_LANE_WORK_GROUP", str(group))
    for options in ({**DEFAULTS}, {**DEFAULTS, "d": 1707}, {**DEFAULTS, "metric": "projection"}):  # loop-ok: three
        _assert_same(*random_pair, options)


def test_without_a_budget_the_lane_is_not_asked(spine):
    """No budget, no device call: the CPU kernels alone."""
    before = _kernel.lane_counters()
    _rows(*spine, DEFAULTS, 0)
    after = _kernel.lane_counters()
    assert after["two_layer_calls"] == before["two_layer_calls"]
    assert after["declined"] == before["declined"]


@pytest.fixture(scope="module", autouse=True)
def no_rejected_device_answers():
    """A device row the CPU rules do not produce must stay visible, even after recovery."""
    before = _kernel.lane_counters()["rejected_answers"]
    yield
    assert _kernel.lane_counters()["rejected_answers"] == before
