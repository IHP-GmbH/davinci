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
"""The device lane's AREA relations answer the CPU's rows, byte for byte.

``Region.rows_sharing_area_device`` (``bridge::rows_sharing_area_on_device``)
answers ``not_outside`` / ``outside`` / ``overlapping`` between two MERGED
regions: the polygon pairs sharing a POINT come from the nets' device join
(``filtering::device_polygon_pairs``, the pairs of
``Region.interacting_device``: every pair the device decided re-derived on
the host), and only the receiver polygons in some pair are decided, by
``Region.rows_sharing_area``'s own area test with the argument read whole;
every other polygon shares no area. Sharing area is sharing a point, and
the area test answers "shares" only for a polygon holding a point of the
argument (``test_area_relation_route.py`` checks that property on the CPU
alone), so the rows are the CPU's.

This module holds the two AS BYTES -- both forms -- on hand-built pairs
(touches, overlap, containment both ways, a gap of one unit, sloped touches
and crossings, an off-grid sliver and a one-unit spike the grid rule
decides), on a frame with a hole on either side, and on a seeded scene; and
it shows the calls the lane leaves to the CPU (a coordinate past +-2**29, no
lane options, a host budget too small, a join below its minimum, an empty
argument). The lane is set up allowing a CPU OpenCL device, so every machine
with any OpenCL device runs the very kernels a GPU runs; on a machine with
none the device path declines and the CPU answers.
"""

import numpy as np
import pytest

from davinci import _cppgpu, _kernel

from test_area_relation_route import CASES, FRAME, HOLE_CASES, INSIDE_CASES, _region, _write, inside_case
from test_area_relation_route import hand, scene  # noqa: F401  (fixtures)

#: Host bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The lane is set up on a real device here, so a CPU run (--device=cpu) DESELECTS this module
#: (conftest: the gpu marker) and never touches the card; unitsgpu-full (--device=gpu) runs it.
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _any_device():
    """The lane on any OpenCL device, a CPU one included: the kernels are under test."""
    _kernel.lane_configure(allow_cpu_device=True)


def _rows(mine, theirs, negate, budget=BUDGET, minimum=1, min_join=0):
    """One area selection on the device lane and on the CPU, with the lane's relation calls made.

    Returns
    -------
    tuple
        ``(device rows or None, CPU rows, device relation calls)``.
    """
    before = _kernel.lane_counters()["relation_calls"]
    got = mine.rows_sharing_area_device(theirs, negate, budget, minimum, min_join)
    calls = _kernel.lane_counters()["relation_calls"] - before
    want = mine.rows_sharing_area(theirs, negate)
    return got, np.asarray(want), calls


def _assert_same(mine, theirs, negate):
    """The device's rows are the CPU's, byte for byte, and the device answered.

    Returns
    -------
    numpy.ndarray
        The CPU's rows.
    """
    got, want, calls = _rows(mine, theirs, negate)
    assert calls == int(_cppgpu.lane_ready()), (negate, calls)
    if got is not None:
        got = np.asarray(got)
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (negate, got, want)
    return want


@pytest.mark.parametrize("negate", [False, True])
def test_the_hand_built_cases_select_the_cpu_rows(hand, negate):  # noqa: F811
    want = _assert_same(_region(hand, 1), _region(hand, 2), negate)
    for k, (name, (_, shares)) in enumerate(CASES.items()):  # loop-ok: twelve cases
        if shares is not None:
            assert (k in want.tolist()) == (shares != negate), name


@pytest.mark.parametrize("negate", [False, True])
def test_a_seeded_scene_selects_the_cpu_rows(scene, negate):  # noqa: F811
    _assert_same(_region(scene, 1), _region(scene, 2), negate)


def test_the_argument_as_receiver_selects_the_cpu_rows(scene):  # noqa: F811
    _assert_same(_region(scene, 2), _region(scene, 1), False)


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("name, box, shares", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_a_receiver_with_a_hole_runs_on_the_lane(tmp_path_factory, name, box, shares, negate):
    """The frame receives: a box in its hole or on the hole's edge shares no area."""
    path = _write(tmp_path_factory, f"lane_hole_{name}_{int(negate)}", {1: FRAME, 2: [box]})
    want = _assert_same(_region(path, 1), _region(path, 2), negate)
    assert want.tolist() == ([0] if shares != negate else [])


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("name, box, shares", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_an_argument_with_a_hole_runs_on_the_lane(tmp_path_factory, name, box, shares, negate):
    """The frame argues: the same placements, the box receiving."""
    path = _write(tmp_path_factory, f"lane_hole_arg_{name}_{int(negate)}", {2: FRAME, 1: [box]})
    want = _assert_same(_region(path, 1), _region(path, 2), negate)
    assert want.tolist() == ([0] if shares != negate else [])


def test_a_coordinate_past_the_window_stays_on_the_cpu(tmp_path_factory):
    far = 1 << 29
    rings = {1: [[(far, 0), (far + 100, 0), (far + 100, 100), (far, 100)]],
             2: [[(far + 50, 50), (far + 150, 50), (far + 150, 150), (far + 50, 150)]]}
    path = _write(tmp_path_factory, "far", rings)
    got, want, calls = _rows(_region(path, 1), _region(path, 2), False)
    assert got is None and calls == 0
    assert want.tolist() == [0]


@pytest.mark.parametrize("arm", ["no_lane", "small_budget", "large_join"])
def test_the_lane_options_keep_a_call_on_the_cpu(hand, arm):  # noqa: F811
    options = {"no_lane": {"minimum": 0}, "small_budget": {"budget": 64},
               "large_join": {"min_join": 1 << 20}}[arm]
    got, want, calls = _rows(_region(hand, 1), _region(hand, 2), False, **options)
    assert got is None and calls == 0
    assert len(want) >= 4


def test_an_empty_argument_stays_on_the_cpu(tmp_path_factory, hand):  # noqa: F811
    path = _write(tmp_path_factory, "empty", {3: [[(0, 0), (10, 0), (10, 10), (0, 10)]]})
    got, want, calls = _rows(_region(hand, 1), _region(path, 1), False)
    assert got is None and calls == 0
    assert want.tolist() == []


# ---------------------------------------------------------------- inside: the candidates on the lane


def _inside(mine, theirs, negate, **lane):
    """``inside`` through the row relation, with the lane's options given, and the relation calls made.

    Returns
    -------
    tuple
        ``(rows, device relation calls)``.
    """
    before = _kernel.lane_counters()["relation_calls"]
    rows = _kernel.port_p3_relation(mine, theirs, "inside", negate=negate, _owned=True, **lane)
    return np.asarray(rows), _kernel.lane_counters()["relation_calls"] - before


def _assert_inside_same(mine, theirs, negate, asks=True):
    """``inside`` with the lane's options answers the CPU's rows, byte for byte, and asked the lane.

    Parameters
    ----------
    asks : bool
        Whether the area test runs at all (a receiver with a sloped edge takes
        the exact predicate, never the area test, so it asks no lane).

    Returns
    -------
    numpy.ndarray
        The CPU's rows.
    """
    want, none = _inside(mine, theirs, negate)
    got, calls = _inside(mine, theirs, negate, lane_budget=BUDGET, lane_min_rings=1, lane_min_join=0)
    assert none == 0
    assert calls == int(asks and _cppgpu.lane_ready()), (negate, calls)
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (negate, got, want)
    return want


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("k", range(len(INSIDE_CASES)))
def test_inside_with_the_lane_selects_the_cpu_rows(tmp_path_factory, k, negate):
    path = inside_case(tmp_path_factory, k)
    want = _assert_inside_same(_region(path, 1), _region(path, 2), negate)
    assert want.tolist() == ([0] if INSIDE_CASES[k][1] != negate else [])


@pytest.mark.parametrize("negate", [False, True])
def test_inside_on_a_seeded_scene_selects_the_cpu_rows(scene, negate):  # noqa: F811
    """Boxes against boxes and triangles: the sloped argument polygons take the exact predicate."""
    _assert_inside_same(_region(scene, 1), _region(scene, 2), negate)
    _assert_inside_same(_region(scene, 2), _region(scene, 1), negate, asks=False)


def test_inside_without_lane_options_asks_no_lane(hand):  # noqa: F811
    _, calls = _inside(_region(hand, 1), _region(hand, 2), False, lane_budget=BUDGET, lane_min_rings=0)
    assert calls == 0


# ---------------------------------------------------------------- the command route


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """100 x 100 boxes on 1/0 and as many on 2/0 beside them, overlapping, touching or apart.

    Returns
    -------
    str
        The file's path (20,000 rings: past the join's minimum of 16,384).
    """
    rng = np.random.default_rng(5)
    mine, theirs = [], []
    for i in range(100):  # loop-ok: fixture
        for j in range(100):  # loop-ok: fixture
            x, y = 100 * i, 100 * j
            mine.append([(x, y), (x + 40, y), (x + 40, y + 40), (x, y + 40)])
            a, b, s = x + int(rng.integers(30, 50)), y + int(rng.integers(30, 50)), int(rng.integers(5, 40))
            theirs.append([(a, b), (a + s, b), (a + s, b + s), (a, b + s)])
    return _write(tmp_path_factory, "grid", {1: mine, 2: theirs})


@pytest.mark.parametrize("command", ["not_outside", "outside", "overlapping", "inside", "not_inside"])
def test_the_command_route_asks_the_lane_and_answers_the_cpus(grid, monkeypatch, command):
    """``Layer.<command>`` on merged layers: offered the lane, the answer is the CPU's.

    The route asks the lane at most once (the hierarchical box decisions or
    the deep ``inside`` may answer before the area test is reached; the
    Region-level tests above hold the device's rows themselves).
    """
    import davinci

    layout = davinci.Layout(grid)
    mine, theirs = layout.read_layer(1, 0).merged(), layout.read_layer(2, 0).merged()
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: (0, 0))
    want = getattr(mine, command)(theirs)
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: (BUDGET, 1))
    before = _kernel.lane_counters()["relation_calls"]
    got = getattr(mine, command)(theirs)
    assert _kernel.lane_counters()["relation_calls"] - before <= int(_cppgpu.lane_ready())
    assert len(got) == len(want) and len(got ^ want) == 0
