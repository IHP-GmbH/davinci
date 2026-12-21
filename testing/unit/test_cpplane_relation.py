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
"""The device lane's ``interacting`` selection answers the CPU's polygons, byte for byte.

``Region.interacting_device`` (``src/kernel/api/relation_lane.hpp``) answers
``interacting`` / ``not_interacting`` between two MERGED regions with the
nets' device join (``connectivity::device_meeting_pairs``): the ring pairs
sharing a point, every pair the device decided re-derived on the host with
the exact test and classed (outlines meeting; one ring holding the other's
first vertex), then the polygon pairs: an outline meeting, or a ring's first
vertex inside an ODD number of the other polygon's rings (a merged polygon is
an outer ring and its holes, so a polygon lying in a hole is inside two),
counted per receiver polygon. That is exactly when the CPU's relation counts
a pair (sharing area, or outlines touching or crossing), so the selection is
the CPU's, holes included.

This module holds the two AS BYTES -- the same receiver rows selected -- on
hand-built pairs (an edge touch, a corner touch, overlap, containment both
ways, a gap of one unit, a sloped touch and miss, two argument polygons at
once) under every count window, both forms, on a frame with a hole on either
side (a box in the hole, on the hole's edge, around the frame), and on a
seeded scene of boxes and triangles; and it shows every case the lane leaves
to the CPU (a coordinate past +-2**29, no lane options, a host budget too
small, an empty argument, fewer rings than the join's minimum). The lane is set up allowing a
CPU OpenCL device, so every machine with any OpenCL device runs the very
kernels a GPU runs; on a machine with none the device path declines and the
CPU answers.
"""

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cpproute

#: Host bytes offered per call: far more than any scene here needs.
BUDGET = 1 << 30

#: The open upper end of a count window.
UNLIMITED = np.iinfo(np.int64).max

#: Count windows ``(lo, hi)``, both inclusive.
WINDOWS = [(1, UNLIMITED), (0, 0), (1, 1), (2, 2), (2, UNLIMITED), (0, 3)]

#: The hand-built argument polygons of each case, against the receiver box (0, 0)-(100, 100).
CASES = {
    "edge": [[(100, 20), (150, 20), (150, 80), (100, 80)]],
    "corner": [[(100, 100), (150, 100), (150, 150), (100, 150)]],
    "overlap": [[(50, 50), (150, 50), (150, 150), (50, 150)]],
    "contains": [[(-10, -10), (110, -10), (110, 110), (-10, 110)]],
    "inside": [[(20, 20), (80, 20), (80, 80), (20, 80)]],
    "gap": [[(101, 0), (150, 0), (150, 100), (101, 100)]],
    "two": [[(-50, 0), (0, 0), (0, 100), (-50, 100)], [(100, 0), (150, 0), (150, 100), (100, 100)]],
    "slope_touch": [[(50, 50), (100, 50), (100, 100), (50, 100)]],
    "slope_miss": [[(51, 51), (100, 51), (100, 100), (51, 100)]],
}

#: The cases whose receiver is the triangle (0, 0), (100, 0), (0, 100) instead of the box.
SLOPED = ("slope_touch", "slope_miss")

#: The argument polygons each receiver meets.
MEETS = {"edge": 1, "corner": 1, "overlap": 1, "contains": 1, "inside": 1, "gap": 0, "two": 2,
         "slope_touch": 1, "slope_miss": 0}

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
    path = str(tmp_path_factory.mktemp("cpplane_relation") / f"{name}.gds")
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


def _shift(ring, dx, dy):
    """A ring moved by (dx, dy).

    Returns
    -------
    list of tuple
        The moved corners.
    """
    return [(x + dx, y + dy) for x, y in ring]  # loop-ok: fixture


@pytest.fixture(scope="module")
def hand(tmp_path_factory):
    """Every hand-built case side by side, 1000 units apart: receivers on 1/0, arguments on 2/0.

    Returns
    -------
    str
        The file's path.
    """
    box, triangle = [(0, 0), (100, 0), (100, 100), (0, 100)], [(0, 0), (100, 0), (0, 100)]
    mine, theirs = [], []
    for k, (name, rings) in enumerate(CASES.items()):  # loop-ok: fixture
        mine.append(_shift(triangle if name in SLOPED else box, 1000 * k, 0))
        theirs += [_shift(ring, 1000 * k, 0) for ring in rings]  # loop-ok: fixture
    return _write(tmp_path_factory, "hand", {1: mine, 2: theirs})


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """A seeded scene: per cell of a 40 x 40 grid a box on 1/0, a box or triangle on 2/0 half a pitch away.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    Each layer's shapes stay inside their own cells, so neither layer's
    polygons overlap or enclose a hole, and the two layers meet in every way
    the cases above name, at random.
    """
    rng = np.random.default_rng(7)
    pitch, n = 200, 40
    mine, theirs = [], []
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            x, y = i * pitch, j * pitch
            w, h = (int(v) for v in rng.integers(20, 100, 2))  # loop-ok: two numbers
            dx, dy = (int(v) for v in rng.integers(0, 40, 2))  # loop-ok: two numbers
            mine.append([(x + dx, y + dy), (x + dx + w, y + dy), (x + dx + w, y + dy + h), (x + dx, y + dy + h)])
            a, b, s = x + 100 + int(rng.integers(0, 60)), y + 100 + int(rng.integers(0, 60)), int(rng.integers(10, 95))
            theirs.append([(a, b), (a + s, b), (a, b + s)] if rng.random() < 0.3
                          else [(a, b), (a + s, b), (a + s, b + s), (a, b + s)])
    return _write(tmp_path_factory, "scene", {1: mine, 2: theirs})


def _select(mine, theirs, window, negate, budget=BUDGET, minimum=1, min_join=0):
    """One selection on the device lane and on the CPU, with the lane's relation calls made.

    Returns
    -------
    tuple
        ``(device rows or None, CPU rows, device relation calls)``: the
        receiver rows each selection keeps, ascending.
    """
    lo, hi = window
    before = _kernel.lane_counters()["relation_calls"]
    got = mine.interacting_device(theirs, lo, hi, negate, budget, minimum, min_join)
    calls = _kernel.lane_counters()["relation_calls"] - before
    want = mine.selection_rows(mine.interacting(theirs, lo, hi, negate))
    return (None if got is None else mine.selection_rows(got)), np.asarray(want), calls


def _assert_same(mine, theirs, window, negate):
    """The device's rows are the CPU's, byte for byte, and the device answered.

    Returns
    -------
    numpy.ndarray
        The CPU's rows.
    """
    got, want, calls = _select(mine, theirs, window, negate)
    assert calls == int(_cppgpu.lane_ready()), (window, negate, calls)
    if got is not None:
        got = np.asarray(got)
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (window, negate, got, want)
    return want


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("window", WINDOWS)
def test_the_hand_built_cases_select_the_cpu_rows(hand, window, negate):
    mine, theirs = _region(hand, 1), _region(hand, 2)
    want = _assert_same(mine, theirs, window, negate)
    lo, hi = window
    expected = [k for k, name in enumerate(CASES) if (lo <= MEETS[name] <= hi) != negate]  # loop-ok: nine cases
    assert want.tolist() == expected


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("window", WINDOWS)
def test_a_seeded_scene_selects_the_cpu_rows(scene, window, negate):
    _assert_same(_region(scene, 1), _region(scene, 2), window, negate)


def test_the_argument_as_receiver_selects_the_cpu_rows(scene):
    _assert_same(_region(scene, 2), _region(scene, 1), (1, UNLIMITED), False)


#: Four bars whose union is a frame: one polygon, its hole (100, 100)-(200, 200).
FRAME = [[(0, 0), (100, 0), (100, 300), (0, 300)], [(200, 0), (300, 0), (300, 300), (200, 300)],
         [(0, 0), (300, 0), (300, 100), (0, 100)], [(0, 200), (300, 200), (300, 300), (0, 300)]]


#: Placements of a box against the frame, and whether the two share a point: in the hole, apart
#: (the frame's outer ring holds it, so does its hole: inside an even number of its rings); in the
#: hole on its edge (an outline meeting); holding the whole frame (inside its outer ring alone).
HOLE_CASES = [("in_the_hole", [(120, 120), (180, 120), (180, 180), (120, 180)], False),
              ("on_the_holes_edge", [(100, 120), (160, 120), (160, 180), (100, 180)], True),
              ("holding_the_frame", [(-10, -10), (310, -10), (310, 310), (-10, 310)], True)]


@pytest.mark.parametrize("name, box, meets", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_a_receiver_with_a_hole_runs_on_the_lane(tmp_path_factory, name, box, meets):
    """The frame receives: the lane answers, and a box in its hole meets it only on the hole's edge."""
    path = _write(tmp_path_factory, f"hole_{name}", {1: FRAME, 2: [box]})
    want = _assert_same(_region(path, 1), _region(path, 2), (1, UNLIMITED), False)
    assert want.tolist() == ([0] if meets else [])


@pytest.mark.parametrize("name, box, meets", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_an_argument_with_a_hole_runs_on_the_lane(tmp_path_factory, name, box, meets):
    """The frame argues: the same three placements, the box receiving."""
    path = _write(tmp_path_factory, f"hole_arg_{name}", {2: FRAME, 1: [box]})
    want = _assert_same(_region(path, 1), _region(path, 2), (1, UNLIMITED), False)
    assert want.tolist() == ([0] if meets else [])


#: The same frame as ONE keyholed path: the hull, a cut line in to the hole (100, 100)-(200, 200),
#: the hole walked the other way round, and the cut line back -- the form a GDS boundary gives a
#: hole. The reader normalizes it into the hull and the hole (polygon_merger.cpp), so the lane
#: sees the frame's two rings, never a self-touching one.
KEYHOLE_FRAME = [[(0, 0), (300, 0), (300, 300), (0, 300), (0, 150), (100, 150), (100, 200), (200, 200),
                  (200, 100), (100, 100), (100, 150), (0, 150)]]


@pytest.mark.parametrize("name, box, meets", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_a_keyholed_receiver_runs_on_the_lane(tmp_path_factory, name, box, meets):
    """A hole given as a cut line answers as the frame of four bars does, on the lane."""
    path = _write(tmp_path_factory, f"keyhole_{name}", {1: KEYHOLE_FRAME, 2: [box]})
    receiver = _region(path, 1)
    assert receiver.count() == 1, "the keyholed path should read as one polygon"
    want = _assert_same(receiver, _region(path, 2), (1, UNLIMITED), False)
    assert want.tolist() == ([0] if meets else [])


def test_a_coordinate_past_the_window_stays_on_the_cpu(tmp_path_factory):
    far = 1 << 29
    rings = {1: [[(far, 0), (far + 100, 0), (far + 100, 100), (far, 100)]],
             2: [[(far + 50, 50), (far + 150, 50), (far + 150, 150), (far + 50, 150)]]}
    path = _write(tmp_path_factory, "far", rings)
    got, want, calls = _select(_region(path, 1), _region(path, 2), (1, UNLIMITED), False)
    assert got is None and calls == 0
    assert want.tolist() == [0]


@pytest.mark.parametrize("arm", ["no_lane", "small_budget", "large_join"])
def test_the_lane_options_keep_a_call_on_the_cpu(hand, arm):
    options = {"no_lane": {"minimum": 0}, "small_budget": {"budget": 64},
               "large_join": {"min_join": 1 << 20}}[arm]
    got, want, calls = _select(_region(hand, 1), _region(hand, 2), (1, UNLIMITED), False, **options)
    assert got is None and calls == 0
    assert len(want) == 7


def test_a_relation_below_the_minimum_join_asks_no_lane():
    """A selection too small for the device join is never offered: no lane is set up for it."""
    assert _cppgpu.relations_request(_cppgpu.RELATIONS_MIN_JOIN_RINGS - 1) == (0, 0)
    assert _cppgpu.relations_request(0) == (0, 0)


def test_an_empty_argument_stays_on_the_cpu(tmp_path_factory, hand):
    path = _write(tmp_path_factory, "empty", {3: [[(0, 0), (10, 0), (10, 10), (0, 10)]]})
    got, want, calls = _select(_region(hand, 1), _region(path, 1), (1, UNLIMITED), False)
    assert got is None and calls == 0
    assert want.tolist() == []
