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
"""Which path answers the AREA relations (``not_outside`` / ``outside`` / ``overlapping``), on any machine.

The merged form of the three is ``Region.rows_sharing_area``; the route
(``_port_p3_cmds._rows_sharing_area``) offers the pair to the device lane
first (``Region.rows_sharing_area_device``) exactly as the merged
``interacting`` selection is offered (``_cppgpu.relations_request``). Here,
with stand-in regions and no lane: a run on the CPU alone never asks the
lane, whatever the sizes; a relation below the join's minimum asks nothing;
where the lane is offered it answers first, and a call it declines is the
CPU's. Nothing here opens a device.

The exactness argument of the device path rests on one property of the
CPU's own tests: every receiver polygon the area test says SHARES AREA
with the argument is one the point-sharing relation (``interacting``, the
CPU's own candidate generator) keeps. That property is checked here on the
CPU alone, on hand-built pairs (touches, overlaps, containment, holes, a
sloped sliver) and a seeded scene; ``test_cpplane_area_relation.py`` holds
the device's rows to the CPU's.
"""

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, _port_p3_cmds, cpproute
from davinci.settings import settings

#: The open upper end of a count window.
UNLIMITED = np.iinfo(np.int64).max


class _Region:
    """A stand-in for ``_kernel.Region``: its size, and which of the two area calls were made.

    Parameters
    ----------
    count : int
        What ``count()`` answers.
    device_rows : numpy.ndarray or None
        What the device call answers (None: it declines).
    """

    def __init__(self, count, device_rows=None):
        self.n, self.device_rows, self.calls = count, device_rows, []

    def count(self):
        """The polygons.

        Returns
        -------
        int
            The stand-in's size.
        """
        return self.n

    def rows_sharing_area(self, other, negate):
        """The CPU's answer, recorded.

        Returns
        -------
        numpy.ndarray
            Row 0.
        """
        self.calls.append(("cpu", negate))
        return np.array([0], dtype=np.int64)

    def rows_sharing_area_device(self, other, negate, budget, minimum):
        """The device's answer, recorded.

        Returns
        -------
        numpy.ndarray or None
            ``device_rows``.
        """
        self.calls.append(("device", negate, budget, minimum))
        return self.device_rows


def _no_lane(*args, **kwargs):
    """Fail: the lane was asked.

    Returns
    -------
    None
        Never: it raises.
    """
    pytest.fail("the lane was asked")


@pytest.mark.parametrize("device,gpu", [("cpu", "auto"), ("cpu", "on"), ("auto", "off"), ("gpu", "off")])
def test_a_host_only_run_never_asks_the_lane(monkeypatch, device, gpu):
    """``settings.device = "cpu"`` or ``settings.gpu = "off"``: the CPU answers, nothing asks the lane."""
    settings.device, settings.gpu = device, gpu
    monkeypatch.setattr(_kernel, "lane_ready", _no_lane)
    monkeypatch.setattr(_kernel, "lane_configure", _no_lane)
    mine, theirs = _Region(_cppgpu.RELATIONS_MIN_JOIN_RINGS), _Region(_cppgpu.RELATIONS_MIN_JOIN_RINGS)
    for negate in (False, True):  # loop-ok: both forms
        assert _port_p3_cmds._rows_sharing_area(mine, theirs, negate).tolist() == [0]
    assert mine.calls == [("cpu", False), ("cpu", True)]


def test_a_relation_below_the_minimum_join_asks_nothing(monkeypatch):
    """A pair too small for the device join is answered here before the lane is asked."""
    settings.device, settings.gpu = "auto", "auto"
    monkeypatch.setattr(_cppgpu, "nets_request", _no_lane)
    mine, theirs = _Region(_cppgpu.RELATIONS_MIN_JOIN_RINGS - 2), _Region(1)
    assert _port_p3_cmds._rows_sharing_area(mine, theirs, False).tolist() == [0]
    assert mine.calls == [("cpu", False)]


def test_the_lane_answers_first_where_it_is_offered(monkeypatch):
    """Offered (the lane's options non-zero): the device's rows are the answer, the CPU is not asked."""
    asked = []
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: asked.append(rings) or (1 << 30, 7))
    mine, theirs = _Region(10, np.array([2, 5], dtype=np.int64)), _Region(20)
    assert _port_p3_cmds._rows_sharing_area(mine, theirs, True).tolist() == [2, 5]
    assert asked == [30]
    assert mine.calls == [("device", True, 1 << 30, 7)]


def test_a_declined_device_call_is_the_cpus(monkeypatch):
    """The device declines (None): the CPU's area test answers, with the same form."""
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: (1 << 30, 7))
    mine, theirs = _Region(10, None), _Region(20)
    assert _port_p3_cmds._rows_sharing_area(mine, theirs, False).tolist() == [0]
    assert mine.calls == [("device", False, 1 << 30, 7), ("cpu", False)]


def test_an_argument_of_another_kind_is_not_offered(monkeypatch):
    """Only a region against a region of its own kind is offered, as for ``interacting``."""
    monkeypatch.setattr(_cppgpu, "relations_request", _no_lane)
    mine = _Region(10, np.array([1], dtype=np.int64))
    assert _port_p3_cmds._rows_sharing_area(mine, object(), False).tolist() == [0]
    assert mine.calls == [("cpu", False)]


def test_the_region_offers_the_device_form():
    """The compiled region has the device form beside the CPU's."""
    assert callable(getattr(_kernel.Region, "rows_sharing_area_device", None))
    assert callable(getattr(_kernel.Region, "rows_sharing_area", None))


# ---------------------------------------------------------------- the superset property, on the CPU

#: Argument polygons against the receiver box (0, 0)-(100, 100) (or the triangle, SLOPED), and
#: whether the two share AREA (None: the grid rule decides; only the property is asserted).
CASES = {
    "edge": ([[(100, 20), (150, 20), (150, 80), (100, 80)]], False),
    "corner": ([[(100, 100), (150, 100), (150, 150), (100, 150)]], False),
    "overlap": ([[(50, 50), (150, 50), (150, 150), (50, 150)]], True),
    "contains": ([[(-10, -10), (110, -10), (110, 110), (-10, 110)]], True),
    "inside": ([[(20, 20), (80, 20), (80, 80), (20, 80)]], True),
    "gap": ([[(101, 0), (150, 0), (150, 100), (101, 100)]], False),
    "two": ([[(-50, 0), (0, 0), (0, 100), (-50, 100)], [(100, 0), (150, 0), (150, 100), (100, 100)]], False),
    "slope_touch": ([[(50, 50), (100, 50), (100, 100), (50, 100)]], False),
    "slope_miss": ([[(51, 51), (100, 51), (100, 100), (51, 100)]], False),
    "slope_cross": ([[(40, 40), (100, 40), (100, 100), (40, 100)]], True),
    "sliver": ([[(100, 0), (200, 0), (99, 1)]], None),
    "spike": ([[(100, 40), (160, 40), (160, 60), (100, 60), (99, 50)]], None),
}

#: The cases whose receiver is the triangle (0, 0), (100, 0), (0, 100) instead of the box.
SLOPED = ("slope_touch", "slope_miss", "slope_cross")

#: Four bars whose union is a frame: one polygon, its hole (100, 100)-(200, 200).
FRAME = [[(0, 0), (100, 0), (100, 300), (0, 300)], [(200, 0), (300, 0), (300, 300), (200, 300)],
         [(0, 0), (300, 0), (300, 100), (0, 100)], [(0, 200), (300, 200), (300, 300), (0, 300)]]

#: Boxes against the frame, and whether the two share AREA: in the hole (no point either), on
#: the hole's edge (a touch), across the hole's edge, holding the whole frame.
HOLE_CASES = [("in_the_hole", [(120, 120), (180, 120), (180, 180), (120, 180)], False),
              ("on_the_holes_edge", [(100, 120), (160, 120), (160, 180), (100, 180)], False),
              ("across_the_holes_edge", [(80, 120), (160, 120), (160, 180), (80, 180)], True),
              ("holding_the_frame", [(-10, -10), (310, -10), (310, 310), (-10, 310)], True)]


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
    path = str(tmp_path_factory.mktemp("area_relation") / f"{name}.gds")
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
    for k, (name, (rings, _)) in enumerate(CASES.items()):  # loop-ok: fixture
        mine.append(_shift(triangle if name in SLOPED else box, 1000 * k, 0))
        theirs += [_shift(ring, 1000 * k, 0) for ring in rings]  # loop-ok: fixture
    return _write(tmp_path_factory, "hand", {1: mine, 2: theirs})


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """A seeded scene: per cell of a 30 x 30 grid a box on 1/0, a box or triangle on 2/0 near it.

    Returns
    -------
    str
        The file's path.
    """
    rng = np.random.default_rng(11)
    pitch, n = 200, 30
    mine, theirs = [], []
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            x, y = i * pitch, j * pitch
            w, h = (int(v) for v in rng.integers(20, 100, 2))  # loop-ok: two numbers
            mine.append([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
            a, b, s = x + int(rng.integers(0, 110)), y + int(rng.integers(0, 110)), int(rng.integers(5, 80))
            theirs.append([(a, b), (a + s, b), (a, b + s)] if rng.random() < 0.4
                          else [(a, b), (a + s, b), (a + s, b + s), (a, b + s)])
    return _write(tmp_path_factory, "scene", {1: mine, 2: theirs})


def _assert_superset(mine, theirs):
    """Every receiver row sharing area is a row the point-sharing relation keeps.

    Returns
    -------
    numpy.ndarray
        The rows sharing area.
    """
    shares = mine.rows_sharing_area(theirs, False)
    apart = mine.rows_sharing_area(theirs, True)
    meets = np.asarray(mine.selection_rows(mine.interacting(theirs, 1, UNLIMITED, False)))
    assert shares is not None and apart is not None
    assert np.isin(shares, meets).all(), (shares, meets)
    assert np.intersect1d(shares, apart).size == 0
    return np.asarray(shares)


def test_the_hand_built_cases_share_area_only_where_they_meet(hand):
    shares = _assert_superset(_region(hand, 1), _region(hand, 2))
    for k, (name, (_, want)) in enumerate(CASES.items()):  # loop-ok: twelve cases
        if want is not None:
            assert (k in shares.tolist()) == want, name


def test_a_seeded_scene_shares_area_only_where_it_meets(scene):
    _assert_superset(_region(scene, 1), _region(scene, 2))
    _assert_superset(_region(scene, 2), _region(scene, 1))


@pytest.mark.parametrize("name, box, shares", HOLE_CASES, ids=[c[0] for c in HOLE_CASES])
def test_a_polygon_with_a_hole_shares_area_only_where_it_meets(tmp_path_factory, name, box, shares):
    """The frame receives, then argues: in the hole is apart, on its edge a touch."""
    path = _write(tmp_path_factory, f"hole_{name}", {1: FRAME, 2: [box]})
    assert _assert_superset(_region(path, 1), _region(path, 2)).tolist() == ([0] if shares else [])
    assert _assert_superset(_region(path, 2), _region(path, 1)).tolist() == ([0] if shares else [])


# ---------------------------------------------------------------- inside: the lane's options


@pytest.mark.parametrize("device,gpu", [("cpu", "auto"), ("auto", "off")])
def test_inside_on_a_host_only_run_gets_no_lane(monkeypatch, device, gpu):
    """``inside`` on a CPU run: no lane options, so ``port_p3_relation`` stays on its CPU entry."""
    settings.device, settings.gpu = device, gpu
    monkeypatch.setattr(_kernel, "lane_ready", _no_lane)
    mine, theirs = _Region(_cppgpu.RELATIONS_MIN_JOIN_RINGS), _Region(1)
    assert _port_p3_cmds._relation_lane("inside", mine, theirs) == {}


@pytest.mark.parametrize("mode", ["outside", "overlapping", "covering", "interacting"])
def test_only_inside_asks_for_the_lane_in_the_row_relation(monkeypatch, mode):
    """The other row relations carry no lane options: nothing is asked for them."""
    monkeypatch.setattr(_cppgpu, "relations_request", _no_lane)
    assert _port_p3_cmds._relation_lane(mode, _Region(10), _Region(10)) == {}


def test_inside_carries_the_relations_lane_options(monkeypatch):
    """Offered: ``inside`` passes the options an ``interacting`` selection of those rings gets."""
    asked = []
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: asked.append(rings) or (1 << 30, 7))
    assert _port_p3_cmds._relation_lane("inside", _Region(10), _Region(20)) == {
        "lane_budget": 1 << 30, "lane_min_rings": 7}
    assert asked == [30]
    monkeypatch.setattr(_cppgpu, "relations_request", lambda rings: (0, 0))
    assert _port_p3_cmds._relation_lane("inside", _Region(10), _Region(20)) == {}
    assert _port_p3_cmds._relation_lane("inside", _Region(10), object()) == {}


#: Receivers (boxes) against one argument layer, and whether each lies inside it: in the
#: argument's material, equal to an argument polygon, overlapping its edge, touching it, apart,
#: in the frame's hole, on the frame's material.
INSIDE_ARGUMENT = [[(0, 0), (400, 0), (400, 400), (0, 400)]] + [
    [(1000 + x, y) for x, y in ring] for ring in FRAME]  # loop-ok: fixture
INSIDE_CASES = [([(10, 10), (60, 10), (60, 60), (10, 60)], True),
                ([(0, 0), (400, 0), (400, 400), (0, 400)], True),
                ([(380, 10), (420, 10), (420, 60), (380, 60)], False),
                ([(400, 10), (450, 10), (450, 60), (400, 60)], False),
                ([(500, 10), (550, 10), (550, 60), (500, 60)], False),
                ([(1120, 120), (1180, 120), (1180, 180), (1120, 180)], False),
                ([(1010, 10), (1090, 10), (1090, 90), (1010, 90)], True)]


def inside_case(tmp_path_factory, k):
    """One inside case: its receiver alone on 1/0, the argument on 2/0.

    Returns
    -------
    str
        The file's path.
    """
    return _write(tmp_path_factory, f"inside_{k}", {1: [INSIDE_CASES[k][0]], 2: INSIDE_ARGUMENT})


@pytest.mark.parametrize("k", range(len(INSIDE_CASES)))
def test_the_inside_cases_answer_on_the_cpu(tmp_path_factory, k):
    """The CPU's ``inside`` (the row relation, no lane) keeps the receiver exactly when it is inside."""
    path = inside_case(tmp_path_factory, k)
    rows = _kernel.port_p3_relation(_region(path, 1), _region(path, 2), "inside", _owned=True)
    assert np.asarray(rows).tolist() == ([0] if INSIDE_CASES[k][1] else [])
