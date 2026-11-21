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
"""The native deep antenna command against its frozen answer.

Each reference call runs on a fresh stack on the same hierarchical scene.
Polygon sets, marker counts and values must match the frozen answer. A
separate guard proves the native verdict runs. The component sweep the
totals come from keeps its written union and sloped-edge tests below.
"""

import numpy as np
import pytest

import _cmdantenna as ca
from davinci import _port_p5_cmds as P5
from davinci.settings import settings

ORACLE = ca.load("antenna_hier")


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The case in GDS, opened and read once."""
    root = tmp_path_factory.mktemp("anthost")
    return ca.receivers(ORACLE, ca.opened(ORACLE, str(root), ca.CONTAINERS[0]))


@pytest.fixture
def deep(opened):
    """A fresh stack with this case's layers kept deep (ratio 0.43 under 0.99)."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield lambda: ca.restacked(ORACLE, opened)
    finally:
        settings.flat_ratio_force_flattening = was


def _answer(case, record):
    """One reference call."""
    return ca.replay(record, case)


def _antenna_answer(answer):
    """An antenna answer as data: merged polygons, marker count, sorted values."""
    region = ca.region_of(answer)
    return {"merged": sorted(str(polygon) for polygon in region.merged().each()),
            "count": region.count(), "values": sorted(ca.values_of(answer))}


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
@pytest.mark.parametrize("route", ["cpp"])
def test_the_host_answer_is_the_1_2_0_answer(request, deep, route, record):
    """Same projected polygons, the same number of them, the same values per marker.

    The reference answer (release 1.2.0's Python body) is frozen in
    ``data/frozen/test_antenna_host_deep.json`` (see ``_frozen``); the host
    form (cpp) is held to it.
    """
    from _frozen import Frozen

    answer = _answer(deep(), record)
    got, want = Frozen(__file__).expect(request, _antenna_answer(answer), route=route)
    assert got == want


def test_the_host_form_answers_on_the_cpp_route(deep, monkeypatch):
    """The compiled verdict answers, asked once."""
    from davinci import _kernel

    seen = []
    real = _kernel.port_p5_antenna_verdict

    def spy(*args, **kwargs):
        seen.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(_kernel, "port_p5_antenna_verdict", spy)
    case = deep()
    got = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
    assert ca.region_of(got).count() > 0
    assert seen == [True]


def test_only_the_violating_nets_rings_reach_the_merge(deep, monkeypatch):
    """Counted: the violating metal's merge is handed the flagged nets' rings alone (GF180 ANT.8)."""
    from davinci import _kernel

    handed = []
    real = _kernel.port_p5_net_geometry

    def spy(x, y, sizes, net, nets, *args, wanted=None, **kwargs):
        if wanted is not None:
            handed.append((np.asarray(net).copy(), np.asarray(wanted).copy()))
        return real(x, y, sizes, net, nets, *args, wanted=wanted, **kwargs)

    monkeypatch.setattr(_kernel, "port_p5_net_geometry", spy)
    case = deep()
    stack = case["stacks"][1]
    # the nets' ratios are 30, 30, 30, 34 and 50 (the ratio-25 answer): at 40 one net violates
    got = stack.antenna_check(case["g"], case["m1"], 40)
    assert ca.region_of(got).count() == 1
    assert len(handed) == 1
    net, wanted = handed[0]
    assert len(net) > 0 and (wanted[net] != 0).all()  # nothing but flagged nets' rings
    total = len(stack._native_stream(stack._index_of(case["m1"], "antenna_check"))[3])
    assert len(net) < total  # and fewer than the layer holds


class TestThePieces:
    """The component sweep the totals come from (``_port_p5_cmds.swept_totals``)."""

    def test_the_totals_refuse_a_sloped_ring(self):
        tri = (np.array([0, 0, 10], dtype=np.int64), np.array([0, 10, 0], dtype=np.int64),
               np.array([3], dtype=np.int64))
        assert P5.swept_totals(*tri, np.zeros(1, dtype=np.int64), 1, True) is None

    def test_the_totals_are_the_unions(self):
        # two overlapping 10 x 10 squares in component 0 (union 175, boundary 60), one apart in 1
        x = np.array([0, 0, 10, 10, 5, 5, 15, 15, 100, 100, 110, 110], dtype=np.int64)
        y = np.array([0, 10, 10, 0, 5, 15, 15, 5, 0, 10, 10, 0], dtype=np.int64)
        sizes = np.array([4, 4, 4], dtype=np.int64)
        area, length = P5.swept_totals(x, y, sizes, np.array([0, 0, 1], dtype=np.int64), 2, True)
        assert np.asarray(area).tolist() == [175, 100] and np.asarray(length).tolist() == [60, 40]
