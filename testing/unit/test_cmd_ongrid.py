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
"""``ongrid`` -- one point marker per vertex off the grid.

Over the split-ring form of the merged rows, structurally, as
``corners`` is: a keyhole's cut line is two vertices the shape does not
have and one visited twice, and the reference's reader never sees them,
so a hole vertex off the grid is reported ONCE.
"""

import pytest

import _cmdpairs as cp


ORACLE = cp.load("ongrid")


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, with its four receivers."""
    root = tmp_path_factory.mktemp("g7" + request.param)
    return cp.receivers(ORACLE, cp.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", cp.answers(ORACLE), ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = cp.pairs_of(cp.call(record, case), record["unordered"])
    assert got == record["pairs"], (
        f"{record[chr(99)+chr(97)+chr(116)+chr(101)+chr(103)+chr(111)+chr(114)+chr(121)]}: {len(got)} pairs against {record[chr(99)+chr(111)+chr(117)+chr(110)+chr(116)]}")


class TestTheGrid:
    def test_three_vertices_are_off_the_five_nanometre_grid(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].ongrid(0.005)), "ongrid")
        assert sorted(r[:2] for r in rows) == [[201002, 0], [201002, 1007], [204000, 2003]]

    def test_the_sloped_bars_are_off_it_too(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].ongrid(0.005)), "sloped")
        assert sorted(r[:2] for r in rows) == [[180000, 707], [180000, 1707], [182000, 3707], [183000, 3707]]
        assert case["a"].ongrid(0.005).size == 7

    def test_every_marker_is_a_point_and_not_symmetric(self, case):
        got = case["a"].ongrid(0.005)
        assert got.lay_type == "edge_pair"
        rows = cp.pairs_of(got)
        assert all(r[:4] == r[5:] and r[:2] == r[2:4] and r[4] == "/" for r in rows)

    def test_two_grids(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].ongrid(0.001, 0.01)), "ongrid")
        assert sorted(r[:2] for r in rows) == [[201002, 1007], [204000, 2003]]

    def test_a_zero_grid_switches_the_axis_off(self, case):
        assert case["a"].ongrid(0).size == 0
        rows = cp.in_block(cp.pairs_of(case["a"].ongrid(0.005, 0)), "ongrid")
        assert sorted(r[:2] for r in rows) == [[201002, 0], [201002, 1007]]
        assert case["a"].ongrid(0.005, 0).size == 2

    def test_the_answer_reports(self, case, tmp_path):
        from davinci.report import report as declare
        got = case["a"].ongrid(0.005)
        rep = declare(str(tmp_path / "grid.lyrdb"), got.layout, description="grid")
        assert rep.add_output(got, category="grid", description="off grid") == 7


class TestTheRefusals:
    def test_a_negative_grid(self, case):
        with pytest.raises(ValueError):
            case["a"].ongrid(-0.005)

    def test_the_arity(self, case):
        with pytest.raises(TypeError):
            case["a"].ongrid(0.005, 0.005, 0.005)
        with pytest.raises(TypeError):
            case["a"].ongrid()

    def test_an_edge_receiver(self, case):
        with pytest.raises(TypeError):
            case["ae"].ongrid(0.005)
