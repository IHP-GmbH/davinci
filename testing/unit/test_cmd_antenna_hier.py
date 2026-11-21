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
"""``antenna_check`` on a hierarchy: placements, an array, a rotation.

``data/antenna_hier`` places one unit (gate, poly, contact, 30 um^2 of
metal1) five times -- twice plainly, once rotated by 180 degrees, and as
a 2x1 array -- and adds, in the top cell, a strap of 20 um^2 onto the
first placement's metal and a 6 um^2 diode onto the second's. Every
placement is its own net; the strap makes the first net 50 on 1 and the
diode protects the second.

BOTH ROUTES. The flatten threshold decides whether the stack is
resolved on the flat projection or per copy component in the cells'
frames; the answers must be the same, and the report must put every
marker in the top cell in the top cell's frame.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _cmdantenna as ca
import davinci.report as report_module
from davinci.settings import settings

ORACLE = ca.load("antenna_hier")


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The case in one container, opened and read once per module."""
    root = tmp_path_factory.mktemp("anthier" + request.param)
    return ca.receivers(ORACLE, ca.opened(ORACLE, str(root), request.param))


@pytest.fixture(params=[0.0, 0.99], ids=["flat", "deep"])
def case(request, opened):
    """The layers with a fresh stack under one flatten threshold.

    Yields
    ------
    dict
        From :func:`_cmdantenna.restacked`, declared under the
        parametrised ``flat_ratio_force_flattening``: at 0.0 every
        layer above it is flattened, so the stack resolves on the flat
        projection; at 0.99 this case's layers (ratio 0.43) stay deep.
    """
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = request.param
    try:
        yield ca.restacked(ORACLE, opened)
    finally:
        settings.flat_ratio_force_flattening = was


def test_the_matrix_is_covered():
    assert ORACLE["command"] == "antenna_check"
    assert ORACLE["klayout"] == "0.30.9"
    assert len(ORACLE["answers"]) == 8
    assert len(ORACLE["instances"]) == 4 and len(ORACLE["cells"]) == 2


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = ca.replay(record, case)
    assert ca.agree(got, record), (
        f"{record['category']}: {got.as_flat().size} polygons against "
        f"{record['count']}")


class TestThePlacements:
    """What the hierarchy does to the nets."""

    def test_every_placement_is_its_own_net(self, case):
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
        flat = out.as_flat()
        assert flat.size == 5
        assert ca.blocks(out) == [0, 1, 3, 4, 5]
        assert out.net_ids is not None and len(set(np.asarray(out.net_ids).tolist())) == 5

    def test_the_strap_joins_the_top_level_metal(self, case):
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 40)
        flat = out.as_flat()
        assert flat.size == 1
        pts = flat.vertices_of(0)
        assert int(pts[:, 1].min()) == 1000 and int(pts[:, 1].max()) == 51000

    def test_a_top_level_diode_protects_one_placement(self, case):
        g, m1, d1 = case["g"], case["m1"], case["d1"]
        s = case["stacks"][1]
        assert 1 not in ca.blocks(s.antenna_check(g, m1, 25, [d1, 2])), "25 + 12 > 34"
        assert 1 in ca.blocks(s.antenna_check(g, m1, 25, [d1, 1])), "25 + 6 < 34"
        assert 1 not in ca.blocks(s.antenna_check(g, m1, 25, d1)), "bare: skipped"

    def test_the_rotated_and_arrayed_copies_are_measured_in_place(self, case):
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
        flat = out.as_flat()
        tops = sorted(int(flat.vertices_of(i)[:, 1].max()) for i in range(flat.size))  # loop-ok: rows
        # the rotated copy hangs downward from y = 40000, the others rise
        assert tops == [31000, 31000, 31000, 39000, 51000]


class TestTheValues:
    """The reference's values, the same on either route."""

    @pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
    def test_every_answer_carries_the_reference_values(self, case, record):
        """Whether the stack resolved flat or per copy component, every
        marker carries the reference's ratio, limit and areas -- the
        deep route's values are per component, and a component is one
        flat net."""
        got = ca.replay(record, case)
        assert sorted(ca.values_of(got)) == sorted(
            ca.spelled(v) for v in record["values"]), record["category"]

    def test_the_strap_is_measured_into_the_ratio(self, case):
        """Hand truth: the strapped placement is 50 um^2 of metal on its
        1 um^2 gate -- exactly one marker says 50 -- and every marker's
        ratio is its metal over its gate."""
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
        rows = [dict(v) for v in ca.values_of(out)]
        assert [v["ametal"] for v in rows if v["ratio"] == "50"] == ["50"]
        assert all(float(v["ratio"]) * float(v["agate"]) == float(v["ametal"])
                   and v["max_ratio"] == "25" for v in rows)


class TestDeepEvaluateNets:
    """The cumulative-antenna primitive has the same flat and deep values."""

    def test_deep_route_matches_the_flat_route_directly(self, opened):
        """Unfencing is proved against the command's own flat answer.

        The reference-value assertions below are important but are not a
        routing oracle. This one runs the same hierarchy through both paths
        and compares projected geometry and every expression value.
        """
        expression = (
            "put('m1_area', area(m)); "
            "put('m1_perimeter', perimeter(m)); "
            "put('m1_ratio', area(m) / area)"
        )

        def answer(threshold):
            settings.flat_ratio_force_flattening = threshold
            routed = ca.restacked(ORACLE, opened)
            got = routed["stacks"][1].evaluate_nets(
                routed["g"], {"m": routed["m1"]}, expression)
            values = sorted(zip(
                got.props["m1_area"], got.props["m1_perimeter"],
                got.props["m1_ratio"]))
            return ca.region_of(got), values

        was = settings.flat_ratio_force_flattening
        try:
            flat_region, flat_values = answer(0.0)
            deep_region, deep_values = answer(0.99)
        finally:
            settings.flat_ratio_force_flattening = was
        assert deep_region.count() == flat_region.count()
        assert (deep_region ^ flat_region).is_empty()
        assert deep_values == flat_values

    def test_cumulative_values_match_the_reference_geometry(self, case):
        """Each placed gate gets its component's metal ratio and diode area."""
        stack = case["stacks"][1]
        got = stack.evaluate_nets(
            case["g"], {"m": case["m1"]},
            "put('m1_ratio', area(m) / area)")
        got = stack.evaluate_nets(
            case["g"], {"d": case["d1"]},
            "put('diode_area', area(d))", into=got)
        rows = sorted(("%.12g" % m, "%.12g" % d) for m, d in zip(
            got.props["m1_ratio"], got.props["diode_area"]))
        assert rows == [("30", "0"), ("30", "0"), ("30", "0"),
                        ("34", "6"), ("50", "0")]

    def test_a_deep_skip_keeps_values_on_the_selected_rows(self, case):
        """The deep owner can select whole component rows after evaluation."""
        got = case["stacks"][1].evaluate_nets(
            case["g"], {"m": case["m1"]},
            "var r = area(m) / area; put('m1_ratio', r); skip(r < 34)")
        assert sorted("%.12g" % value for value in got.props["m1_ratio"]) == [
            "34", "50"]


class TestTheReport:
    """The markers land in the top cell, in its frame."""

    def test_every_marker_is_the_top_cells(self, case, tmp_path):
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
        path = str(tmp_path / f"hier_{settings.flat_ratio_force_flattening}.lyrdb")
        rep = report_module.report(path, case["layout"])
        assert out.output("H", "antenna 25") == 5
        rep.save()
        root = ET.parse(path).getroot()
        items = list(root.iterfind(".//item"))
        assert len(items) == 5
        assert {i.findtext("cell") for i in items} == {"TOP"}
        assert root.findtext("top-cell") == "TOP"
        record = next(a for a in ORACLE["answers"] if a["category"] == "h_gm1_25")
        written = {"count": 5, "polygons": [
            [[[int(round(float(c) * 1000)) for c in pt.split(",")]
              for pt in ring.split(";")]
             for ring in i.findtext("values/value")[len("polygon: ("):-1].split("/")]
            for i in items]}
        mine, theirs = ca.stored_region(written), ca.stored_region(record)
        assert mine.count() == theirs.count() and (mine ^ theirs).is_empty()

    def test_every_marker_carries_its_values(self, case, tmp_path):
        """Both routes write the reference's tagged values beside every
        projected marker: the deep route's rows sit in their cells'
        frames and are projected per placement before writing, and each
        image carries its row's values."""
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 25)
        path = str(tmp_path / f"values_{settings.flat_ratio_force_flattening}.lyrdb")
        rep = report_module.report(path, case["layout"])
        assert out.output("H", "antenna 25") == 5
        rep.save()
        record = next(a for a in ORACLE["answers"] if a["category"] == "h_gm1_25")
        written = sorted(
            tuple(sorted(v.text for v in item.iterfind("values/value")
                         if v.text.startswith("[#")))
            for item in ET.parse(path).getroot().iterfind(".//item"))
        theirs = sorted(
            tuple(sorted(f"[#{name}] float: " + "%.12g" % value
                         for name, value in values.items()))
            for values in record["values"])
        assert written == theirs
