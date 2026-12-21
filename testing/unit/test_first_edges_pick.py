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
"""Which edge of a one-layer pair is first: the reference's own pick, on scenes that tell it apart.

THE RULE (decision 349). KLayout 0.30.9 keeps as a pair's first edge the
object its box scanner reports first. For two edges of ONE polygon --
``width``, ``notch`` -- the polygon's edges go in in its stored order
(the outer contour, then the holes by edge count and then by their
points; each contour from its lowest, then leftmost, vertex, the outer
one clockwise): up to 100 edges every pair in that order, above that the
scanner's sweep (the boxes in bands by bottom, each band by left, the
later one first). Davinci replays both (``checks/pipeline.cpp``,
one_polygon_order).

THE SCENES are the ones on which that rule and any simpler one part:
a box and an L (the order is the polygon's, not the lesser edge's), a
wire on a lower block (the contour starts away from the wire), the
GF180 contact test case's jog (a short edge between a first and a
second edge only by the polygon's order), a plate with three holes of
different sizes (the holes' order), two combs and three random clusters
of more than 100 edges (the sweep, ties included), a U and two boxes
(``notch``, ``space``), and the jog's cell placed in the eight
orientations (the reference's deep mode picks in the cell's frame;
davinci checks a layout placed at right angles flat, so it gives the
reference's flat answer there -- held, and the deep one a strict
expected failure).

THE ANSWERS ARE THE REFERENCE'S. ``data/first_edges_pick/
klayout_0_30_9.json`` holds every scene as rings and, per check and
mode, KLayout 0.30.9's pairs and its ``first_edges`` / ``second_edges``
(native build, ``Region.<check>_check`` on layer 1/0, flat and with a
DeepShapeStore). The layout is rebuilt here from the rings; nothing in
the file was written by hand.

A PAIR OF TWO POLYGONS (``space``) keeps the polygon met first, first:
the reference's own choice there follows its local processor's visiting
order and the owner ruled any fixed pick fine for it ("for space, it
should randomly pick one and give the other"). For ``space`` the union
of first and second is held exactly, and the split where every pair is
one polygon's.
"""

import json
import os

import pytest

import davinci

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "first_edges_pick", "klayout_0_30_9.json")
FIXTURE = json.load(open(DATA))
VALUE = FIXTURE["value_dbu"] / FIXTURE["dbu_per_um"]
RECORDS = {r["scene"]["name"]: r for r in FIXTURE["records"]}
FLAT = [n for n, r in RECORDS.items() if not r["scene"]["placements"]]


def _write(scene, path):
    """The scene's cells and placements as a GDS, through the klayout wheel (the suite's writer)."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.dbu = 1.0 / FIXTURE["dbu_per_um"]
    li = ly.layer(*FIXTURE["layer"])
    cells = {name: ly.create_cell(name) for name in scene["cells"]}
    for name, rings in scene["cells"].items():
        for ring in rings:
            poly = kdb.Polygon([kdb.Point(x, y) for x, y in ring["hull"]])
            for hole in ring["holes"]:
                poly.insert_hole([kdb.Point(x, y) for x, y in hole])
            cells[name].shapes(li).insert(poly)
    for p in scene["placements"]:
        trans = kdb.Trans(p["rot"], p["mirror"], kdb.Vector(p["x"], p["y"]))
        cells[p["parent"]].insert(kdb.CellInstArray(cells[p["child"]].cell_index(), trans))
    ly.write(path)


def _edges(layer):
    """An edge layer as the sorted [x1, y1, x2, y2] list the fixture stores, direction included."""
    a = layer.edge_array
    return sorted([int(a.x1[i]), int(a.y1[i]), int(a.x2[i]), int(a.y2[i])] for i in range(a.size))


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    """Davinci's first and second edges of every scene and check, computed once per process."""
    root = tmp_path_factory.mktemp("first_edges_pick")
    out = {}
    for name, record in RECORDS.items():
        path = str(root / f"{name}.gds")
        _write(record["scene"], path)
        layer = davinci.Layout(path, top_cell="TOP").read_layer(*FIXTURE["layer"])
        for check in FIXTURE["checks"]:
            pairs = getattr(layer, check)(VALUE)
            out[name, check] = (_edges(pairs.first_edges()), _edges(pairs.second_edges()))
    return out


def _want(name, check, mode="flat"):
    k = RECORDS[name]["answers"][f"{check}:{FIXTURE['value_dbu']}:{mode}"]
    return k["first_edges"], k["second_edges"]


@pytest.mark.parametrize("check", ["width", "notch"])
@pytest.mark.parametrize("name", FLAT)
def test_a_one_polygon_pair_is_split_as_the_reference_splits_it(answers, name, check):
    first, second = answers[name, check]
    want_first, want_second = _want(name, check)
    assert (first, second) == (want_first, want_second), f"{name} {check}"


@pytest.mark.parametrize("name", FLAT)
def test_a_space_pairs_edges_together_are_the_references(answers, name):
    first, second = answers[name, "space"]
    want_first, want_second = _want(name, "space")
    assert sorted(first + second) == sorted(want_first + want_second), name


def test_a_space_notch_is_split_as_the_reference_splits_it(answers):
    assert answers["u_shape_notch", "space"] == _want("u_shape_notch", "space")


def test_the_scenes_cover_both_scanner_forms():
    many = [n for n in FLAT if RECORDS[n]["edges"] > 100]
    few = [n for n in FLAT if RECORDS[n]["edges"] <= 100]
    assert len(many) >= 2 and len(few) >= 5


def test_the_eight_orientations_are_split_in_the_top_frame(answers):
    """A layout placed at right angles is checked flat: the top frame's pick, the reference's flat answer."""
    first, second = answers["jog_eight_orientations", "width"]
    assert (first, second) == _want("jog_eight_orientations", "width")


@pytest.mark.xfail(strict=True, reason=(
    "the reference's deep mode picks a one-polygon pair's first edge in each cell's own frame (a cell placed "
    "turned or mirrored gives the cell frame's pick there); davinci checks a layout placed at right angles flat, "
    "in the top frame -- the reference's flat answer (KI-ORD-02; both edges together are the same)"))
def test_the_eight_orientations_follow_the_reference_deep(answers):
    first, second = answers["jog_eight_orientations", "width"]
    assert (first, second) == _want("jog_eight_orientations", "width", "deep")


def test_the_eight_orientations_have_the_references_edges(answers):
    first, second = answers["jog_eight_orientations", "width"]
    want_first, want_second = _want("jog_eight_orientations", "width", "deep")
    assert sorted(first + second) == sorted(want_first + want_second)


def test_the_references_one_polygon_split_differs_by_mode_only_on_the_placed_scene():
    # a single-polygon check (width, notch) splits alike flat and deep on a flat scene; the reference's space
    # check, a local processor's, may split differently by mode (the combs do)
    for name in RECORDS:
        for check in ("width", "notch"):
            same = _want(name, check) == _want(name, check, "deep")
            assert same == (name != "jog_eight_orientations" or check != "width"), (name, check)
