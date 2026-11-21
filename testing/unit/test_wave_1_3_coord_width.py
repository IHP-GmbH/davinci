# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Placement-triggered width promotion preserves exact rows and geometry."""

import math

import davinci
import klayout.db as db
import numpy as np
import pytest

import _gdsgen as g
from davinci import cpproute
from davinci.settings import settings
from hiercorpus.compare import assert_equal, kl_snapshot, snapshot

pytestmark = [pytest.mark.host]
LIMIT = 1 << 29
COORDS = ("x", "y", "col_step_x", "col_step_y", "row_step_x", "row_step_y")


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """Keep the command proof on the compiled route with one worker thread."""
    monkeypatch.setattr(settings, "threads", 1)


def _base():
    """Return a small layout with both placement tables already populated."""
    layout = db.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("LEAF")
    leaf.shapes(layout.layer(1, 0)).insert(db.Box(0, 0, 100, 200))
    top = layout.create_cell("TOP")
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(300, 400)))
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(500, 600),
                                db.Vector(1000, 0), db.Vector(0, 2000), 2, 2))
    return layout, top, leaf


@pytest.mark.parametrize("field", ("sref_x", "sref_y", *COORDS))
@pytest.mark.parametrize("value", (-LIMIT - 1, -LIMIT, LIMIT, LIMIT + 1))
def test_placement_row_promotes_before_any_column_is_appended(tmp_path, field, value):
    """Every placement coordinate can trigger promotion, including late columns."""
    row = dict.fromkeys(COORDS, 0)
    key = field.removeprefix("sref_")
    row[key] = value
    if field.startswith("sref_"):
        placement = g.sref("LEAF", row["x"], row["y"])
    else:
        points = [(row["x"], row["y"]),
                  (row["x"] + 2 * row["col_step_x"], row["y"] + 2 * row["col_step_y"]),
                  (row["x"] + 2 * row["row_step_x"], row["y"] + 2 * row["row_step_y"])]
        placement = (g.rec(g.AREF) + g.rec(g.SNAME, b"LEAF")
                     + g.rec(g.COLROW, g.i2(2, 2)) + g._xy(points) + g.rec(g.ENDEL))
    path = tmp_path / "placements.gds"
    seed = g.sref("LEAF", 300, 400) + g.aref("LEAF", 500, 600, 2, 2, 1000, 2000)
    shape = g.boundary(1, 0, [(0, 0), (0, 200), (100, 200), (100, 0)])
    path.write_bytes(g.library(g.structure("LEAF", shape)
                               + g.structure("TOP", seed + placement)))
    opened = davinci.Layout(str(path))
    dtype = np.dtype("int64" if abs(value) > LIMIT else "int32")
    assert opened.coord_width == dtype.name
    instances, arrays = opened.instance_columns(), opened.array_instance_columns()
    for columns, keys in ((instances, ("x", "y")), (arrays, COORDS)):
        assert len({len(column) for column in columns.values()}) == 1
        for name in keys:
            assert np.asarray(columns[name]).dtype == dtype
    assert tuple(int(instances[k][0]) for k in ("x", "y")) == (300, 400)
    assert tuple(int(arrays[k][0]) for k in COORDS) == (500, 600, 1000, 0, 0, 2000)
    columns = instances if field.startswith("sref_") else arrays
    assert int(columns[key][-1]) == value
    source = opened.read_layer(1, 0)
    assert source.coord_dtype == dtype
    before = cpproute.route_counts()["cpp"].get("merged", 0)
    result = source.merged()
    assert cpproute.route_counts()["cpp"].get("merged", 0) > before
    oracle = db.Layout()
    oracle.read(str(path))
    want = db.Region(oracle.top_cell().begin_shapes_rec(oracle.layer(1, 0))).merged()
    assert_equal(snapshot(result, properties=False), kl_snapshot(want))


@pytest.mark.parametrize("offset", (0, 2147475000, -2147475000))
@pytest.mark.parametrize("flat", (False, True))
def test_extreme_nested_images_match_flat_and_integer_oracles(request, tmp_path, offset, flat):
    """Promoted runs retain rotations, mirrors, arrays and nested magnification."""
    from _frozen import Frozen

    layout, top, leaf = _base()
    middle = layout.create_cell("MID")
    middle.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(1.5, 0, False, 0, 0)))
    nest = layout.create_cell("NEST")
    nest.insert(db.CellInstArray(middle.cell_index(), db.Trans(100, 200),
                                 db.Vector(1000, 0), db.Vector(0, 2000), 2, 2))
    for rotation in range(4):
        for mirror in (False, True):
            top.insert(db.CellInstArray(nest.cell_index(),
                                        db.Trans(rotation, mirror, offset, offset)))
    want = db.Region(top.begin_shapes_rec(layout.layer(1, 0))).merged()
    if flat:
        top.flatten(-1, True)
    path = tmp_path / "images.gds"
    layout.write(str(path))
    opened = davinci.Layout(str(path))
    source = opened.read_layer(1, 0)
    assert opened.coord_width == ("int64" if offset else "int32")
    before = cpproute.route_counts()["cpp"].get("merged", 0)
    result = source.merged()
    assert cpproute.route_counts()["cpp"].get("merged", 0) > before
    assert_equal(snapshot(result, properties=False), kl_snapshot(want))
    # The preserved flat body is a second oracle, independent of placement
    # IO: its merge of the flattened file, frozen in
    # data/frozen/test_wave_1_3_coord_width.json (see _frozen).
    got, frozen = Frozen(__file__).expect(request, snapshot(result, properties=False))
    assert got == frozen


@pytest.mark.parametrize("flat", (False, True))
@pytest.mark.parametrize("offset", (2147475000, -2147475000))
@pytest.mark.parametrize("command", (
    "inside", "covering", "not_inside", "not_covering", "select_inside",
    "select_covering", "select_not_inside", "select_not_covering"))
def test_promoted_relations_use_wide_integer_predicates(tmp_path, flat, offset, command):
    """All containment forms accept promoted inputs and stay on the native route."""
    layout, top, leaf = _base()
    leaf.shapes(layout.layer(1, 0)).insert(db.Polygon([
        db.Point(300, 0), db.Point(450, 150), db.Point(600, 0)]))
    leaf.shapes(layout.layer(8, 0)).insert(db.Box(10, 10, 90, 190))
    leaf.shapes(layout.layer(8, 0)).insert(db.Polygon([
        db.Point(280, -20), db.Point(450, 180), db.Point(620, -20)]))
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(offset, offset)))
    if flat:
        top.flatten(-1, True)
    path = tmp_path / "relation.gds"
    layout.write(str(path))
    opened = davinci.Layout(str(path))
    a, b = opened.read_layer(1, 0), opened.read_layer(8, 0)
    counter = command if command.endswith("inside") else command.removeprefix("select_")
    before = cpproute.route_counts()["cpp"].get(counter, 0)
    result = getattr(a, command)(b)
    assert cpproute.route_counts()["cpp"].get(counter, 0) > before
    oracle_a = db.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    oracle_b = db.Region(top.begin_shapes_rec(layout.layer(8, 0)))
    want = getattr(oracle_a, command)(oracle_b)
    assert_equal(snapshot(result, properties=False), kl_snapshot(want))


@pytest.mark.parametrize("row", (
    (2147475000, 2147475000, 2147475220, 2147475000),
    (-2147475000, -2147475000, -2147475000, -2147474780),
    (-2147483648, -2147483648, 2147483647, 2147483647)))
def test_length_uses_wide_squares_and_exact_integer_root(tmp_path, row):
    """Even a diagonal across both int32 extremes has an exact native length."""
    layout, _, _ = _base()
    path = tmp_path / "length.gds"
    layout.write(str(path))
    like = davinci.Layout(str(path)).read_layer(1, 0).to_edges()
    edges = cpproute._edge_layer(like, np.asarray([row], dtype=np.int64))
    squared = (row[2] - row[0]) ** 2 + (row[3] - row[1]) ** 2
    root = math.isqrt(squared)
    length = root + (squared - root * root > root)
    # The integer oracle's edge difference can wrap across the full int32
    # span; its double-coordinate edge keeps both endpoint differences.
    assert length == int(db.DEdge(*row).length() + 0.5)
    before = cpproute.route_counts()["cpp"].get("with_length", 0)
    result = edges.with_length(length / 1000)
    assert cpproute.route_counts()["cpp"].get("with_length", 0) > before
    array = result.edge_array
    got = list(zip(*(np.asarray(getattr(array, key)).tolist()
                     for key in ("x1", "y1", "x2", "y2"))))
    oracle = db.Edge(*row)
    assert got == [(oracle.x1, oracle.y1, oracle.x2, oracle.y2)]
    before = cpproute.route_counts()["cpp"].get("without_length", 0)
    result = edges.without_length(length / 1000)
    assert cpproute.route_counts()["cpp"].get("without_length", 0) > before
    assert len(np.asarray(result.edge_array.x1)) == 0
