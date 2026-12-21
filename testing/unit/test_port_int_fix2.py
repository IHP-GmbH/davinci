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
"""Deck regressions: directed corners, property contributors and report owners."""

import importlib
import xml.etree.ElementTree as ET

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.cpproute import CppLayer
from davinci.props import Props


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """Keep each small oracle check on the compiled route."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.0)


def _refuse(*_args, **_kwargs):
    """Reject any hidden call to the preserved computation."""
    raise AssertionError("native regression called the preserved body")


def _design(tmp_path, deep, width):
    """Asymmetric corners, a hole, nested mirrors and an array, with a flat twin."""
    layout = kdb.Layout()
    layout.dbu = .001
    leaf = layout.create_cell("LEAF")
    shift = 0 if width == 32 else 1 << 30
    points = [(0, 0), (0, 610), (70, 540), (70, 70)]
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Polygon([
        kdb.Point(x + shift, y) for x, y in points]))
    hole = kdb.Polygon(kdb.Box(shift + 1000, 0, shift + 3000, 2000))
    hole.insert_hole([kdb.Point(shift + x, y) for x, y in
                      [(1200, 200), (1800, 200), (1600, 700)]])
    leaf.shapes(layout.layer(1, 0)).insert(hole)
    mid = layout.create_cell("MID")
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans()))
    upper = layout.create_cell("UPPER")
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans()))
    top = layout.create_cell("TOP")
    for mirror in (False, True):
        for turn in range(4):
            top.insert(kdb.CellInstArray(upper.cell_index(), kdb.Trans(
                turn, mirror, (turn + 4 * mirror) * 10000, 0)))
    top.insert(kdb.CellInstArray(
        upper.cell_index(), kdb.Trans(1, True, 0, 20000),
        kdb.Vector(10000, 0), kdb.Vector(0, 10000), 2, 2))
    if not deep:
        top.flatten(True)
    path = tmp_path / "corners.gds"
    layout.write(str(path))
    return path, layout, top


def _pair_rows(layer):
    """Both directed edges in report order, without endpoint normalization."""
    array = layer.edge_pair_array
    return sorted(zip(*(np.asarray(getattr(array, name)).tolist() for name in
                        ("a_x1", "a_y1", "a_x2", "a_y2",
                         "b_x1", "b_y1", "b_x2", "b_y2"))))


def _oracle_pairs(pairs):
    """The oracle's incoming and outgoing edges with their original directions."""
    return sorted((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y,
                   p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y)
                  for p in pairs.each())


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("bounds", [(0., 87.), (87., 181.), (181., 360.)])
def test_directed_corners_equal_database_oracle(
        tmp_path, monkeypatch, deep, width, negate, bounds):
    """Count equality alone misses reversed pairs and mirrored corner selection."""
    path, layout, top = _design(tmp_path, deep, width)
    source = davinci.Layout(str(path)).read_layer(1, 0)
    assert source.coord_dtype == np.dtype(f"int{width}")
    oracle = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    # Exercise the deck's empty circle subtraction as well as stored inputs.
    source = source - source._layout.read_layer(99, 0)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _refuse)
    name = "without_angle" if negate else "with_angle"
    before = cpproute.route_counts()["cpp"].get(name, 0)
    result = getattr(source, name)(*bounds)
    assert _pair_rows(result) == _oracle_pairs(oracle.with_angle(*bounds, negate))
    assert result.coord_dtype == np.dtype(f"int{width}")
    assert cpproute.route_counts()["cpp"].get(name, 0) == before + 1
    if bounds == (0., 87.) and not negate:
        assert _pair_rows(result) == _oracle_pairs(
            oracle.corners_edge_pairs(-180., -93., True, False))


@pytest.mark.parametrize("width", [32, 64])
def test_bulk_property_contributors_include_touches_and_holes(width):
    """The shared index includes contained, touching and holed contributors."""
    rings = [[(x, 0), (x, 100), (x + 100, 100), (x + 100, 0)]
             for x in range(0, 6400, 200)]
    rings += [[(100, 100), (100, 200), (200, 200), (200, 100)]]
    rings += [[(10, 10), (10, 80), (80, 80), (80, 10)]]
    rings += [[(7000, 0), (7000, 500), (7500, 500), (7500, 0), (7000, 0),
               (7100, 100), (7400, 100), (7400, 400), (7100, 400),
               (7100, 100), (7000, 0)]]
    rings += [[(7200, 200), (7200, 300), (7300, 300), (7300, 200)]]
    x = np.array([p[0] for ring in rings for p in ring], dtype=f"int{width}")
    y = np.array([p[1] for ring in rings for p in ring], dtype=f"int{width}")
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    source = _kernel.Region.from_rings(1, x, y, sizes, merge=False)
    result = _kernel.port_p2_merge(source, 1)
    props = Props(len(rings))
    props.put("tag", np.arange(len(rings), dtype=float))
    actual = _kernel.port_p2_merged_properties(source, result, props)
    sx, sy, ss = result.rings()
    start, expected = 0, []
    oracle_sources = [kdb.Region(kdb.Polygon([kdb.Point(*p) for p in r])) for r in rings]
    for size in ss:
        polygon = kdb.Region(kdb.Polygon([kdb.Point(int(px), int(py)) for px, py in
                                         zip(sx[start:start + size], sy[start:start + size])]))
        hits = [i for i, region in enumerate(oracle_sources)
                if not polygon.interacting(region).is_empty()]
        expected.append(float(max(hits)))
        start += size
    np.testing.assert_array_equal(actual.column("tag"), expected)


def test_generated_edge_provenance_is_not_an_edge_row_index(tmp_path, monkeypatch):
    """Joined edge provenance can exceed the surviving edge owner's row count."""
    path, _layout, _top = _design(tmp_path, False, 32)
    layout = davinci.Layout(str(path))
    from davinci.arrays import EdgeArray
    from davinci._core import _generated_edge_report_arrays as edge_report_arrays

    values = np.array([0], dtype=np.int32)
    owner = davinci.Layer.from_edge_array(layout.read_layer(1, 0), EdgeArray(
        np.array([0], dtype=np.int64), values, values, values + 10, values))
    owner._edge_owner_id = owner.lay_id
    derived = davinci.Layer.from_edge_array(owner, EdgeArray(
        np.array([17], dtype=np.int64), values, values, values + 10, values))
    monkeypatch.setattr(CppLayer, "_cpp_fallback", _refuse)
    cells, *_coords = edge_report_arrays(derived, None)
    assert cells.size == 1
    report = importlib.import_module("davinci.report").report(
        str(tmp_path / "edge.lyrdb"), layout, threads=1)
    assert report.add_output(derived, "edge", notes=None) == 1
    assert report.save() == 1


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("comparison", ["==", "!="])
def test_comparison_report_preserves_receiver_cell(tmp_path, monkeypatch, deep, comparison):
    """Equality and inequality edges are flat answers: the top cell owns them, deep or flat.

    Their coordinates are the top cell's frame; attributing them to a leaf
    cell made every flattening reader place each edge once per placement.
    """
    path, _layout, _top = _design(tmp_path, deep, 32)
    layout = davinci.Layout(str(path))
    source = layout.read_layer(1, 0)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _refuse)
    result = source.width(.07, filtering_option=comparison)
    assert result.size > 0
    report_path = tmp_path / "comparison.lyrdb"
    report = importlib.import_module("davinci.report").report(str(report_path), layout, threads=1)
    assert report.add_output(result, "comparison", notes=None) == result.size
    report.save()
    cells = {item.findtext("cell") for item in ET.parse(report_path).findall("./items/item")}
    assert cells == {"TOP"}


def test_comparison_retains_explicit_wide_receiver(tmp_path, monkeypatch):
    """A generated int64 receiver can belong to an otherwise int32 layout."""
    path, _layout, _top = _design(tmp_path, False, 32)
    original = davinci.Layout(str(path)).read_layer(1, 0)
    x, y, sizes, _offsets = original._host_row_vertices()
    source = davinci.Layer.from_vertices(
        1, 0, np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64),
        sizes, layout=original._layout)
    source._register(original._layout.store, is_original=False)
    assert source.coord_dtype == np.dtype("int64")
    monkeypatch.setattr(CppLayer, "_cpp_fallback", _refuse)
    result = source.width(.07, filtering_option="!=")
    assert result.size > 0
    assert result.coord_dtype == np.dtype("int64")
