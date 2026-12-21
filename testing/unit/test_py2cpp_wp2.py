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
"""Differential checks for edge-pair storage, selection and conversion."""

import importlib
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _cmdpairconv
import _gdsgen
from davinci import _kernel
from davinci._cppchecks import CppChecksMixin
from davinci.arrays import EdgePairArray
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from davinci.layout import Layout

NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
TABLE = _cmdpairconv.load_pair_table()


def _legacy(rows, flags=None):
    """Expose the same eight columns through a foreign array wrapper."""
    return SimpleNamespace(**dict(zip(NAMES, rows.T)), symmetric=flags,
                           size=len(rows), dtype=rows.dtype)


def _same(actual, expected):
    """Compare the row shape, values and exact boundary dtype."""
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


def _horizontal(distances, dtype):
    """Directed parallel edges with a known integer distance per pair."""
    rows = np.zeros((len(distances), 8), dtype=dtype)
    x = 100 * np.arange(len(rows))
    rows[:, 0] = rows[:, 6] = x
    rows[:, 2] = rows[:, 4] = x + 10
    rows[:, 5] = rows[:, 7] = distances
    return rows


def _polygons(array, enlargement):
    """Exercise the routed body with dbu=1 and capture its fallback or result."""
    source = SimpleNamespace(edge_pair_array=array, lay_type="edge_pair", _layer=0, _datatype=1,
                             is_raw=lambda: False, _dbu=lambda: 1,
                             _cpp_fallback=lambda cmd, arg: (cmd, arg),
                             _cpp_answer=lambda cmd, region: SimpleNamespace(region=region))
    return CppChecksMixin.polygons(source, enlargement)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_pair_admission_is_an_independent_snapshot(dtype):
    rows = np.arange(80, dtype=dtype).reshape(10, 8)[::-3]
    expected = rows.copy()
    flags = np.array([1, 0, 0, 1], dtype=np.uint8)
    pairs = _kernel.PairRows.from_array(_legacy(rows, flags))
    assert _kernel.PairRows.from_array(pairs) is pairs
    rows[:] = -11
    flags[:] = 0
    for name, column in zip(NAMES, expected.T):
        exported = getattr(pairs, name)
        _same(exported, column)
        exported[:] = -42
        _same(getattr(pairs, name), column)
    pairs.symmetric[:] = False
    _same(pairs.symmetric, np.array([True, False, False, True]))
    right = _kernel.PairRows.from_array(_legacy(expected.astype(np.int64)))
    assert right.symmetric is None
    joined = right.join(pairs)
    _same(joined.symmetric, np.r_[np.zeros(len(right), bool), pairs.symmetric])
    for name, column in zip(NAMES, expected.T):
        _same(getattr(joined, name), np.tile(column, 2).astype(np.int64))


def test_admission_reports_the_first_invalid_column():
    source = _legacy(_horizontal([1, 2], np.int32), [True])
    source.b_y1 = [12]
    with pytest.raises(ValueError) as error:
        _kernel.PairRows.from_array(source)
    assert str(error.value) == "edge-pair column length mismatch"
    source.b_y1 = [12, 13]
    with pytest.raises(ValueError) as error:
        _kernel.PairRows.from_array(source)
    assert str(error.value) == "edge-pair symmetry length mismatch"
    source.dtype = np.dtype("uint32")
    with pytest.raises(TypeError) as error:
        _kernel.PairRows.from_array(source)
    assert str(error.value) == "native edge pairs is dtype('uint32'), which is not the run's int32 or int64 coordinate width"


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("negate,lo,hi", [(False, 2, 5), (True, 2, 5), (False, 9, -1)])
@pytest.mark.parametrize("absent", [True, False])
def test_distance_filter_gathers_the_same_rows(dtype, owner, negate, lo, hi, absent):
    distances = np.array([3, 0, 5, 2, 4, 1, 3, 5])
    rows = _horizontal(distances, dtype)
    flags = None if absent else distances % 2 == 0
    array = _legacy(rows, flags)
    if owner:
        array = _kernel.PairRows.from_array(array)
    nets = (2**60 + np.arange(len(rows), dtype=np.int64))[::-1]
    props = {"number": np.array([1, 9, np.nan, 2, 6, -4, np.inf, 1]),
             "text": np.array([None, "a", "水", "", None, "é", "node", None], object)}
    chosen = ((distances >= lo) & ((hi < 0) | (distances < hi))) != negate
    result, sym, labels, selected = _kernel.port_p4_distance_filter(array, lo, hi, negate, nets, props)
    _same(result, rows[chosen].T)
    _same(sym, (np.zeros(len(rows), bool) if absent else flags)[chosen])
    _same(labels, nets[chosen])
    assert selected.keys() == props.keys()
    for key, column in props.items():
        _same(selected[key], column[chosen])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 17, 170])
def test_edge_order(dtype, count):
    rows = _horizontal(np.arange(count) % 9, dtype)[::-1]
    array = _kernel.PairRows.from_array(_legacy(rows))
    _same(_kernel.port_p3_pair_edges(array, 1).rows(), rows.reshape(-1, 4).astype(np.int32))


@pytest.mark.parametrize("value", [2**31, -2**31 - 1])
def test_narrow_pair_owner_rejects_unrepresentable_coordinates(value):
    source = _legacy(_horizontal([3], np.int32))
    source.a_x1 = np.array([value], dtype=np.int64)
    with pytest.raises(OverflowError, match="^edge-pair coordinate exceeds int32$"):
        _kernel.PairRows.from_array(source)
    source.a_x1[:] = -(2**31)
    _same(_kernel.PairRows.from_array(source).a_x1, source.a_x1.astype(np.int32))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("enlargement", [0, 3, -1])
def test_raw_hulls_and_merged_rings(dtype, owner, enlargement):
    records = TABLE["pairs"][:32]
    rows = np.array([r["first"] + r["second"] for r in records], dtype=dtype)
    # The first two cases coincide, while the other test shapes merge independently.
    offsets = [0, 0, *range(1000, 1000 * (len(records) - 1), 1000)]
    rows[:, ::2] += np.asarray(offsets, dtype=dtype)[:, None]
    flags = np.array([r["symmetric"] for r in records])
    payload = _legacy(rows, flags)
    if owner:
        payload = _kernel.PairRows.from_array(payload)
    result = _polygons(payload, enlargement)
    rings = [[(x + dx, y) for x, y in ring] for dx, r in zip(offsets, records)
             for ring in r["polygons"][str(enlargement)]]
    raw = np.asarray([v for ring in rings for v in ring], dtype=dtype)
    sizes = np.asarray([len(ring) for ring in rings], dtype=np.int64)
    for got, expected in zip(result._raw_rows, (*raw.T, sizes)):
        _same(got, expected)
    merged = _kernel.Region.from_rings(1, *raw.T, sizes, merge=True)
    for got, expected in zip(result.region.rings(), merged.rings()):
        _same(got, expected)
    if enlargement == 0:
        assert merged.count() < len(sizes) < len(records)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_empty_and_dropped_hulls(dtype):
    for rows in (np.empty((0, 8), dtype=dtype), np.zeros((3, 8), dtype=dtype)):
        pairs = _kernel.PairRows.from_array(_legacy(rows))
        answer = _polygons(pairs, 0)
        assert answer.region.count() == 0
        for col, width in zip(answer._raw_rows, (dtype, dtype, np.int64)):
            _same(col, np.empty(0, width))


def test_refusal_boundaries_and_error_order():
    rows = _horizontal([5], np.int64)
    for offset in (-(2**29), 2**29 - 10):
        shifted = rows.copy()
        shifted[:, ::2] += offset
        answer = _polygons(_legacy(shifted), 0)
        assert answer.region.count() == 1
        shifted[:, ::2] += -1 if offset < 0 else 1
        assert _polygons(_legacy(shifted), 0) == ("polygons", 0)
    points = _legacy(np.zeros((1, 8), dtype=np.int64))
    assert _polygons(points, 2**30).region.count() == 1
    for e in (2**30 + 1, -2**30 - 1):
        assert _polygons(points, e) == ("polygons", e)
    # The hull fits int8 at 127. One more dbu still fits the bridge, but the
    # caller declines it before creating a region.
    points = _legacy(np.full((1, 8), 126, dtype=np.int8))
    assert _polygons(points, 1).region.count() == 1
    assert _polygons(points, 2) == ("polygons", 2)
    source = _legacy(rows, np.zeros((1, 1)))
    source.b_y2 = np.zeros(3)
    with pytest.raises(ValueError) as error:
        _polygons(source, 2**30 + 1)
    assert str(error.value) == "pair_polygons: eight one-dimensional columns of one length"


def test_polygon_legacy_admission_only_reads_the_endpoints():
    rows = _horizontal([4], np.int32)
    source = SimpleNamespace(**dict(zip(NAMES, rows.T)))
    rows.setflags(write=False)
    source.a_x1 = rows[:, 0]
    assert _polygons(source, 0).region.count() == 1
    # A readonly int32 column used to be widened by the binding. An already
    # wide readonly column went through its writable int64 memoryview.
    source.b_y1 = np.array([4], np.int64)
    source.b_y1.setflags(write=False)
    with pytest.raises(ValueError) as error:
        _polygons(source, 0)
    assert str(error.value) == "buffer source array is read-only"


def test_symmetry_bytes_follow_the_carriers_dtype():
    rows = _horizontal([3, 3, 3], np.int32)
    flags = np.array([255, 0, 7], dtype=np.uint8)
    legacy = _legacy(rows, flags)
    native = _kernel.PairRows.from_array(legacy)
    _same(native.symmetric.view(np.uint8), flags)
    for array in (legacy, native):
        expected = np.ascontiguousarray(array.symmetric, dtype=np.uint8)
        result = _kernel.port_p4_distance_filter(array, 3, 4, False)
        _same(result[1].view(np.uint8), expected)


def test_distance_snapshots_before_reading_legacy_symmetry():
    class LegacyPairs(SimpleNamespace):
        @property
        def symmetric(self):
            self.a_x1[:] = 2**29 + 1
            return None

    rows = _horizontal([3], np.int32)
    source = LegacyPairs(**{name: col.copy() for name, col in zip(NAMES, rows.T)}, dtype=rows.dtype)
    result, sym, nets, props = _kernel.port_p4_distance_filter(source, 3, 4, False)
    _same(result, rows.T)
    _same(sym, np.zeros(1, bool))
    assert nets is None and props == {}


def test_short_flags_are_only_read_for_selected_rows():
    rows = _horizontal([3, 7], np.int64)
    source = _legacy(rows, [True])
    result, sym, *_ = _kernel.port_p4_distance_filter(source, 3, 4, False)
    _same(result, rows[:1].T)
    _same(sym, np.ones(1, bool))
    with pytest.raises(IndexError) as error:
        _kernel.port_p4_distance_filter(source, 7, 8, False)
    assert str(error.value) == "Out of bounds on buffer access (axis 0)"
    source.b_x1[1] = 2**29 + 1
    with pytest.raises(OverflowError) as error:
        _kernel.port_p4_distance_filter(source, 0, -1, False)
    assert str(error.value) == "edge-pair distance coordinates exceed the proven bound"


@pytest.mark.parametrize("count", [32, 320])
def test_native_consumers_make_zero_coordinate_exports(count):
    pairs = _kernel.PairRows.from_array(_legacy(_horizontal(np.arange(count) % 7, np.int32)))
    before = _kernel.port_p4_pair_exports()
    _kernel.port_p4_distance_filter(pairs, 2, 5, False)
    _kernel.port_p3_pair_edges(pairs, 1)
    _polygons(pairs, 0)
    assert _kernel.port_p4_pair_exports() == before
    pairs.a_x1[:] = -1
    assert _kernel.port_p4_pair_exports() == before + 1


def test_filtered_pairs_to_edges_and_polygons_report(tmp_path):
    shape = _gdsgen.boundary(1, 0, [(0, 0), (0, 100), (100, 100), (100, 0)])
    path = tmp_path / "scene.gds"
    path.write_bytes(_gdsgen.library(_gdsgen.structure("TOP", shape)))
    layout = Layout(str(path))
    source = layout.read_layer(1, 0)
    rows = _horizontal([3, 7, 3], np.int32)
    owner = _kernel.PairRows.from_array(EdgePairArray(*rows.T))
    filtered = Layer.from_edge_pairs(source, owner).with_distance(0.003)
    selected = rows[[0, 2]]
    edges = _kernel.port_p3_pair_edges(filtered.edge_pair_array, 1 << 16)
    edge_layer = CppLayer.born("edge", filtered, edges)
    polys = filtered.polygons()
    expected_edges = CppLayer.born("edge", source, _kernel.Edges.from_rows(1 << 16, selected.reshape(-1, 4)))
    boxes = np.array([[[x, 0], [x, 3], [x + 10, 3], [x + 10, 0]] for x in (0, 200)], np.int32)
    xy = boxes.reshape(-1, 2)
    expected_polys = CppLayer.born("polygon", source, _kernel.Region.from_rings(1 << 16, *xy.T, [4, 4]))
    report_module = importlib.import_module("davinci.report")

    def items(label, edge_output, polygon_output):
        dest = tmp_path / (label + ".lyrdb")
        report = report_module.report(str(dest), layout, threads=1)
        assert report.add_output(edge_output, "edges", notes=None) == 4
        assert report.add_output(polygon_output, "polygons", notes=None) == 2
        assert report.save() == 6
        return [(item.findtext("category"), item.findtext("cell"),
                 [v.text for v in item.findall("values/value")]) for item in ET.parse(dest).iter("item")]

    assert items("actual", edge_layer, polys) == items("oracle", expected_edges, expected_polys)


def test_pair_polygon_coordinate_admission():
    edge = ([0], [0], [3], [0])
    with pytest.raises(ValueError, match="eight one-dimensional columns"):
        _kernel.pair_polygons(edge[:2], edge, 0)
    with pytest.raises(TypeError, match="coordinates must hold integers"):
        _kernel.pair_polygons(edge, ([0.5], *edge[1:]), 0)


def test_failed_pair_array_publication_can_be_retried(monkeypatch):
    pairs = _kernel.PairRows.from_array(_legacy(_horizontal([3, 4], np.int32)))
    original = np.asarray
    failures = []

    def refuse_owner(value, *args, **kwargs):
        if type(value).__name__ == "array" and hasattr(value, "memview"):
            failures.append(True)
            raise MemoryError("array export refused")
        return original(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", refuse_owner)
        with pytest.raises(MemoryError, match="array export refused"):
            _kernel.port_p4_distance_filter(pairs, 0, -1, False)
    assert failures == [True]
    answer = _kernel.port_p4_distance_filter(pairs, 0, -1, False)
    _same(answer[0], _horizontal([3, 4], np.int32).T)
