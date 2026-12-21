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
"""Unmerged operands, lazy owners and registry row composition."""
import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.cpproute import CppLayer, MergedView, route_counts
from davinci.layer import Layer, edges_known_merged, mark_edges_merged
from davinci.settings import settings
from test_cmd_edges import _ring_edges, _source
from test_py2cpp_full_py030 import box, columns, same_columns

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def _rows(rings):
    return kernel.Region.from_rings(0, *columns(rings, np.int64), merge=False)


@pytest.mark.parametrize("rings", [[], [box(-(1 << 31))], [box(3), box(3), box(29)]])
def test_source_stream_and_hollow_stream(rings):
    adopted = CppLayer.adopt(_source(rings))
    want = columns(rings, np.int64)
    same_columns(adopted._cpp_stream(), want)
    rows = adopted._cpp_rows_region()
    assert rows.count() == len(rings)
    assert adopted._handle is None
    before = route_counts()["cpp"].get("join", 0)
    hollow = adopted._cpp_answer("join", rows, merged=False)
    assert route_counts()["cpp"]["join"] == before + 1
    assert hollow._source is None and hollow._cpp_rows_region() is rows
    actual = hollow._cpp_stream()
    assert all(a is b for a, b in zip(hollow._cpp_stream(), actual))
    same_columns(actual, want)
    assert hollow._cpp_region().count() == len({tuple(r) for r in rings})


@pytest.mark.parametrize("positions", [[], [0], [2, 0, 2]])
def test_one_hop_reference_uses_parent_order(positions):
    rings = [box(0), box(20), box(20), box(40)]
    whole = _rows(rings)
    receiver = CppLayer.born("polygon", _source([]), whole)
    parent = np.array([0, 2, 3], np.int64)
    picked = whole.select(parent)
    ref = receiver._cpp_reference("select", whole, parent, picked)
    owner_id = ref._ref_base_id
    assert ref._layout.store.is_reserved(owner_id)
    choices = np.array(positions, np.int32)
    # Supply a picked stream with the requested order, including repeated IDs.
    model = np.take(parent, choices)
    children = _rows([rings[row] for row in model])
    nested = ref._cpp_reference("select", picked, choices, children)
    assert nested._ref_base_id == owner_id and nested._clean == ref._clean
    np.testing.assert_array_equal(nested.index_ref, model)
    assert nested.index_ref.dtype == np.int64 and ref._layout.store.is_reserved(owner_id)
    same_columns(nested._cpp_stream(), columns([rings[i] for i in model], np.int64))
    if positions:
        assert int(nested.size) == len(positions)


def test_owner_identity_and_merged_view_cache():
    rings = [box(0), box(20)]
    like = CppLayer.adopt(_source(rings))
    handle = _rows(rings)
    owner = like._cpp_view_owner(handle)
    assert owner._kept_as_view and owner._cpp_view_owner(handle) is owner
    assert like._cpp_view_owner(handle) is owner
    base = like._cpp_owner_id(handle)
    assert base == (owner._lay_id, None) and owner._layout.store.is_reserved(base[0])
    view = MergedView.over(like, handle)
    like._mview = view
    delegated = like._cpp_view_owner(handle)
    assert delegated is view._cpp_view_owner(handle)
    other = like._cpp_view_owner(_rows([]))
    assert other is not delegated and like._mview is view


def test_edge_reference_reuses_registered_owner_and_merge_flag():
    polygon = _source([box(0), box(30)])
    edge = Layer.from_edge_array(polygon, _ring_edges(polygon))
    adopted = CppLayer.adopt(edge)
    mark_edges_merged(adopted)
    rows = adopted._cpp_edges()
    assert adopted._cpp_edges() is rows
    ring_edges = [(*p, *q) for ring in (box(0), box(30)) for p, q in zip(ring, ring[1:] + ring[:1])]
    expected = np.asarray(ring_edges, dtype=np.int64)
    np.testing.assert_array_equal(rows.rows(), expected)
    selected = np.array([1, 6], np.int64)
    ref = adopted._cpp_reference("select", rows, selected, rows.select(selected), merged=None)
    assert ref._ref_base_id == edge._lay_id and ref._edge_owner_id == edge._edge_owner_id
    assert edges_known_merged(ref)
    np.testing.assert_array_equal(ref.index_ref, selected)
    np.testing.assert_array_equal(ref._cpp_edges().rows(), expected[selected])


def test_reference_first_refusal_and_failed_publication():
    class Bad:
        def __array__(self, *args, **kwargs):
            raise ValueError("unreadable row positions")

    whole = _rows([box(0), box(10)])
    layer = CppLayer.born("polygon", Layer("polygon", 1, 0), whole)
    with pytest.raises(NotImplementedError) as error:
        layer._cpp_reference("select", whole, Bad(), None)
    assert str(error.value) == "select: a layer without a layout has no registry"
    layer = CppLayer.born("polygon", _source([]), whole)
    single = whole.select(np.array([1], dtype=np.int64))
    ref = layer._cpp_reference("select", whole, [1], single)
    before = route_counts()["cpp"]["select"]
    with pytest.raises(IndexError) as error:
        ref._cpp_reference("select", single, [1], None)
    assert str(error.value) == "column row outside bounds"
    assert route_counts()["cpp"]["select"] == before
    edge = CppLayer.adopt(Layer("edge", 1, 0))
    with pytest.raises(NotImplementedError) as error:
        edge._cpp_owner_id(None)
    assert str(error.value) == "an unregistered edge layer has no rows to reference"


def test_public_boolean_reads_a_pending_operand():
    like = _source([])
    a = CppLayer.born("polygon", like, _rows([box(0), box(0)]), merged=False)
    b = CppLayer.born("polygon", like, _rows([box(3)]))
    result = a & b
    expected = {(x, y) for x in range(5) for y in range(5)} & {(x, y) for x in range(3, 8) for y in range(5)}
    assert result.size == 1 and result._cpp_region().exact_area() == len(expected)
    assert result._cpp_region().bbox() == (3, 0, 5, 5)


def test_ring_cache_releases_export_headers():
    import weakref

    layer = CppLayer.born("polygon", _source([]), _rows([box(0)]))
    x, y, sizes = layer._cpp_stream()
    x[0] = 13
    refs = [weakref.ref(col) for col in (x, y, sizes)]
    del x, y, sizes
    assert all(ref() is None for ref in refs)
    assert layer._cpp_stream()[0][0] == 13


def test_edge_source_refusals_in_column_order():
    polygon = _source([box(0)])
    edge = Layer.from_edge_array(polygon, _ring_edges(polygon))
    edge.edge_array.x1 = np.array([1.5])
    edge.edge_array.y1 = np.array([1 << 63], dtype=np.uint64)
    adopted = CppLayer.adopt(edge)
    with pytest.raises(NotImplementedError) as error:
        adopted._cpp_edges()
    assert str(error.value) == "coordinates must hold integers" and type(error.value.__cause__) is TypeError
    assert adopted._handle is None
