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
"""Selection order, row exports and release on the CPU command route."""
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppcmds as cmds, _kernel as kernel
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from davinci.settings import settings
from test_cmd_edges import _source
from test_py2cpp_full_py030 import box, columns

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def region(rings):
    return kernel.Region.from_rings(0, *columns(rings, np.int64), merge=False)


def model_selection(whole, picked):
    remaining = list(enumerate(whole))
    found = []
    for shape in picked:
        match = next(((i, row) for i, row in remaining if row == shape), None)
        if match is None:
            raise NotImplementedError("select: a kept row is not one of the receiver's")
        found.append(match[0])
        remaining.remove(match)
    return np.unique(np.asarray(found, dtype=np.int64))


@pytest.mark.parametrize("positions", [[], [1], [3, 0, 2, 1], [3, 2], [1, 2]])
def test_selection_order_identity_and_counts(positions):
    shapes = [box(-(1 << 31)), box(0), box(0), box((1 << 31) - 6)]
    whole = region(shapes)
    owner = CppLayer.born("polygon", _source([]), whole)
    picked = [shapes[i] for i in positions]
    expected = model_selection(shapes, picked)
    ref = owner._cpp_selection("select", whole, region(picked))
    np.testing.assert_array_equal(ref.index_ref, expected)
    assert ref.index_ref.dtype == np.int64 and ref.size == len(expected)
    np.testing.assert_array_equal(ref.sizes, [len(shapes[i]) for i in expected])
    assert ref.sizes.dtype == np.int64 and ref._rings is None
    assert (ref._handle is whole) == (len(expected) == len(shapes))
    x, y, counts = ref._cpp_rings()
    want = columns([shapes[i] for i in expected], np.int64)
    for actual, column in zip((x, y, counts), want):
        np.testing.assert_array_equal(actual, column)


def test_absent_selection_precedes_registry_and_edge_walk_refuses_reversal():
    shapes = [box(0)]
    whole = region(shapes)
    loose = CppLayer.born("polygon", Layer("polygon", 1, 0), whole)
    with pytest.raises(NotImplementedError) as want:
        model_selection(shapes, [box(50)])
    with pytest.raises(type(want.value)) as got:
        loose._cpp_selection("select", whole, region([box(50)]))
    assert type(got.value) is type(want.value) and str(got.value) == str(want.value)
    assert type(got.value.__cause__) is ValueError
    directed = np.array([[0, 0, 1, 0], [3, 4, 5, 6]], dtype=np.int32)
    edges = kernel.Edges.from_rows(0, directed)
    with pytest.raises(NotImplementedError) as got:
        loose._cpp_selection("select", edges, kernel.Edges.from_rows(0, directed[::-1]))
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("indices", [[], [1], [0, 1, 3]])
def test_reserved_edge_reference_columns(width, indices):
    like = _source([])
    like._layout.coord_width = np.dtype(width).name
    table = np.asarray([[-2**31, 1, 2**31 - 1, -4], [0, 1, 2, 3], [0, 1, 2, 3], [7, 7, 7, 7]], np.int64)
    edges = kernel.Edges.from_rows(1, table)
    owner = CppLayer.born("edge", like, edges)
    expected = np.array(indices, np.int64)
    ref = owner._cpp_reference("select", edges, expected, edges.select(expected))
    arr = ref.edge_array
    assert arr.dtype == width and arr.size == len(indices) and arr.poly_id.dtype == np.int64
    np.testing.assert_array_equal(arr.poly_id, expected)
    np.testing.assert_array_equal(np.column_stack((arr.x1, arr.y1, arr.x2, arr.y2)), table[expected])
    assert like._layout.store.is_reserved(ref._ref_base_id)
    if indices:
        arr.x1[0] = 42
        np.testing.assert_array_equal(ref.edge_array.x1, table[expected, 0])
    assert ref.forget() is False and owner.forget() is True
    with pytest.raises(RuntimeError) as got:
        _ = ref.size
    assert str(got.value) == ("layer 55/0 has been forgotten -- its arrays viewed engine memory that is now released. "
                              "Read it again to get a live layer.")


def test_sizes_count_the_stitched_hole():
    outer, inner = region([box(0, side=30)]), region([box(5, 5)])
    holed = outer.boolean(inner, "not")
    layer = CppLayer.born("polygon", _source([]), holed)
    # Four hull vertices, four hole vertices, two repeated cut endpoints and one hull landing.
    expected = np.array([4 + 4 + 2 + 1], np.int64)
    sizes = layer.sizes
    assert layer.sizes is sizes and sizes.dtype == expected.dtype
    np.testing.assert_array_equal(sizes, expected)
    ref = layer._cpp_selection("select", holed, holed)
    np.testing.assert_array_equal(ref.sizes, expected)
    assert ref._rings is None and ref.size == 1 and ref._handle.exact_area() == 875


@pytest.mark.parametrize("split,op", [(None, "not"), ((5, None), "and"), ((5, False), "and"), ((5, 9), "not")])
def test_split_answer_identity(split, op):
    receiver = SimpleNamespace(_cpp_boolean_by_reach=lambda other, cmd: split,
                               _cpp_answer=lambda name, rows, merged: SimpleNamespace(rows=rows, merged=merged))
    result = cmds.CppCommandsMixin._cpp_answer_split(receiver, "cut", None, op)
    if split is None:
        assert result is None
    else:
        mark = op != "and" or split[1] is False
        assert result.rows == split[0] and result.merged is (False if mark else split[1])
        assert getattr(result, "_split", False) is mark


@pytest.mark.parametrize("total,share,accepted", [(7, 4, False), (8, 4, True), (8, 9, False), (8, 2**70, False)])
def test_small_beside_cutoffs_and_held_partner(monkeypatch, total, share, accepted):
    monkeypatch.setattr(cmds, "_SPLIT_MIN_ROWS", 8)
    monkeypatch.setattr(cmds, "_NEAR_SHARE", share)
    monkeypatch.setattr(cmds, "_NEAR_PARTNER", True)
    other = CppLayer.adopt(_source([box(10 * i) for i in range(total)]))
    handle = region([box(-10), box(-20)])
    small = CppLayer.born("polygon", other, handle)
    expected = total >= 8 and 2 * share <= total
    assert expected is accepted
    assert small._cpp_small_beside(other) is (handle if expected else None)
    other._handle = handle
    assert small._cpp_small_beside(other) is None
    assert other.forget() is None and other._valid


def test_foreign_reference_hook_receives_the_public_index():
    holder = SimpleNamespace(_cpp_reference=lambda name, owner, rows, picked: rows)
    whole = region([box(0)])
    values = cmds.CppCommandsMixin._cpp_selection(holder, "select", whole, whole)
    assert type(values) is np.ndarray and values.dtype == np.int64
    np.testing.assert_array_equal(values, [0])


def test_length_mismatch_resolves_reserved_edges_by_the_reference_index():
    table = np.asarray([[0, 0, 3, 5], [11, 2, 4, 13], [4, 1, 5, 1]], dtype=np.int32)
    whole = kernel.Edges.from_rows(0, table)
    owner = CppLayer.born("edge", _source([]), whole)
    first = np.asarray([0], dtype=np.int64)
    ref = owner._cpp_reference("select", whole, first, whole.select(first))
    index = np.asarray([0, 2], dtype=np.int64)
    ref._index_ref = index
    arr = ref.edge_array
    np.testing.assert_array_equal(arr.poly_id, index)
    np.testing.assert_array_equal(np.column_stack((arr.x1, arr.y1, arr.x2, arr.y2)), table[index])
