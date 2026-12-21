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
"""Deferred route joins, reserved owners and owner layers against the reference bodies."""
import numpy as np
import pytest

from davinci import _kernel, cpproute as route
from davinci.layer import _kept_view
from davinci.settings import settings
from test_cmd_edges import _source
from test_py2cpp_full_py030 import box
from test_py2cpp_full_py033 import region

pytestmark = pytest.mark.host
FORGOTTEN = "a join's operand was forgotten before its rows were read"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


class Operand:
    """A stand-in operand: validity and the rows it hands out, with a call log."""

    def __init__(self, rows, log=None, valid=True, error=None):
        self.rows, self.log, self._valid, self.error = rows, log, valid, error

    def _cpp_rows_region(self):
        if self.log is not None:
            self.log.append(self)
        if self.error is not None:
            raise self.error
        return self.rows


def reference(operands):
    """The preserved body: admit in order, join left to right."""
    rows = None
    for operand in operands:
        if not object.__getattribute__(operand, "_valid"):
            raise RuntimeError(FORGOTTEN)
        mine = operand._cpp_rows_region()
        rows = mine if rows is None else rows.boolean(mine, "join")
    return rows


def rings_of(rows):
    return tuple(np.asarray(route._host(col)).copy() for col in rows.rings())


def same_rows(got, want):
    if want is None:
        assert got is None
        return
    for a, b in zip(rings_of(got), rings_of(want), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


SHAPES = [box(0), box(30), box(60, 5), box(90, 90, 7)]


@pytest.mark.parametrize("groups", [
    [], [[box(0)]], [[]], [[], []], [[box(0)], [box(30)]], [[], [box(0)]], [[box(0)], []],
    [[box(0)], [], [box(30)], []], [[], [], [box(8)], [box(0), box(30)]],
    [SHAPES, SHAPES], [[box(-(1 << 31))], [box((1 << 31) - 6)], [box(4)]],
])
def test_concatenation_matches_the_left_to_right_join(groups):
    operands = tuple(Operand(region(group)) for group in groups)
    got = _kernel._operand_concatenated(operands)
    want = reference(operands)
    same_rows(got, want)
    if len(operands) == 1:
        assert got is operands[0].rows
    assert route._concatenated_rows(operands) is not None or not operands


def test_a_repeated_operand_joins_with_itself():
    shared = Operand(region([box(0), box(30)]))
    operands = (shared, Operand(region([box(60)])), shared, shared)
    same_rows(_kernel._operand_concatenated(operands), reference(operands))


def test_concatenation_error_order():
    log = []
    bad = ValueError("rows refused")
    first = Operand(region([box(0)]), log)
    gone = Operand(region([box(30)]), log, valid=False)
    later = Operand(region([box(60)]), log)
    for fn in (reference, _kernel._operand_concatenated):
        del log[:]
        with pytest.raises(RuntimeError) as got:
            fn((first, gone, later))
        assert str(got.value) == FORGOTTEN and log == [first]
        del log[:]
        with pytest.raises(RuntimeError) as got:
            fn((gone, Operand(None, log, error=bad)))
        assert str(got.value) == FORGOTTEN and log == []
        del log[:]
        with pytest.raises(ValueError) as got:
            fn((Operand(None, log, error=bad), gone))
        assert got.value is bad and len(log) == 1


def test_joined_layer_lifecycle():
    a = route.CppLayer.adopt(_source([box(0)]))
    b = route.CppLayer.adopt(_source([box(30)]))
    join = route.JoinedRows.over(a, (a, b), False)
    assert join._cpp_hollow() and not join.rows_built() and join.pending_operands() == (a, b)
    got = join._handle
    same_rows(got, reference((a, b)))
    assert join._handle is got and join.rows_built() and join.pending_operands() is None
    assert join.forget() and not _kept_view(a)
    assert join._handle is None and join._joperands is None and join._jholds == ()
    assert not join.rows_built()

    unread = route.JoinedRows.over(a, (a, b), False)
    assert _kept_view(a) and unread.forget() is True
    assert unread._joperands is None and unread._handle is None and unread.pending_operands() is None

    stale = route.JoinedRows.over(a, (a, b), False)
    object.__setattr__(b, "_valid", False)
    with pytest.raises(RuntimeError) as err:
        stale._handle
    assert str(err.value) == FORGOTTEN and not stale.rows_built()


def test_invalidation_releases_every_hold_once_in_order():
    order = []
    a = route.CppLayer.adopt(_source([box(0)]))
    layer = route.JoinedRows.over(a, (a,), False)
    layer._jholds = (lambda: order.append(1), lambda: order.append(2))
    layer._invalidate()
    assert order == [1, 2] and layer._joperands is None and layer._jholds == ()
    assert layer._handle is None


def test_reserved_polygon_owner_builds_on_first_resolve(monkeypatch):
    owner = route.CppLayer.born("polygon", _source([]), region(SHAPES))
    store = owner._layout.store
    seen = []
    real = route._register_rows
    monkeypatch.setattr(route, "_register_rows", lambda *a: seen.append(a) or real(*a))
    number = route.reserve_owner(owner)
    assert route.reserve_owner(owner) == number == owner._lay_id
    assert store.is_reserved(number) and seen == []
    record = store.base(number)
    assert len(seen) == 1 and seen[0][0] == "polygon" and seen[0][4] == number
    assert not store.is_reserved(number)
    x, y, counts = (np.asarray(c) for c in rings_of(owner._handle))
    np.testing.assert_array_equal(np.asarray(record.x), x)
    np.testing.assert_array_equal(np.asarray(record.y), y)
    full = route._from_record(owner, record)
    assert full._lay_id == number and full._layer == owner._layer
    np.testing.assert_array_equal(np.asarray(full.sizes), counts)


def test_reserved_edge_owner_is_described_and_registered_lazily():
    rows = np.array([[0, 0, 5, 0], [5, 0, 5, 5], [1, 2, 3, 4]], dtype=np.int64)
    handle = _kernel.Edges.from_rows(1, rows)
    owner = route.CppLayer.born("edge", _source([]), handle)
    store = owner._layout.store
    number = route.reserve_owner(owner)
    assert store.is_reserved(number)
    record = store.base(number, build=True)
    assert record.lay_type == "edge" and not store.is_reserved(number)
    full = route._from_record(owner, record)
    assert full._edge_owner_id == number and full._lay_id == number
    for i, name in enumerate(("x1", "y1", "x2", "y2")):
        np.testing.assert_array_equal(getattr(full.edge_array, name), rows[:, i])


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_owner_columns_follow_the_run_width(width):
    rows = np.arange(40, dtype=np.int64).reshape(5, 8)[:, ::2]
    layer = route._owner_over("edge", 3, 1, width, None, rows)
    for i, name in enumerate(("x1", "y1", "x2", "y2")):
        col = getattr(layer.edge_array, name)
        assert col.dtype == np.dtype(width)
        np.testing.assert_array_equal(col, rows[:, i])
    x = np.array([0, 0, 5, 5, 9, 9, 12], dtype=np.int64)
    y = np.array([0, 5, 5, 0, 1, 2, 3], dtype=np.int64)
    sizes = np.array([4, 3], dtype=np.int64)
    poly = route._owner_over("polygon", 3, 1, width, None, (x, y, sizes))
    assert poly.x.dtype == np.dtype(width) and poly.sizes.dtype == np.int64
    np.testing.assert_array_equal(poly.x, x)
    np.testing.assert_array_equal(poly.sizes, sizes)


def test_owner_columns_refuse_a_wide_coordinate():
    wide = np.array([[0, 0, 2**31, 0]], dtype=np.int64)
    with pytest.raises(OverflowError, match="does not fit"):
        route._owner_over("edge", 1, 0, np.int32, None, wide)
    x = np.array([0, 2**31, 5], dtype=np.int64)
    with pytest.raises(OverflowError, match="does not fit"):
        route._owner_over("polygon", 1, 0, np.int32, None, (x, x, np.array([3], dtype=np.int64)))
    assert route._owner_over("edge", 1, 0, np.int64, None, wide).edge_array is not None
