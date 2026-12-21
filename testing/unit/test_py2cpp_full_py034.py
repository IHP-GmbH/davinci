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
"""Reach selection, deferred join admission, counters and slot transfer."""
from collections import Counter

import numpy as np
import pytest

from davinci import _cppcmds as cmds, cpproute as route
from davinci.layer import Layer
from davinci.settings import settings
from test_cmd_edges import _source
from test_py2cpp_full_py030 import box, columns, same_columns
from test_py2cpp_full_py033 import region

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def bounds(ring):
    x, y = zip(*ring)
    return min(x), min(y), max(x), max(y)


def reached_model(shapes, partner, share):
    boxes = list(map(bounds, shapes))
    hits = [r for r in boxes if any(r[0] <= b[2] and b[0] <= r[2] and r[1] <= b[3] and b[1] <= r[3]
                                    for b in map(bounds, partner))]
    # These boxes are disjoint or exact duplicates, so union removes duplicate boxes.
    return sorted(set(boxes if len(hits) > len(boxes) // share else hits))


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("shapes,partner", [
    ([], []), ([box(2)], []), ([box(9)], [box(9)]),
    ([box(-2**31), box(-2**31), box(20), box(50)], [box(-2**31 + 5)]),
    ([box(0), box(0), box(30)], [box(1)]),
])
def test_reached_part_against_closed_boxes(monkeypatch, width, shapes, partner):
    monkeypatch.setattr(cmds, "_SPLIT_REACHED_SHARE", 2)
    layer = route.CppLayer.adopt(_source(shapes, width))
    got = layer._cpp_reached_part(layer, region(partner))
    expected = reached_model(shapes, partner, 2)
    x, y, sizes = got.hull_and_hole_rings()
    parts = np.split(np.column_stack((x, y)), np.cumsum(sizes)[:-1]) if sizes.size else []
    assert sorted(bounds(ring) for ring in parts) == expected
    assert got.exact_area() == sum((c - a) * (d - b) for a, b, c, d in expected)
    assert layer._handle is None


@pytest.mark.parametrize("deferred", [False, True])
def test_join_concatenates_read_handles_in_order(monkeypatch, deferred):
    monkeypatch.setattr(route, "_DEFER_JOIN", [deferred])
    shapes = [box(30), box(-2), box(30)]
    left = route.CppLayer.adopt(_source(shapes[:2]))
    right = route.CppLayer.adopt(_source(shapes[2:]))
    expected = columns(shapes, np.int64)
    before = route.route_counts()
    result = cmds._route_join(left, right)
    assert isinstance(result, route.JoinedRows) is deferred
    if deferred:
        assert cmds._pending_rows(result) == (left, right) and not result.rows_built()
    assert route.route_counts()["cpp"].get("join", 0) == before["cpp"].get("join", 0) + 1
    same_columns(result._cpp_rings(), expected)
    assert cmds._pending_rows(result) is None
    assert result._cpp_region().exact_area() == len({tuple(r) for r in shapes}) * 25


def test_pending_errors_are_ordered_and_both_operands_are_checked(monkeypatch):
    left = route.CppLayer.born("polygon", _source([]), region([]))
    right = route.CppLayer.adopt(_source([box(0)]))
    monkeypatch.setattr(route, "_DEFER_JOIN", [True])

    def refuse(source):
        raise ValueError("right carrier")

    monkeypatch.setattr(cmds, "_checked_carrier", refuse)
    with pytest.raises(ValueError) as got:
        cmds._route_join(left, right)
    assert str(got.value) == "right carrier"
    right._source._raw = True
    assert cmds._pending_rows(right) is None
    right._valid = False
    right._source = object()
    assert cmds._pending_rows(right) is None


@pytest.mark.parametrize("args,kwargs", [((10,), {}), ((), {}), ((2, 3), {}), ((1,), {"unknown": 4})])
def test_route_adapter_signature_and_fallback_counts(args, kwargs):
    name = "test_route_call"

    class Receiver:
        def _cpp_fallback(self, command, *values, **options):
            route._FALLEN.record(command)
            raise TypeError("refused " + command)

    def body(self, value):
        return value * 2

    receiver = Receiver()
    call = cmds._spoken_as_routed(name, body)
    before = route.route_counts()
    expected = Counter(before["fallback"])
    if kwargs or len(args) != 1:
        expected[name] += 1
        with pytest.raises(TypeError) as got:
            call(receiver, *args, **kwargs)
        assert str(got.value) == "refused " + name
    else:
        assert call(receiver, *args, **kwargs) == args[0] * 2
    assert route.route_counts() == {"cpp": before["cpp"], "fallback": dict(expected)}
    # Drop the test command like an ordinary temporary counter entry.
    if name not in before["fallback"]:
        route._FALLEN.pop(name, None)


def test_slot_transfer_host_alias_and_width_error_order():
    source = _source([box(4), box(4)])
    adopted = route.CppLayer.adopt(source)
    assert adopted._source is source and adopted._layout is source._layout
    assert source.x is adopted.x
    source.x[0] += 1
    assert adopted.x[0] == 5 and route._host(adopted.x) is adopted.x
    payload = np.array([[1, -2], [9, -7]], dtype=np.int64)[:, ::-1]
    assert route._answer_width(source._layout, payload) is np.int32
    with pytest.raises(OverflowError) as got:
        route._answer_width(source._layout, np.array([2**31]), np.array([1j]))
    assert str(got.value) == "the route's answer has a coordinate that does not fit the run's int32 width"
    with pytest.raises(TypeError) as got:
        route._answer_width(source._layout, np.array([1j]), np.array([2**31]))
    assert str(got.value) == "expected a one-dimensional numeric column"


def test_pending_admission_refuses_foreign_layers_before_carrier(monkeypatch):
    monkeypatch.setattr(cmds, "_checked_carrier", lambda layer: pytest.fail("unexpected carrier read"))
    assert cmds._pending_rows(Layer("polygon", 1, 0)) is None
    layer = route.CppLayer.adopt(_source([]))
    layer._source._raw = True
    assert cmds._pending_rows(layer) is None


def test_flat_gds_join_through_layer_api(tmp_path, monkeypatch):
    import _gdsgen as gds
    from davinci import Layout

    shapes = [box(30), box(-7), box(30)]
    cell = b"".join(gds.boundary(1 if i < 2 else 2, 0, ring) for i, ring in enumerate(shapes))
    path = tmp_path / "leaves.gds"
    path.write_bytes(gds.library(gds.structure("TOP", cell)))
    monkeypatch.setattr(route, "_DEFER_JOIN", [True])
    layout = Layout(str(path))
    left, right = layout.read_layer(1, 0), layout.read_layer(2, 0)
    joined = left.join(right)
    assert isinstance(joined, route.JoinedRows) and not joined.rows_built()
    assert joined.pending_operands() == (left, right)
    x, y, sizes = joined._cpp_rings()
    parts = np.split(np.column_stack((x, y)), sizes.cumsum()[:-1])
    assert [bounds(ring) for ring in parts] == list(map(bounds, shapes))
    assert joined.rows_built() and joined._cpp_region().exact_area() == 50


def test_reach_on_native_placement_columns(tmp_path, monkeypatch):
    from test_py2cpp_full_py030 import placed

    source = placed(tmp_path)
    drawing = route.CppLayer.adopt(source)
    monkeypatch.setattr(cmds, "_SPLIT_REACHED_SHARE", 2)
    shapes = [box(0), box(100)]
    for partner in ([box(1)], shapes):
        got = drawing._cpp_reached_part(drawing, region(partner))
        expected = reached_model(shapes, partner, 2)
        assert got.count() == len(expected) and got.exact_area() == 25 * len(expected)
        assert got.bbox() == (expected[0][0], 0, expected[-1][2], 5)
