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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Stored-row forms: exact markers and measurements against the preserved bodies.

The bodies' answers are frozen in ``data/frozen/test_cpproute_stored_payloads.json``
(see ``_frozen``): markers, measurements, row identity and the stored base,
the last as whether the answer refers to its subject's base.
"""

import copy

import numpy as np
import pytest

import _frozen
import _gdsgen
import davinci
from davinci import _kernel
from davinci.arrays import EdgeArray
from davinci.cpproute import _host, route_counts
from davinci.layer import Layer
from davinci.props import Props

pytestmark = pytest.mark.host

FROZEN = _frozen.Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer.

    When the answers were recorded, each stored snapshot was also checked
    against the same snapshot of the body's answer, once.
    """
    got, want = FROZEN.expect(request, got)
    return got == want


def _base(layer):
    """The registered layer a stored selection of ``layer`` refers to."""
    return layer._ref_base_id if layer.is_ref else layer._require_registered()


def _props(layer):
    """Every property column of a layer, by name, as exact text (NaN included)."""
    if layer._props is None:
        return {}
    return {name: [repr(v) for v in np.asarray(layer._props.column(name)).tolist()]
            for name in layer._props.names()}


@pytest.fixture
def source(tmp_path):
    """A small file, encoded here without running an external layout tool."""
    body = b"".join(_gdsgen.boundary(1, 0, ring) for ring in (
        [(0, 0), (0, 1000), (1000, 1000), (1000, 0)],
        [(500, 0), (500, 1000), (1500, 1000), (1500, 0)],
        [(1800, 0), (1800, 1000), (2800, 1000), (2800, 0)]))
    path = tmp_path / "rows.gds"
    path.write_bytes(_gdsgen.library(_gdsgen.structure("TOP", body)))
    return davinci.Layout(str(path)).read_layer(1, 0)


def _polygons(layer):
    """Canonical rings, preserving each marker and repeated markers."""
    x, y, sizes = (_host(col) for col in layer.row_vertices()[:3])
    result, start = [], 0
    for size in sizes:  # loop-ok: test oracle
        ring = tuple(zip(x[start:start + size].tolist(), y[start:start + size].tolist()))
        rotations = [r[i:] + r[:i] for r in (ring, ring[::-1]) for i in range(len(r))]
        result.append(min(rotations))
        start += size
    return sorted(result)


def _pairs(layer):
    """Each directed pair and its symmetric flag, with multiplicity."""
    array = layer.edge_pair_array
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    cols = [_host(getattr(array, name)).tolist() for name in names]
    sym = np.zeros(array.size, bool) if array.symmetric is None else _host(array.symmetric)
    return sorted(tuple(row) for row in zip(*cols, sym.tolist()))


def _native(operation, command):
    """Evaluate on the route and assert no fallback."""
    before = route_counts()
    answer = operation()
    after = route_counts()
    assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
    assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    return answer


def test_row_vertices_keep_native_host_storage(source):
    """Public row columns stay native-backed."""
    got = source.row_vertices()
    assert all(isinstance(column, np.ndarray) and not column.flags.owndata for column in got)
    assert got[0].dtype == got[1].dtype == np.dtype(np.int32)
    assert got[2].dtype == got[3].dtype == np.dtype(np.int64)
    assert got[0].size == 12
    assert got[2].size == 3


@pytest.mark.parametrize("rows", [[], [0, 2], [0, 1, 2]])
@pytest.mark.parametrize("properties", [False, True])
def test_raw_polygon_select_keeps_stored_markers_and_properties(request, source, rows, properties):
    subject = source.raw()
    if properties:
        subject._props = Props(subject.size)
        subject._props.put("density_num2", np.arange(subject.size) + 1)
    rows = np.array(rows, dtype=np.int64)

    def snapshot(layer):
        answer = {"polygons": _polygons(layer), "clean": layer._clean, "raw": layer.is_raw(),
                  "subject_base": layer._ref_base_id == _base(subject),
                  "index_ref": _host(layer._index_ref).tolist()}
        if properties:
            answer["density_num2"] = _props(layer)["density_num2"]
        if rows.size:
            answer["again"] = _polygons(layer.select(np.array([0], np.int64)))
        return answer

    actual = _native(lambda: subject.select(rows), "select")
    if properties:
        assert isinstance(actual._props, _kernel.NumericProps)
    if rows.size:
        _native(lambda: actual.select(np.array([0], np.int64)), "select")
    got = snapshot(actual)
    assert got["subject_base"]
    assert _matches(request, got)


@pytest.mark.parametrize("raw_left,raw_right", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("carrying", [(True, True), (True, False), (False, True), (False, False)])
def test_polygon_join_keeps_measurements_missing_values_and_left_raw(request, source, raw_left, raw_right, carrying):
    left = source.raw() if raw_left else source
    right = source.raw() if raw_right else source
    # Distinct views, so each side can carry a different measurement name.
    left, right = copy.copy(left), copy.copy(right)
    for operand, enabled, name in zip((left, right), carrying, ("density_num2", "density_den2")):
        if enabled:
            operand._props = Props(operand.size)
            operand._props.put(name, np.arange(operand.size) + 2)

    def snapshot(layer):
        return {"polygons": _polygons(layer), "raw": layer.is_raw(), "props": _props(layer)}

    actual = _native(lambda: left.join(right), "join")
    assert _matches(request, snapshot(actual))
    if any(carrying):
        assert isinstance(actual._props, _kernel.NumericProps)


@pytest.mark.parametrize("empty", [False, True])
def test_edge_pair_join_keeps_pair_order_and_mixed_symmetry(request, source, empty):
    left = source.space(0.5)
    right = source.separation(source.moved(3.0, 0), 0.5)
    assert left.size > 0 and right.size > 0
    if empty:
        right = right.with_length(0)

    def snapshot(layer):
        return {"pairs": _pairs(layer), "joined_again": _pairs(layer.join(left))}

    actual = _native(lambda: left.join(right), "join")
    pairs = _pairs(actual)
    assert _matches(request, snapshot(actual))
    assert isinstance(actual.edge_pair_array, _kernel.PairRows)
    assert _pairs(Layer.from_edge_pairs(source, actual.edge_pair_array)) == pairs
    _native(lambda: actual.join(left), "join")
    left.forget()
    right.forget()
    assert _pairs(actual) == pairs


@pytest.mark.parametrize("family", ["ortho", "diagonal", "diagonal_only", 0, 45, 90])
@pytest.mark.parametrize("negate", [False, True])
def test_edge_angle_family_matches_body_including_degenerate_rows(request, source, family, negate):
    rows = np.array([(0, 0, 100, 0), (0, 0, 0, 100), (0, 0, 100, 100),
                     (0, 0, 100, -100), (0, 0, 100, 30), (7, 7, 7, 7)], dtype=np.int32)
    edges = Layer.from_edge_array(source, EdgeArray(np.arange(6), *rows.T))
    name = "without_angle" if negate else "with_angle"

    def snapshot(layer):
        return {col: _host(getattr(layer.edge_array, col)).tolist() for col in ("x1", "y1", "x2", "y2")}

    actual = _native(lambda: getattr(edges, name)(family), name)
    assert _matches(request, snapshot(actual))


def test_numeric_payload_algebra_matches_existing_store():
    props = Props(4)
    props.put("value", np.array([1, np.nan, 7, 2]))
    native = _kernel.NumericProps.from_props(props)
    np.testing.assert_array_equal(native.select([3, 1]).column("value"), props.select([3, 1]).column("value"))
    np.testing.assert_array_equal(native.join_max([0, 0, 1, 1], 2).column("value"),
                                  props.join_max([0, 0, 1, 1], 2).column("value"))
    native.copy().drop("value")
    assert native.names() == ["value"]


def test_empty_read_select_uses_native_empty_region(source):
    empty = source._layout.read_layer(9, 0)
    actual = _native(lambda: empty.select(np.array([], np.int64)), "select")
    # the preserved body's answer was empty as well
    assert _polygons(actual) == []


def _stored(layer, subject):
    """A stored selection's markers, row identity and base."""
    return {"polygons": _polygons(layer), "subject_base": layer._ref_base_id == _base(subject),
            "index_ref": _host(layer._index_ref).tolist()}


@pytest.mark.parametrize("rows", [[], [0, 2], [0, 1, 2]])
def test_flat_read_select_preserves_stored_rows_and_identity(request, source, rows):
    rows = np.array(rows, np.int64)
    actual = _native(lambda: source.select(rows), "select")
    got = _stored(actual, source)
    assert got["subject_base"]
    assert _matches(request, got)


def test_deep_read_select_keeps_frames_without_projecting(request, tmp_path, monkeypatch):
    from davinci._cppcmds import CppCommandsMixin

    leaf = _gdsgen.structure("LEAF", _gdsgen.boundary(
        1, 0, [(0, 0), (0, 1000), (1000, 1000), (1000, 0)]))
    top = _gdsgen.structure("TOP", _gdsgen.sref("LEAF", 10000, 0) + _gdsgen.sref("LEAF", 20000, 0))
    path = tmp_path / "frames.gds"
    path.write_bytes(_gdsgen.library(leaf + top))
    source = davinci.Layout(str(path)).read_layer(1, 0)

    def no_projection(self):
        raise AssertionError("a stored selection must not project its owner")

    monkeypatch.setattr(CppCommandsMixin, "_cpp_rows_region", no_projection)
    actual = _native(lambda: source.select(np.array([0], np.int64)), "select")
    got = _stored(actual, source)
    assert got["subject_base"]
    assert _matches(request, got)


def test_density_raw_clip_and_join_matches_body_item_by_item(request, source):
    def windows(origin):
        return source.with_density(None, 1.0, tile_size=(1.0, 1.0),
                                   tile_step=(0.5, 0.5), tile_count=(4, 2),
                                   tile_origin=origin).raw().inside(source.bbox.to_polygon_set())

    def snapshot(layer):
        return {"polygons": _polygons(layer), "props": _props(layer)}

    before = route_counts()
    actual = windows((0, 0)).join(windows((0.25, 0)))
    after = route_counts()
    assert _matches(request, snapshot(actual))
    for command in ("select", "join"):
        assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
        assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)


def test_native_property_store_retains_mutation_and_string_body_compatibility():
    expected = Props(3)
    expected.put("density_num2", np.array([1, np.nan, 7]))
    actual = _kernel.NumericProps.from_props(expected)
    for store in (expected, actual):
        store.put("label", np.array(["a", None, "z"], dtype=object))
    assert actual.as_dict() == expected.as_dict()
    assert actual.select([2, 1]).as_dict() == expected.select([2, 1]).as_dict()
    assert actual.join_max([0, 0, 0], 1).as_dict() == expected.join_max([0, 0, 0], 1).as_dict()
    assert actual.concat(expected).as_dict() == expected.concat(expected).as_dict()
    assert expected.concat(actual).as_dict() == expected.concat(expected).as_dict()
