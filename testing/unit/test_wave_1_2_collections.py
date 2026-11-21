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
"""Split contracts, property expansion and polygon/edge marker conventions."""

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci._cppcmds import CppCommandsMixin
from hiercorpus import FAMILIES, write
from hiercorpus.commands import COMMANDS, run
from hiercorpus.compare import assert_equal, kl_snapshot, snapshot
from hiercorpus.oracle import Oracle
from hiercorpus.runtime import corpus_runtime as corpus_runtime

pytestmark = [pytest.mark.host]
__all__ = ["corpus_runtime"]
FAMILIES_SMALL = tuple(f for f in FAMILIES if f != "extremes")


def _refuse(*args, **kwargs):
    """Target calls must stay in their compiled route."""
    raise AssertionError("preserved command body reached")


def _command(name):
    """Read one bounded corpus command."""
    return next(c for c in COMMANDS if c.name == name)


@pytest.mark.parametrize("family", FAMILIES_SMALL)
@pytest.mark.parametrize("name", ["split_interacting", "split_outside", "split_overlapping"])
def test_split_contract_matches_eager_and_deep_reference(tmp_path, monkeypatch, family, name):
    """The C++ route answers the native result kind on arrays and transformed cells."""
    hier, flat = write(tmp_path, family)
    command = _command(name)
    eager = run(command, davinci.Layout(str(hier), top_cell="TOP"), tmp_path)
    expected = snapshot(eager, properties=False)
    assert_equal(expected, snapshot(run(command, davinci.Layout(str(flat), top_cell="TOP"), tmp_path), properties=False))
    oracle = Oracle(hier)
    assert_equal(expected, kl_snapshot(oracle.run(command)))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = sum(cpproute.route_counts()["cpp"].values())
    result = run(command, davinci.Layout(str(hier), top_cell="TOP"), tmp_path)
    expected_kind = _kernel.port_p2_split_contract(name, "polygon")[2]
    assert all(part.lay_type == expected_kind for part in result)
    assert_equal(snapshot(result, properties=False), expected)
    assert sum(cpproute.route_counts()["cpp"].values()) > before


@pytest.mark.parametrize("family", ["arrays", "mixed", "rows", "twins"])
@pytest.mark.parametrize("name", ["merge_props", "merged_props"])
def test_property_merge_projects_every_source_row(tmp_path, monkeypatch, family, name):
    """Repeated and overlapping images retain numeric and string properties."""
    paths = write(tmp_path, family)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    answers = []
    before = cpproute.route_counts()["cpp"].get("merged_props", 0)
    for path in paths:
        source = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
        annotated = source.evaluate("put('tag', 7); put('label', 'metal')")
        answer = getattr(annotated, name)()
        assert set(answer._props.column("tag")) == {7.0}
        assert set(answer._props.column("label")) == {"metal"}
        answers.append(snapshot(answer, merged=True))
        oracle = Oracle(path)
        expected = kl_snapshot(oracle.region(1).merged(), merged=True)
        assert_equal(snapshot(answer, properties=False, merged=True), expected)
    assert_equal(*answers)
    assert cpproute.route_counts()["cpp"].get("merged_props", 0) >= before + 2


@pytest.mark.parametrize("family", FAMILIES_SMALL)
@pytest.mark.parametrize("name", ["inside_part", "outside_part", "inside_outside_part", "intersections"])
@pytest.mark.parametrize("deep", [False, True])
def test_parts_match_flat_region_marker_contract(tmp_path, monkeypatch, family, name, deep):
    """Portions keep covered cut boundaries; intersections omit redundant points."""
    hier, flat = write(tmp_path, family)
    command = _command(name)
    layout = db.Layout()
    layout.read(str(flat))
    a = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0))).edges()
    b = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(8, 0)))
    if name == "intersections":
        b = b.edges()
    expected = kl_snapshot(getattr(a, name)(b))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = sum(cpproute.route_counts()["cpp"].values())
    answer = run(command, davinci.Layout(str(hier if deep else flat), top_cell="TOP"), tmp_path)
    assert_equal(snapshot(answer, properties=False), expected)
    assert sum(cpproute.route_counts()["cpp"].values()) > before


@pytest.mark.parametrize("width", ["int32", "int64"])
@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
def test_native_clip_uses_original_cut_boundaries(width, operation):
    """Overlapping cutters split interior portions without toggling their material."""
    points = np.array([[3, -2], [3, 12], [7, 12], [7, -2],
                       [6, -2], [6, 12], [12, 12], [12, -2]], dtype=width)
    region = _kernel.Region.from_rings(1 << 16, points[:, 0].copy(), points[:, 1].copy(),
                                       np.array([4, 4], dtype=np.int64), merge=False)
    edges = _kernel.Edges.from_rows(1 << 16, np.array([[0, 0, 15, 0]], dtype=np.int32))
    result = np.asarray(_kernel.port_p2_clip(edges, region, operation).rows())
    cutters = db.Region([db.Box(3, -2, 7, 12), db.Box(6, -2, 12, 12)])
    expected = getattr(db.Edges([db.Edge(0, 0, 15, 0)]), operation)(cutters)
    assert sorted(map(tuple, result.tolist())) == kl_snapshot(expected)[1]


@pytest.mark.parametrize("name", ["touched", "lobe_a-b", "two_rings_b-a"])
@pytest.mark.parametrize("orientation", range(8))
@pytest.mark.parametrize("deep", [False, True])
def test_crossing_pixels_keep_the_operand_history(tmp_path, monkeypatch, name, orientation, deep):
    """Original crossings survive flat and nested mirrored boolean operands."""
    from test_cpproute_regressions import _TOUCHED_A, _TOUCHED_B, _INTRUDED

    a, b, operation = _TOUCHED_A, _TOUCHED_B, "and_"
    if name in _INTRUDED:
        a, b = _INTRUDED[name][:2]
        operation = "not_"
    if name == "two_rings_b-a":
        a, b = b, a
    import _gdsgen as g

    transform = db.Trans(orientation % 4, orientation >= 4, 1000, 2000)
    elements = b""
    for number, rings in ((1, a), (8, b)):
        for ring in rings:
            if not deep:
                ring = [(p.x, p.y) for p in (transform * db.Point(*v) for v in ring)]
            elements += g.boundary(number, 0, ring)
    if deep:
        cells = g.structure("LEAF", elements)
        cells += g.structure("MID", g.sref("LEAF", 0, 0))
        cells += g.structure("UPPER", g.sref("MID", 0, 0))
        cells += g.structure("TOP", g.sref("UPPER", 1000, 2000,
                                           reflect=orientation >= 4, angle=(orientation % 4) * 90))
    else:
        cells = g.structure("TOP", elements)
    path = tmp_path / "crossing.gds"
    path.write_bytes(g.library(cells))
    oracle = Oracle(path)
    expected = kl_snapshot(getattr(oracle.region(1), operation)(oracle.region(8)), merged=True)
    native = davinci.Layout(str(path), top_cell="TOP")
    first, second = native.read_layer(1, 0), native.read_layer(8, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = cpproute.route_counts()["cpp"].get(operation, 0)
    answer = getattr(first, operation)(second)
    assert_equal(snapshot(answer, properties=False, merged=True), expected)
    assert cpproute.route_counts()["cpp"].get(operation, 0) > before


@pytest.mark.parametrize("width", ["int32", "int64"])
@pytest.mark.parametrize("operation", ["and", "not", "or", "xor"])
def test_original_boolean_fills_each_source_polygon(width, operation):
    """An opposite-winding lobe cannot cancel another polygon covering it."""
    rings = [[(0, 0), (100, 100), (0, 100), (50, 0)],
             [(0, 0), (0, 50), (100, 50), (100, 0)]]
    points = np.asarray([p for ring in rings for p in ring], dtype=width)
    source = _kernel.Region.from_rings(1 << 16, points[:, 0].copy(), points[:, 1].copy(),
                                       np.array([4, 4], dtype=np.int64), merge=False)
    box = np.array([[-100, -100], [-100, 200], [200, 200], [200, -100]], dtype=width)
    partner = _kernel.Region.from_rings(1 << 16, box[:, 0].copy(), box[:, 1].copy(),
                                        np.array([4], dtype=np.int64), merge=False)
    pieces, merged = _kernel.port_p2_original_boolean(source, partner, operation)
    x, y, sizes = (pieces if merged is None else merged).rings()
    polygons, at = [], 0
    for size in sizes:
        polygons.append(db.Polygon([db.Point(int(x[i]), int(y[i])) for i in range(at, at + int(size))]))
        at += int(size)
    actual = db.Region(polygons).merged()
    a = db.Region([db.Polygon([db.Point(*p) for p in ring]) for ring in rings])
    b = db.Region(db.Box(-100, -100, 200, 200))
    expected = getattr(a, {"and": "and_", "not": "not_", "or": "or_", "xor": "xor"}[operation])(b)
    assert (actual ^ expected).is_empty()


@pytest.mark.parametrize("deep", [False, True])
def test_manhattan_boolean_keeps_merged_boundary_vertices(tmp_path, monkeypatch, deep):
    """Integral crossings retain the reference's exact boundary vertices."""
    from test_port_p7_cover import _deep
    from test_cpphier_cover import _ours

    path = tmp_path / "touching.gds"
    _deep(path, not deep)
    reference = db.Layout()
    reference.read(str(path))
    top = reference.top_cell()
    a = db.Region(top.begin_shapes_rec(reference.layer(1, 0)))
    b = db.Region(top.begin_shapes_rec(reference.layer(2, 0)))
    expected = sorted(tuple(sorted((p.x, p.y) for p in poly.each_point_hull())) for poly in (a & b).each())
    layout = davinci.Layout(str(path))
    first, second = layout.read_layer(1, 0), layout.read_layer(2, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = cpproute.route_counts()["cpp"].get("__and__", 0)
    assert _ours(first & second) == expected
    assert cpproute.route_counts()["cpp"].get("__and__", 0) > before
