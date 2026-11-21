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
"""Cell-frame edge rows keep attribution without reapplying its linear part.

The 1.2.0 bodies' answers on these inputs are frozen in
``data/frozen/test_port_p2_round4.json`` (see ``_frozen``); deep edge
rows are read in the top frame through the report export.
"""

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from _routecheck import pinned_routes
from davinci import cpproute, _kernel
from davinci._cppcmds import CppCommandsMixin
from test_port_p2_native import _signature
from test_port_p2_round2 import _kl_rows_answer, _projected
from test_port_p2_round3 import _edges, _refuse, _apply, _rows_or_refusal
from test_port_p2_round3 import _native_route  # noqa: F401 -- pytest fixture

pytestmark = pytest.mark.host
FROZEN = Frozen(__file__)


def _matches(request, got, route=None):
    """Whether an answer equals the preserved body's frozen answer (one per test, every route)."""
    got, want = FROZEN.expect(request, got, route=route)
    return got == want


def _attributed_edges(tmp_path, angle, mag, mirror, nested, reference=False):
    """Own rows already in a cell frame, with mixed variant attribution."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    from davinci.placement import host_plan

    source = _edges(tmp_path, angle, mag, mirror, nested)
    plan = host_plan(source._layout)
    cell = int(plan["cell_of"][source._edge_variants[0]])
    own = np.flatnonzero((np.asarray(plan["cell_of"]) == cell)
                         & ((np.asarray(plan["ct_angle"]) != 0)
                            | (np.asarray(plan["ct_mag"]) != 1)
                            | np.asarray(plan["ct_mirror"])))
    assert len(own) > 0
    ids = np.array([own[0], source._edge_variants[0], own[0]], dtype=np.int64)
    rows = np.array([[1, 3, 19, 803], [19, 803, 1003, 697],
                     [1003, 697, 817, -21]], dtype=np.int32)
    array = EdgeArray(np.array([0, 0, 0], dtype=np.int64), *rows.T)
    result = Layer("edge", source.layer, source.datatype, edge_array=array,
                   layout=source._layout)
    result._deep_rows = True
    result._edge_variants, result._edge_owner_id = ids, source._edge_owner_id
    result._register(source._layout.store, is_original=False)
    return result.select([0, 2]) if reference else result


@pytest.mark.parametrize("angle,mag,mirror", [(90, 1, False), (180, 1, True),
                                              (0, 1, True), (270, 1, False),
                                              (17, 1.2, True), (45, 0.7, False),
                                              (0, 2, True), (135, 0.5, False)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("command", ["join", "__add__", "merged", "in_", "not_in",
                                     "in_and_out", "intersections", "andnot",
                                     "and_", "or_", "not_", "xor"])
def test_attributed_edges_match_projected_body(
        request, tmp_path, monkeypatch, angle, mag, mirror, nested, reference, command):
    """Attribution names the containing cell; endpoints are already transformed."""
    source = _attributed_edges(tmp_path, angle, mag, mirror, nested, reference)
    rows = _projected(source)
    # KLayout's answer for intersections; the preserved bodies' (frozen) otherwise
    expected = _kl_rows_answer(rows, None, command) if command == "intersections" else None
    before = sum(cpproute.route_counts()["cpp"].values())
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    got = _signature(_apply(source, source, command))
    assert got == expected if expected is not None else _matches(request, got)
    assert sum(cpproute.route_counts()["cpp"].values()) > before


@pytest.mark.parametrize("angle,mag,mirror", [(90, 1, True), (17, 1.2, True)])
@pytest.mark.parametrize("command", ["inside_part", "outside_part", "inside_outside_part",
                                     "and_", "not_", "andnot", "split_inside",
                                     "split_outside", "split_interacting", "pull_inside",
                                     "pull_interacting"])
def test_attributed_edges_against_polygons_match_projected_body(
        request, tmp_path, monkeypatch, angle, mag, mirror, command):
    """Mixed edge/polygon forms preserve directed projection and kind errors."""
    source = _attributed_edges(tmp_path, angle, mag, mirror, True, True)
    polygons = davinci.Layout(str(tmp_path / "edges.gds")).read_layer(1, 0)
    before = sum(cpproute.route_counts()["cpp"].values())
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    got = _rows_or_refusal(lambda: getattr(source, command)(polygons))
    # the frozen answer is the preserved body's on the projected edges
    assert _matches(request, got)
    if got[0] == "rows":
        assert sum(cpproute.route_counts()["cpp"].values()) > before


@pytest.mark.parametrize("angle,mag,mirror", [(90, 1, True), (17, 1.2, True)])
@pytest.mark.parametrize("bad", [-1, 2**32, 2**63-1])
def test_edge_projection_validates_owner_before_conversion(tmp_path, angle, mag, mirror, bad):
    """Invalid signed owners cannot wrap into a valid unsigned variant."""
    source = _attributed_edges(tmp_path, angle, mag, mirror, True)
    with pytest.raises(ValueError, match="invalid variant"):
        _kernel.port_p2_project_edges(source._layout, np.array([[1, 3, 19, 803]]),
                                      np.array([bad], dtype=np.int64))


@pytest.mark.parametrize("angle,mag,mirror", [(90, 1, True), (17, 1.2, True)])
@pytest.mark.parametrize("reference", [False, True])
def test_attributed_projection_keeps_source_row_ids(request, tmp_path, monkeypatch, angle, mag, mirror, reference):
    """Every directed copy retains the row used to project its metadata."""
    source = _attributed_edges(tmp_path, angle, mag, mirror, True, reference)
    # the stored rows and their variant column, as the edge layer holds them
    array = source.edge_array
    picked = np.asarray(source.index_ref if source.is_ref else np.arange(source.size), dtype=np.int64)
    # a reference's edge_array already holds only its selected rows
    columns = [np.asarray(getattr(array, n)) for n in ("x1", "y1", "x2", "y2")]
    # a reference's variants live on the layer that holds its rows
    from davinci.flatness import _holder
    holder, stored = _holder(source)
    own = holder.edge_variants if stored else holder._edge_variants
    variants = np.asarray(own, dtype=np.int64)[picked]
    # (columns and variants checked equal to the 1.2.0 helpers' when frozen)
    table = _kernel.port_p2_edge_columns(*columns)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    actual, positions = _kernel.port_p2_project_edges(source._layout, table, variants)
    got = sorted(zip(*np.asarray(actual).T.tolist(), np.asarray(positions).tolist()))
    # the frozen answer is the preserved bodies' marker expansion of these rows
    assert _matches(request, got)
    # and each projected copy is a report-frame edge of the layer
    assert sorted(row[:4] for row in got) == sorted(tuple(r) for r in _projected(source))


@pytest.mark.parametrize("angle,mag,mirror", [(90, 1, True), (17, 1.2, True)])
def test_attributed_edge_join_keeps_properties(tmp_path, monkeypatch, angle, mag, mirror):
    """Property values stay paired with the same directed source edge."""
    from davinci.props import Props

    source = _attributed_edges(tmp_path, angle, mag, mirror, True)
    source._props = Props(3)
    source._props.put("row", np.array([10, 20, 30], dtype=np.float64))
    expected = []
    for index, value in enumerate([10, 20, 30]):
        # each row's top-frame copies, as the report writes them
        expected += [(*row, value) for row in _projected(source.select([index]))]
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    before = cpproute.route_counts()["cpp"].get("join", 0)
    actual = source.join(source)
    rows = actual.edge_array
    assert sorted(zip(rows.x1, rows.y1, rows.x2, rows.y2,
                      actual._props.as_dict()["row"])) == sorted(expected * 2)
    assert cpproute.route_counts()["cpp"]["join"] == before + 1


@pytest.mark.parametrize("angle,mirror", [(a, m) for a in (0, 90, 180, 270) for m in (False, True)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("form", ["left_reference", "right_reference", "both_references",
                                  "raw", "raw_left", "raw_right", "raw_references"])
@pytest.mark.parametrize("command", ["and_", "not_"])
@pytest.mark.parametrize("route", pinned_routes("cpp"))
def test_single_cell_reference_and_raw_crossings_match_body(
        request, tmp_path, monkeypatch, route, angle, mirror, nested, form, command):
    """Selected source rows decide half-grid crossings before quarter turns.

    The answer is held to the frozen body answer, and to the native proofs
    (projection, route count, no fallback, KLayout).
    """
    import klayout.db as kdb
    from test_port_p2_round2 import _region
    from test_port_p2_round3 import _single_cell_path

    path = _single_cell_path(tmp_path, angle, 1, mirror, nested)
    projected = []
    project = _kernel.port_p2_project_region

    def record_projection(*args):
        """Prove the admitted native source-frame projection ran."""
        projected.append(True)
        return project(*args)

    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    if form in ("left_reference", "both_references", "raw_references"):
        a = a.select([0, 1])
    if form in ("right_reference", "both_references", "raw_references"):
        b = b.select([0, 1])
    if form in ("raw", "raw_left", "raw_references"):
        a = a.raw()
    if form in ("raw", "raw_right", "raw_references"):
        b = b.raw()
    before = cpproute.route_counts()["cpp"].get(command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(_kernel, "port_p2_project_region", record_projection)
    answer = getattr(a, command)(b)
    assert projected == [True]
    assert _matches(request, _signature(answer), route)
    assert cpproute.route_counts()["cpp"][command] == before + 1
    oracle = kdb.Layout()
    oracle.read(str(path))
    store = kdb.DeepShapeStore()
    first = kdb.Region(oracle.top_cell().begin_shapes_rec(oracle.layer(1, 0)), store)
    second = kdb.Region(oracle.top_cell().begin_shapes_rec(oracle.layer(2, 0)), store)
    expected = first & second if command == "and_" else first - second
    assert (_region(answer) ^ expected).is_empty()


@pytest.mark.parametrize("angle,mirror", [(a, m) for a in (0, 90, 180, 270) for m in (False, True)])
@pytest.mark.parametrize("command", ["and_", "not_"])
@pytest.mark.parametrize("raw", [False, True])
def test_partial_reference_windows_match_body(request, tmp_path, monkeypatch, angle, mirror, command, raw):
    """Reference windows gather only the selected source polygons."""
    from test_port_p2_round3 import _single_cell_path

    path = _single_cell_path(tmp_path, angle, 1, mirror, True)
    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1, 0).select([1]), layout.read_layer(2, 0).select([1])
    if raw:
        a, b = a.raw(), b.raw()
    before = cpproute.route_counts()["cpp"].get(command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(getattr(a, command)(b)))
    assert cpproute.route_counts()["cpp"][command] == before + 1


@pytest.mark.parametrize("command,op", [("or_", "or"), ("xor", "xor")])
@pytest.mark.parametrize("raw", [False, True])
def test_reference_additive_forms_keep_existing_route(tmp_path, monkeypatch, command, op, raw):
    """Unproven source-row segmentation is outside the new admission."""
    from davinci._port_p2_cmds import _single_cell_boolean
    from test_port_p2_round3 import _single_cell_path

    path = _single_cell_path(tmp_path, 270, 1, False, True)
    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1, 0).select([0, 1]), layout.read_layer(2, 0).select([0, 1])
    if raw:
        a, b = a.raw(), b.raw()
    monkeypatch.setattr(_kernel, "port_p2_project_region", _refuse)
    assert _single_cell_boolean(cpproute.CppLayer.adopt(a), cpproute.CppLayer.adopt(b),
                                op, command) is None


def _overlapping_source_path(tmp_path, angle, mirror):
    """Overlapping source items, covering arguments and disjoint arguments."""
    import _gdsgen as g
    from test_port_p2_native import _rect

    body = (g.boundary(1, 0, _rect(0, 0, 1000, 1000))
            + g.boundary(1, 0, _rect(500, 0, 1500, 1000))
            + g.boundary(2, 0, _rect(-100, -100, 2000, 1100))
            + g.boundary(2, 0, _rect(5000, 5000, 6000, 6000))
            + g.boundary(3, 0, _rect(5000, 5000, 6000, 6000))
            + g.boundary(3, 0, _rect(7000, 5000, 8000, 6000)))
    path = tmp_path / "source_items.gds"
    path.write_bytes(g.library(g.structure("LEAF", body) + g.structure(
        "TOP", g.sref("LEAF", 10000, 20000, angle=angle, reflect=mirror))))
    return path


@pytest.mark.parametrize("angle,mirror", [(a, m) for a in (0, 90, 180, 270) for m in (False, True)])
@pytest.mark.parametrize("left_ref,right_ref,left_raw,right_raw", [
    (a, b, c, d) for a in (False, True) for b in (False, True)
    for c in (False, True) for d in (False, True)])
@pytest.mark.parametrize("command,argument", [("and_", 2), ("not_", 3)])
@pytest.mark.parametrize("route", pinned_routes("cpp"))
def test_overlapping_source_items_keep_reference_and_raw_semantics(
        request, tmp_path, monkeypatch, route, angle, mirror, left_ref, right_ref, left_raw, right_raw,
        command, argument):
    """A reference or raw side: the C++ route answers klayout deep's.

    The C++ route answers the boolean of the unions in one clustered
    call; its oracle is klayout.db DEEP on the hierarchical file, flattened,
    compared NOT both ways. Piece structure is not compared there: klayout's
    own pieces for overlapping raw rows follow its internal fast paths (a
    single-box argument clips each row on its own -- `and` keeps the two
    overlapping rows -- while a general argument answers the merged pieces);
    the area is the same.
    """
    import klayout.db as kdb

    path = _overlapping_source_path(tmp_path, angle, mirror)
    layout = davinci.Layout(str(path))
    first, second = layout.read_layer(1, 0), layout.read_layer(argument, 0)
    if left_ref:
        first = first.select([0, 1])
    if right_ref:
        second = second.select([0, 1])
    if left_raw:
        first = first.raw()
    if right_raw:
        second = second.raw()
    before = cpproute.route_counts()["cpp"].get(command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    rings = _signature(getattr(first, command)(second))
    assert cpproute.route_counts()["cpp"][command] == before + 1
    got = kdb.Region([kdb.Polygon([kdb.Point(*p) for p in ring]) for ring in rings])
    reference = kdb.Layout()
    reference.read(str(path))
    top = reference.top_cell()
    store = kdb.DeepShapeStore()
    a, b = (kdb.Region(top.begin_shapes_rec(reference.layer(n, 0)), store) for n in (1, argument))
    a.merged_semantics = not (left_raw or left_ref)
    b.merged_semantics = not (right_raw or right_ref)
    want = (a & b if command == "and_" else a - b).dup().flatten()
    assert (got - want).is_empty() and (want - got).is_empty()
    assert got.is_empty() == (command == "and_" and argument == 3)
