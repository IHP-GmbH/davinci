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
"""General directed-edge projections use compiled placement and row kernels.

The 1.2.0 bodies' answers on these inputs are frozen in
``data/frozen/test_port_p2_round3.json`` (see ``_frozen``); deep edge
rows are read in the top frame through the report export.
"""

import numpy as np
import pytest

import _gdsgen as g
import davinci
from _frozen import Frozen
from davinci import cpproute, _kernel
from davinci._cppcmds import CppCommandsMixin
from davinci.settings import settings
from test_port_p2_native import _deep_edges, _native_projection, _signature
from test_port_p2_round2 import _kl_rows_answer, _projected

pytestmark = pytest.mark.host
FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


@pytest.fixture(autouse=True)
def _native_route():
    """Keep each proof isolated from the suite's chosen route."""
    before = settings.device, settings.mode
    settings.device, settings.mode = "cpu", "deep"
    yield
    settings.device, settings.mode = before


def _refuse(*args, **kwargs):
    """Detect preserved geometry execution during a native proof."""
    raise AssertionError("preserved geometry executed")


def _edges(tmp_path, angle, mag, mirror, nested, empty=False):
    """Small four-level hierarchy with arrays and mixed mirror images."""
    points = [(1, 3), (19, 803), (1003, 697), (817, -21)]
    leaf = g.structure("LEAF", g.boundary(1, 0, points))
    middle = g.structure("MID", g.sref("LEAF", 13, -27, angle=angle,
                                       mag=mag, reflect=mirror))
    if nested:
        middle += g.structure("UPPER", g.sref("MID", -41, 19, angle=17,
                                              mag=0.7, reflect=True))
        name = "UPPER"
    else:
        name = "MID"
    top = g.aref(name, 0, 0, 2, 2, 5000, 7000, angle=90, reflect=True)
    top += g.sref(name, -20000, 41, angle=270)
    path = tmp_path / "edges.gds"
    path.write_bytes(g.library(leaf + middle + g.structure("TOP", top)))
    layout = davinci.Layout(str(path))
    result = _deep_edges(layout.read_layer(1, 0))
    if empty:
        result = result.select([])
    return result


@pytest.mark.parametrize("angle,mag,mirror", [(45, 1, False), (17, 1.2, True),
                                              (135, 0.5, False), (0, 2, True)])
@pytest.mark.parametrize("nested", [False, True])
def test_native_edge_projection_is_the_deep_reference(tmp_path, angle, mag, mirror, nested):
    """The C++ walk places the stored edges exactly where KLayout deep places them.

    The two leaf-frame edges sit in a four-level hierarchy with a lattice, a
    mirror and, nested, two bent levels. KLayout deep composes each chain and
    rounds every point once; so does the walk.
    """
    import klayout.db as db

    source = _edges(tmp_path, angle, mag, mirror, nested)
    flat = _native_projection(source).edge_array
    got = sorted(zip(*(np.asarray(getattr(flat, n)).tolist() for n in ("x1", "y1", "x2", "y2"))))
    layout = db.Layout()
    layout.read(str(tmp_path / "edges.gds"))
    edge_layer = layout.layer(2, 0)
    leaf = layout.cell("LEAF")
    leaf.shapes(edge_layer).insert(db.Edge(0, 0, 0, 800))
    leaf.shapes(edge_layer).insert(db.Edge(0, 800, 1000, 800))
    store = db.DeepShapeStore()
    want = sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y)
                  for e in db.Edges(layout.top_cell().begin_shapes_rec(edge_layer), store).each())
    del store
    assert got == want


def _apply(left, right, command):
    """Execute one edge argument form."""
    if command == "merged":
        return left.merged()
    return getattr(left, command)(right)


@pytest.mark.parametrize("angle,mag,mirror", [(45, 1, False), (17, 1.2, True),
                                              (135, 0.5, False), (0, 2, True)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("command", ["join", "__add__", "merged", "in_", "not_in",
                                     "in_and_out", "intersections", "andnot",
                                     "and_", "or_", "not_", "xor"])
def test_retained_bends_project_before_native_edge_operations(
        request, tmp_path, monkeypatch, angle, mag, mirror, nested, command):
    """Directed rows match the old projection followed by its flat operation."""
    source = _edges(tmp_path, angle, mag, mirror, nested)
    rows = _projected(source)
    # KLayout's answer for intersections; the preserved bodies' (frozen) otherwise
    expected = _kl_rows_answer(rows, None, command) if command == "intersections" else None
    before = cpproute.route_counts()["cpp"].get("join" if command == "__add__" else command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    actual = _apply(source, source, command)
    if expected is None:
        assert _matches(request, _signature(actual))
    else:
        assert _signature(actual) == expected
    name = "join" if command == "__add__" else command
    # andnot and in_and_out compose two native commands.
    if command not in ("andnot", "in_and_out"):
        assert cpproute.route_counts()["cpp"].get(name, 0) > before


@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("window", [None, (-100000, -100000, 100000, 100000),
                                    (100000, 100000, 100001, 100001)])
def test_general_two_vertex_expansion_preserves_direction(tmp_path, mirror, window, regular):
    """Windowed and full native expansions use the same directed convention."""
    from davinci.placement import layout_tree

    source = _edges(tmp_path, 0 if regular else 17, 1 if regular else 1.2, mirror, not regular)
    expected = _projected(source)
    if window is not None and window[0] > 0:
        expected = []
    ea = source.edge_array
    x = np.column_stack((ea.x1, ea.x2)).ravel()
    y = np.column_stack((ea.y1, ea.y2)).ravel()
    n = len(ea.x1)
    sizes, px, py = layout_tree(source._layout).expand(
        x, y, np.arange(n, dtype=np.int64)*2, np.full(n, 2, dtype=np.int64),
        source._edge_variants, host=True, window=window, threads=1)
    assert all(size == 2 for size in sizes)
    assert sorted(zip(px[::2], py[::2], px[1::2], py[1::2])) == expected


def test_empty_deep_edges_stay_native(tmp_path, monkeypatch):
    """A selected empty operand retains a valid zero-row projection."""
    source = _edges(tmp_path, 17, 1.2, True, True, empty=True)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    assert _signature(source.join(source)) == []
    assert _signature(source.merged()) == []


def _single_cell_path(tmp_path, angle, mag, mirror, nested):
    """Two shape layers whose crossing decisions occur at half-grid points."""
    body = (g.boundary(1, 0, [(0, 0), (400, 200), (0, 200)])
            + g.boundary(2, 0, [(1, -100), (1, 100), (301, 100), (301, -100)])
            + g.boundary(1, 0, [(1000, 0), (1200, 400), (1000, 400)])
            + g.boundary(2, 0, [(900, 1), (900, 301), (1100, 301), (1100, 1)]))
    cells = g.structure("LEAF", body)
    name = "LEAF"
    if nested:
        cells += g.structure("MID", g.sref("LEAF", 71, -23))
        cells += g.structure("UPPER", g.sref("MID", 317, -211, angle=90, reflect=True))
        name = "UPPER"
    cells += g.structure("TOP", g.sref(name, 10000, 20000, angle=angle, mag=mag, reflect=mirror))
    path = tmp_path / "source_frame.gds"
    path.write_bytes(g.library(cells))
    return path


@pytest.mark.parametrize("angle,mag,mirror", [(a, 1, m) for a in (0, 90, 180, 270) for m in (False, True)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("command", ["and_", "not_", "or_", "xor"])
def test_single_image_boolean_decides_crossings_in_source_frame(
        tmp_path, monkeypatch, angle, mag, mirror, nested, command):
    """Local half-grid crossings match the independent deep-region oracle."""
    import klayout.db as kdb
    from test_port_p2_round2 import _region

    path = _single_cell_path(tmp_path, angle, mag, mirror, nested)
    reference = kdb.Layout()
    reference.read(str(path))
    store = kdb.DeepShapeStore()
    first = kdb.Region(reference.top_cell().begin_shapes_rec(reference.layer(1, 0)), store)
    second = kdb.Region(reference.top_cell().begin_shapes_rec(reference.layer(2, 0)), store)
    expected = {"and_": lambda: first & second, "not_": lambda: first - second,
                "or_": lambda: first | second, "xor": lambda: first ^ second}[command]()
    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    before = cpproute.route_counts()["cpp"].get(command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    answer = getattr(a, command)(b)
    assert (_region(answer) ^ expected).is_empty()
    assert cpproute.route_counts()["cpp"].get(command, 0) == before + 1


def _rows_or_refusal(call):
    """Keep exact geometry and the interface's incompatible-kind refusal."""
    try:
        return "rows", _signature(call())
    except TypeError as error:
        return "refusal", str(error)


@pytest.mark.parametrize("command", ["inside_part", "outside_part", "inside_outside_part",
                                     "and_", "not_", "andnot", "split_inside",
                                     "split_outside", "split_interacting", "pull_inside",
                                     "pull_interacting"])
@pytest.mark.parametrize("angle,mag,mirror", [(17, 1.2, True), (45, 0.7, False)])
def test_bent_edges_against_polygons_match_projected_body(
        request, tmp_path, monkeypatch, command, angle, mag, mirror):
    """Clipping, split and pull forms use the same general native projection."""
    source = _edges(tmp_path, angle, mag, mirror, True)
    polygons = davinci.Layout(str(tmp_path / "edges.gds")).read_layer(1, 0)
    before = sum(cpproute.route_counts()["cpp"].values())
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    got = _rows_or_refusal(lambda: getattr(source, command)(polygons))
    # the frozen answer is the preserved body's on the projected edges
    assert _matches(request, got)
    if got[0] == "rows":
        assert sum(cpproute.route_counts()["cpp"].values()) > before


@pytest.mark.parametrize("angle,mag,mirror", [(17, 1.2, True), (45, 0.7, False)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("command,op", [("and_", "and"), ("not_", "not"), ("or_", "or"), ("xor", "xor")])
def test_bent_single_cell_declines_source_frame_shortcut(
        tmp_path, monkeypatch, angle, mag, mirror, nested, command, op):
    """Unproven general rounding remains outside the quarter-frame admission."""
    from davinci._port_p2_cmds import _single_cell_boolean

    path = _single_cell_path(tmp_path, angle, mag, mirror, nested)
    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    monkeypatch.setattr(_kernel, "port_p2_project_region", _refuse)
    assert _single_cell_boolean(cpproute.CppLayer.adopt(a), cpproute.CppLayer.adopt(b),
                                op, command) is None
