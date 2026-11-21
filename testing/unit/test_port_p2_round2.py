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
"""Native sizing range and retained edge-frame regressions on small layouts.

The 1.2.0 bodies' answers on these inputs are frozen in
``data/frozen/test_port_p2_round2.json`` (see ``_frozen``); deep edge
rows are read in the top frame through the report export.
"""

import klayout.db as kdb
import pytest

import _gdsgen as g
import davinci
from _frozen import Frozen
from davinci import cpproute
from davinci._cppcmds import CppCommandsMixin
from davinci.settings import settings
from test_port_p2_native import _deep_edges, _flat_view, _signature, _write

pytestmark = pytest.mark.host
FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


def _projected(edges):
    """A deep edge layer's rows in the top frame, as the report writes them.

    Checked equal to the 1.2.0 bodies' own projection on every deep edge
    receiver of this module and of rounds 3 and 4 when their answers were
    frozen.
    """
    return _flat_view(edges)


def _kl_rows_answer(rows, polygons, command):
    """KLayout's answer for edge rows against themselves or a polygon layer.

    The same reading as ``_kl_edge_answer``: the receiver is raw edges, an
    edge argument keeps KLayout's default merged semantics.
    """
    first = kdb.Edges([kdb.Edge(*row) for row in rows])
    first.merged_semantics = False
    if polygons is None:
        second = kdb.Edges([kdb.Edge(*row) for row in rows])
    else:
        second = kdb.Region([kdb.Polygon([kdb.Point(*p) for p in ring]) for ring in _signature(polygons)])
    result = getattr(first, command)(second)

    def as_rows(found):
        return sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in found.each())

    return tuple(as_rows(part) for part in result) if isinstance(result, (tuple, list)) else as_rows(result)


@pytest.fixture(autouse=True)
def _native_route():
    """Restore route settings after each native proof."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _refuse(*args, **kwargs):
    """Detect a scoped call that tries a preserved geometry body."""
    raise AssertionError("preserved geometry body ran")


def _region(layer):
    """Read native polygon columns into the independent geometry oracle."""
    from davinci._cppcmds import _flat_rows

    x, y, sizes, _, _ = _flat_rows(layer)
    result, at = kdb.Region(), 0
    for size in sizes:
        result.insert(kdb.Polygon([kdb.Point(int(a), int(b))
                                  for a, b in zip(x[at:at+size], y[at:at+size])]))
        at += size
    return result.merged()


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("diamond", [False, True])
@pytest.mark.parametrize("amount", [-100, 100, 200_000_000])
def test_full_span_contour_sizes_natively(tmp_path, monkeypatch, deep, diamond, amount):
    """One wide contour and a large offset use the checked native kernel."""
    x0, x1 = -2_000_000_000, 2_000_000_000
    if amount > 100:
        x0, x1 = -1000, 1000
    points = ([(x0, 0), (0, x0), (x1, 0), (0, x1)] if diamond else
              [(x0, -1000), (x0, 1000), (x1, 1000), (x1, -1000)])
    body = g.structure("LEAF", g.boundary(1, 0, points))
    if deep:
        body += g.structure("MID", g.sref("LEAF", 0, 0))
        body += g.structure("UPPER", g.sref("MID", 0, 0))
        body += g.structure("TOP", g.aref("UPPER", 0, 0, 2, 2, 0, 10000))
    path = tmp_path / "wide.gds"
    path.write_bytes(g.library(body))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    want = (_wide_reference(points, amount, deep, diamond) if abs(x0) > 1_000_000_000
            else _region(source).sized(amount).merged())
    before = cpproute.route_counts()["cpp"].get("sized", 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    got = source.sized(amount / 1000)
    assert cpproute.route_counts()["cpp"]["sized"] == before + 1
    assert (_region(got) ^ want).is_empty()


def _wide_reference(points, amount, deep, diamond):
    """Apply the compact oracle's exact offset to long parallel edges.

    The reference's own sizing overflows on four-billion-unit edge vectors;
    its compact twin fixes the same support lines and corner offsets.
    """
    radius = -points[0][0]
    compact = ([(-10000, 0), (0, -10000), (10000, 0), (0, 10000)] if diamond else
               [(-10000, -1000), (-10000, 1000), (10000, 1000), (10000, -1000)])
    box = kdb.Region(kdb.Polygon([kdb.Point(*p) for p in compact])).sized(amount).bbox()
    if diamond:
        r = radius + box.right - 10000
        sized = [(-r, 0), (0, -r), (r, 0), (0, r)]
    else:
        sized = [(-radius + box.left + 10000, box.bottom), (-radius + box.left + 10000, box.top),
                 (radius + box.right - 10000, box.top), (radius + box.right - 10000, box.bottom)]
    want = kdb.Region()
    for dy in ((0, 10000) if deep else (0,)):
        want.insert(kdb.Polygon([kdb.Point(x, y+dy) for x, y in sized]))
    return want.merged()


@pytest.mark.parametrize("command", ["join", "merged", "in_", "intersections"])
@pytest.mark.parametrize("angle,mag", [(45, 1), (0, 2)])
def test_unrelated_bending_branch_does_not_refuse_edges(request, tmp_path, monkeypatch, command, angle, mag):
    """Native pruning excludes bending placements carrying no operand rows."""
    points = [(0, 0), (0, 1000), (1000, 1000), (1000, 0)]
    body = g.structure("LEAF", g.boundary(1, 0, points))
    body += g.structure("DECOY", g.boundary(9, 0, points))
    body += g.structure("MID", g.sref("LEAF", 0, 0))
    top = g.aref("MID", 0, 0, 2, 2, 5000, 5000, reflect=True, angle=90)
    top += g.sref("MID", 20000, 0)
    top += g.sref("DECOY", 40000, 0, angle=angle, mag=mag)
    path = tmp_path / "retained.gds"
    path.write_bytes(g.library(body + g.structure("TOP", top)))
    layout = davinci.Layout(str(path))
    edges = _deep_edges(layout.read_layer(1, 0))
    if command == "intersections":
        # KLayout's own answer on the projected edges
        expected = _kl_rows_answer(_projected(edges), None, command)
    before = cpproute.route_counts()["cpp"].get(command, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    actual = edges.merged() if command == "merged" else getattr(edges, command)(edges)
    if command == "intersections":
        assert _signature(actual) == expected
    else:
        assert _matches(request, _signature(actual))
    assert cpproute.route_counts()["cpp"].get(command, 0) > before


@pytest.mark.parametrize("deep", [False, True])
def test_native_join_keeps_deferred_operands(request, tmp_path, monkeypatch, deep):
    """The native join retains the established stored-row lifetime contract."""
    source = davinci.Layout(_write(tmp_path, deep))
    left, right = source.read_layer(1, 0), source.read_layer(2, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    answer = left.join(right)
    assert isinstance(answer, cpproute.JoinedRows)
    assert answer.pending_operands() is not None
    assert _matches(request, _signature(answer))


def test_native_join_does_not_reenter_a_body_on_admission_failure(tmp_path, monkeypatch):
    """A deferred join's native failure stays an explicit admission error."""
    from davinci import _cppcmds

    source = davinci.Layout(_write(tmp_path, False))
    left, right = source.read_layer(1, 0), source.read_layer(2, 0)

    def decline(*args):
        raise NotImplementedError("native row admission refused")

    monkeypatch.setattr(cpproute, "_DEFER_JOIN", [False])
    monkeypatch.setattr(_cppcmds, "_rows_joined", decline)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    with pytest.raises(NotImplementedError, match="native row admission refused"):
        left.join(right)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("limit", [0, 1, 3])
@pytest.mark.parametrize("command", ["inside_outside_part", "inside_part", "outside_part", "andnot"])
def test_clipping_scans_natively_past_optional_index_capacity(request, tmp_path, monkeypatch, deep, limit, command):
    """The compiled scan retains exact directed pieces when indexes cannot fit."""
    from davinci import _kernel

    drawing = davinci.Layout(_write(tmp_path, deep))
    polygons = drawing.read_layer(2, 0)
    edges = _deep_edges(drawing.read_layer(1, 0)) if deep else drawing.read_layer(1, 0).to_edges()
    expected = None
    if command != "andnot":
        # KLayout's answer on the edges and polygons in the top frame
        rows = _projected(edges) if deep else _signature(edges)
        expected = _kl_rows_answer(rows, polygons.flatten(), command)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = _kernel._box_grid_limit()
    try:
        _kernel._box_grid_limit(limit)
        actual = getattr(edges, command)(polygons)
        if expected is None:
            # andnot: the preserved body's answer, frozen
            assert _matches(request, _signature(actual))
        else:
            assert _signature(actual) == expected
    finally:
        _kernel._box_grid_limit(before)


@pytest.mark.parametrize("angles,magnifications", [
    ([], []), ([0, 90, 180, 270], [1, 1, 1, 1]),
    ([-270, -180, -90, 360], [1, 1, 1, 1]), ([0, 45], [1, 1]),
    ([0, 180], [1, 2]), ([0, 180], [1, 0.5]),
    ([float("nan")], [1]), ([0], [float("nan")]),
])
@pytest.mark.parametrize("dx,dy", [(10, 10), (10, 20), (-10, -10), (0, 10)])
def test_sizing_admission_is_a_compiled_column_decision(angles, magnifications, dx, dy):
    """The native column reduction retains the established placement verdict."""
    import numpy as np
    from davinci import _kernel
    from _numpy_api_oracle import _bent_placement

    plan = {"ct_angle": np.asarray(angles, dtype=np.float64),
            "ct_mag": np.asarray(magnifications, dtype=np.float64)}
    expected = _bent_placement(plan, dx, dy) is None
    assert _kernel.port_p2_regular_sizing(plan, dx, dy) == expected


def test_sizing_admission_validates_its_column_lengths():
    """A malformed placement table cannot be read past either column."""
    from davinci import _kernel

    with pytest.raises(ValueError, match="unequal lengths"):
        _kernel.port_p2_regular_sizing({"ct_angle": [0], "ct_mag": []}, 10, 10)


@pytest.mark.parametrize("command", ["and_", "not_", "or_", "xor", "__and__", "__sub__", "__or__", "__xor__"])
def test_boolean_admission_does_not_reenter_a_preserved_body(tmp_path, monkeypatch, command):
    """The public boolean wrappers keep a native refusal on the native route."""
    from davinci._port_p2_cmds import Mixin

    drawing = davinci.Layout(_write(tmp_path, False))
    left, right = drawing.read_layer(1, 0), drawing.read_layer(2, 0)

    def decline(*args):
        raise NotImplementedError("native boolean admission refused")

    monkeypatch.setattr(Mixin, "_cpp_boolean", decline)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    with pytest.raises(NotImplementedError, match="native boolean admission refused"):
        getattr(left, command)(right)


@pytest.mark.parametrize("command", ["and_", "not_", "or_", "xor", "__and__", "__sub__", "__or__", "__xor__"])
@pytest.mark.parametrize("form", ["missing", "extra", "keyword"])
def test_boolean_signature_errors_match_the_preserved_interface(request, tmp_path, command, form):
    """Native public wrappers retain malformed-call type and message parity."""
    drawing = davinci.Layout(_write(tmp_path, False))
    left, right = drawing.read_layer(1, 0), drawing.read_layer(2, 0)
    args = () if form == "missing" else (right, right) if form == "extra" else (right,)
    kwargs = {"surprise": True} if form == "keyword" else {}
    with pytest.raises(TypeError) as actual:
        getattr(left, command)(*args, **kwargs)
    # the frozen message is the preserved interface's own
    assert _matches(request, str(actual.value))


@pytest.mark.parametrize("width", ["int32", "int64"])
def test_unregistered_merge_retains_its_coordinate_width(request, width, monkeypatch):
    """A native standalone merge keeps the caller's buffer width and exact rows."""
    import numpy as np
    from davinci.layer import Layer

    def make():
        return Layer.from_vertices(1, 0, np.asarray([0, 0, 1000, 1000], dtype=width),
                                   np.asarray([0, 1000, 1000, 0], dtype=width),
                                   np.asarray([4], dtype=np.int64))

    source = make()
    before = cpproute.route_counts()["cpp"].get("merged", 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    got = source.merged()
    assert cpproute.route_counts()["cpp"]["merged"] == before + 1
    assert got.coord_dtype == source.coord_dtype == np.dtype(width)
    assert _matches(request, _signature(got))
