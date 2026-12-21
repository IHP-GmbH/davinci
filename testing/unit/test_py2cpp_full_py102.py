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
"""The route's edge selectors: length, to_edges, clip and edge meet, against the stored bodies."""

from collections import Counter

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, _cppfilters as filters, _cppheld, cpproute
from davinci._cppops import _kind, _raw
from test_py2cpp_full_py048 import cpu, outcome  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host

RECT = [(0, 0), (0, 5), (10, 5), (10, 0)]
FAR = [(30, 0), (30, 5), (40, 5), (40, 0)]
TRIANGLE = [(0, 20), (0, 30), (10, 20)]
CUTTER = [(5, -2), (5, 3), (35, 3), (35, -2)]
EDGE_COLUMNS = ("poly_id", "x1", "y1", "x2", "y2")


# ----------------------------------------------------- the 67173255 bodies, as the oracle

def ref_length(layer, name, bounds, negate):
    if _kind(layer) != "edge" or _raw(layer):
        return layer._cpp_fallback(name, *bounds)  # noqa: SLF001
    window = filters.length_window(layer, bounds)
    if window is None:
        return layer._cpp_fallback(name, *bounds)  # noqa: SLF001
    exact = window[2]
    try:
        receiver = layer._cpp_read_merged()  # noqa: SLF001
        edges = receiver._cpp_edges()  # noqa: SLF001
    except (NotImplementedError, RuntimeError):
        return layer._cpp_fallback(name, *bounds)  # noqa: SLF001
    rows = edges.length_rows(window[0], window[1], exact, negate, points_live=True)
    if rows is None:
        return layer._cpp_fallback(name, *bounds)  # noqa: SLF001
    picked = edges if rows.size == edges.count() else edges.select(rows)
    return receiver._cpp_reference(name, edges, rows, picked)  # noqa: SLF001


def ref_to_edges(layer):
    if _kind(layer) == "edge_pair":
        out = layer._both_edges()  # noqa: SLF001
        cpproute.count_route("to_edges")
        return out
    hier = filters.hier_filter(layer, "to_edges", ())
    if hier is not None:
        return hier
    from davinci._port_p1_cmds import cell_frame_edges

    framed = cell_frame_edges(layer)
    if framed is not None:
        return framed
    region = layer._cpp_polygons("to_edges", edges=True)  # noqa: SLF001
    if region is None:
        return ref_unbridged(layer)
    try:
        edges = region.to_edges()
    except OSError:
        return filters._ring_boundary_edges(layer, region)  # noqa: SLF001
    answer = layer._cpp_answer("to_edges", edges, kind="edge")  # noqa: SLF001
    try:
        object.__setattr__(answer, "_outline", True)
    except AttributeError:
        pass
    return answer


def ref_unbridged(layer):
    if _kind(layer) != "polygon":
        return layer._cpp_fallback("to_edges")  # noqa: SLF001
    if _raw(layer):
        return filters._drawn_edges(layer)  # noqa: SLF001
    try:
        region = layer._cpp_region()  # noqa: SLF001
    except NotImplementedError:
        return layer._cpp_fallback("to_edges")  # noqa: SLF001
    if not filters.fits_int32(region):
        return filters._ring_boundary_edges(layer, region)  # noqa: SLF001
    return layer._cpp_fallback("to_edges")  # noqa: SLF001


def ref_clip(layer, name, other, keep):
    if _kind(layer) != "edge" or _raw(layer) or _kind(other) != "polygon" or _raw(other):
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    try:
        edges = layer._cpp_edges()  # noqa: SLF001
        region = cpproute.region_of(other)
    except NotImplementedError:
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    try:
        pieces = region.clip_edges(edges, keep)
    except (RuntimeError, MemoryError):
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    return layer._cpp_answer(name, pieces, kind="edge")  # noqa: SLF001


def ref_meet(layer, name, other, counts, negate):
    from davinci._cppmeets import owned_edges, settled_copy

    if counts:
        return layer._cpp_fallback(name, other, *counts)  # noqa: SLF001
    copy = settled_copy(layer)
    got = (layer if copy is None else copy)._cpp_edge_meet_rows(other, negate)  # noqa: SLF001
    if got is None:
        return layer._cpp_fallback(name, other, *counts)  # noqa: SLF001
    if copy is not None:
        return owned_edges(layer, got[2])
    return got[0]._cpp_selection(name, got[1], got[2])  # noqa: SLF001


# ----------------------------------------------------------------------------- scene

def world(tmp_path, tag):
    """A fresh read: receivers derived from layer 1/0, operands from layer 2/0."""
    folder = tmp_path / tag
    folder.mkdir()
    cell = gds.structure("UNIT", b"".join(gds.boundary(1, 0, ring) for ring in (RECT, FAR, TRIANGLE))
                         + gds.boundary(2, 0, CUTTER))
    top = gds.structure("TOP", gds.aref("UNIT", 200, 50, 3, 1, 100, 0))
    (folder / "w.gds").write_bytes(gds.library(cell + top))
    layout = Layout(str(folder / "w.gds"))
    one, two = layout.read_layer(1, 0), layout.read_layer(2, 0)
    return {"read": one, "merged": one.merged(), "area": one.with_area(0, 1e6), "edges": one.to_edges(),
            "poly": two, "poly_edges": two.to_edges(), "raw": two.raw(), "number": 5, "text": "x"}


def shown(value):
    """A comparable face of an answer: type, size and the edge columns when it has them."""
    if isinstance(value, (type(None), int, str)):
        return value
    face = [type(value).__name__, int(value.size)]
    try:
        face.append([np.asarray(getattr(value.edge_array, c)).tolist() for c in EDGE_COLUMNS])
    except Exception as error:  # the face records which layers hold no edge columns
        face.append(type(error).__name__)
    face.append(getattr(value, "_outline", "no flag"))
    return tuple(face)


def same(got, want):
    assert got[0] == want[0]
    if got[0] == "value":
        assert shown(got[1]) == shown(want[1]) and type(got[1]) is type(want[1])
    else:
        assert got[1] == want[1]


ROUTE = ["read", "merged", "area", "edges"]


@pytest.fixture(autouse=True)
def lent_regions_released():
    """No region a test lent to a read outlives it (the registry is the worker's, shared with later tests)."""
    _cppheld.release_lent_regions()
    yield
    _cppheld.release_lent_regions()


def test_the_receivers_are_route_layers(tmp_path):
    layers = world(tmp_path, "m")
    assert all(isinstance(layers[name], cpproute.CppLayer) for name in ROUTE)


# ----------------------------------------------------------------------------- _cpp_length

BOUNDS = [(0.005,), (0.01,), (0.005, 0.012), (0, 0.006), (0.011, 0.02), (0.0,), (1.0,), (-1,), (0.005, "both"),
          (), (0.01, 0.005), (None, 0.01), (0.005, None)]


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("bounds", BOUNDS, ids=repr)
@pytest.mark.parametrize("name", ROUTE)
def test_cpp_length_matches_the_base(tmp_path, name, bounds, negate):
    mine, base = world(tmp_path, "m")[name], world(tmp_path, "b")[name]
    same(outcome(mine._cpp_length, "with_length", bounds, negate),  # noqa: SLF001
         outcome(ref_length, base, "with_length", bounds, negate))


def test_cpp_length_keeps_the_edges_of_the_window(tmp_path):
    edges = world(tmp_path, "m")["edges"]
    every = edges._cpp_length("with_length", (0, 1.0), False)  # noqa: SLF001
    short = edges._cpp_length("with_length", (0.005,), False)  # noqa: SLF001
    other = edges._cpp_length("with_length", (0.005,), True)  # noqa: SLF001
    assert 0 < short.size < every.size and short.size + other.size == every.size


# ------------------------------------------------------------------------- to_edges

class Proxy:
    """A region whose named method fails; everything else is the real region's."""

    def __init__(self, region, name, error):
        self.region, self.name, self.error = region, name, error

    def __getattr__(self, attr):
        if attr == self.name:
            def fail(*_args, **_kwargs):
                raise self.error
            return fail
        return getattr(self.region, attr)


@pytest.mark.parametrize("name", ROUTE)
@pytest.mark.parametrize("mode", ["plain", "wide", "no room", "no region"])
def test_to_edges_matches_the_base(tmp_path, monkeypatch, name, mode):
    mine, base = world(tmp_path, "m")[name], world(tmp_path, "b")[name]
    if mode == "wide":
        monkeypatch.setattr(filters, "fits_int32", lambda _region: False)
    if mode == "no room":
        real = type(mine)._cpp_polygons  # noqa: SLF001
        monkeypatch.setattr(type(mine), "_cpp_polygons", lambda self, nm, edges=False: _proxied(
            real(self, nm, edges), "to_edges", OSError("no room")))
    if mode == "no region":
        def refuse(_self):
            raise NotImplementedError("no region")
        monkeypatch.setattr(type(mine), "_cpp_region", refuse)
    same(outcome(mine.to_edges), outcome(ref_to_edges, base))


def _proxied(region, name, error):
    return None if region is None else Proxy(region, name, error)


def test_to_edges_of_a_polygon_layer_is_its_boundary(tmp_path):
    layers = world(tmp_path, "m")
    answer = layers["merged"].to_edges()
    assert answer.size >= 12 and _kind(answer) == "edge"


@pytest.mark.parametrize("mode", ["plain", "wide"])
def test_to_edges_unbridged_matches_the_base(tmp_path, monkeypatch, mode):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    if mode == "wide":
        monkeypatch.setattr(filters, "fits_int32", lambda _region: False)
    for name in ("merged", "edges", "raw", "number"):
        got = outcome(filters.CppFiltersMixin._to_edges_unbridged, mine[name])  # noqa: SLF001
        want = outcome(ref_unbridged, base[name])
        same(got, want)


# ----------------------------------------------------------------------------- _cpp_clip

KEEPS = ["inside_part", "outside_part", "and", "not"]
OPERANDS = ["poly", "poly_edges", "raw", "number", "text"]


@pytest.mark.parametrize("keep", KEEPS)
@pytest.mark.parametrize("operand", OPERANDS)
@pytest.mark.parametrize("name", ["edges", "merged"])
def test_cpp_clip_matches_the_base(tmp_path, name, operand, keep):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    same(outcome(mine[name]._cpp_clip, "inside_part", mine[operand], keep),  # noqa: SLF001
         outcome(ref_clip, base[name], "inside_part", base[operand], keep))


@pytest.mark.parametrize("error", [NotImplementedError("x"), RuntimeError("full"), MemoryError("none")])
@pytest.mark.parametrize("where", ["region_of", "clip_edges"])
def test_cpp_clip_refusals_go_to_the_interface(tmp_path, monkeypatch, where, error):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    real = cpproute.region_of
    if where == "region_of":
        def region_of(_layer):
            raise error
        monkeypatch.setattr(cpproute, "region_of", region_of)
    else:
        monkeypatch.setattr(cpproute, "region_of", lambda layer: Proxy(real(layer), "clip_edges", error))
    same(outcome(mine["edges"]._cpp_clip, "inside_part", mine["poly"], "inside_part"),  # noqa: SLF001
         outcome(ref_clip, base["edges"], "inside_part", base["poly"], "inside_part"))


def test_cpp_clip_cuts_the_edges_at_the_polygon(tmp_path):
    layers = world(tmp_path, "m")
    inside = layers["edges"]._cpp_clip("inside_part", layers["poly"], "inside_part")  # noqa: SLF001
    outside = layers["edges"]._cpp_clip("outside_part", layers["poly"], "outside_part")  # noqa: SLF001
    assert inside.size > 0 and outside.size > 0


# ------------------------------------------------------------------------ _cpp_edge_meet

COUNTS = [(), (1,), (2, 3)]


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("counts", COUNTS, ids=repr)
@pytest.mark.parametrize("operand", OPERANDS)
def test_cpp_edge_meet_matches_the_base(tmp_path, operand, counts, negate):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    name = "not_interacting" if negate else "interacting"
    same(outcome(mine["edges"]._cpp_edge_meet, name, mine[operand], counts, negate),  # noqa: SLF001
         outcome(ref_meet, base["edges"], name, base[operand], counts, negate))


@pytest.mark.parametrize("operand", ["poly", "poly_edges"])
@pytest.mark.parametrize("wide", [False, True])
def test_cpp_edge_meet_of_a_region_past_int32_goes_to_the_interface(tmp_path, monkeypatch, operand, wide):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    if wide:
        monkeypatch.setattr(filters, "fits_int32", lambda _region: False)
    same(outcome(mine["edges"]._cpp_edge_meet, "interacting", mine[operand], (), False),  # noqa: SLF001
         outcome(ref_meet, base["edges"], "interacting", base[operand], (), False))


def test_cpp_edge_meet_splits_the_edges_by_the_argument(tmp_path):
    layers = world(tmp_path, "m")
    meets = layers["edges"]._cpp_edge_meet("interacting", layers["poly"], (), False)  # noqa: SLF001
    apart = layers["edges"]._cpp_edge_meet("not_interacting", layers["poly"], (), True)  # noqa: SLF001
    assert 0 < meets.size and 0 < apart.size


# ------------------------------------------------- PY101 review note: refusal code 0

class ZeroRefusal:
    """A region whose sizer returns no answer and no reason."""

    def sized(self, _dx, _dy, _mode):
        return None, 0


def test_a_sizer_refusal_without_a_reason_counts_as_unknown(monkeypatch):
    from davinci import _cppcmds

    monkeypatch.setattr(_cppcmds, "_held_region", lambda _layer: ZeroRefusal())
    before = Counter(filters.SIZE_REFUSALS)
    assert filters._shrunk_from_held(object(), -4, -4, 3) is None  # noqa: SLF001
    after = Counter(filters.SIZE_REFUSALS)
    after.subtract(before)
    assert {k: v for k, v in after.items() if v} == {"unknown": 1}
