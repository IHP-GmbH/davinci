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
"""The route's selector helpers: product layer, deep owner, square rows, held shrink, polygons, angles."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppfilters as filters, _kernel
from davinci._cppops import SIZE_MODES, _kind, _raw
from test_py2cpp_full_py042 import read, rectangle
from test_py2cpp_full_py048 import cpu, outcome  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host

TRIANGLE = [(0, 20), (0, 30), (10, 20)]


# ----------------------------------------------------- the 67173255 bodies, as the oracle

def ref_product_of(layer):
    from davinci._cpphier import HierCppLayer
    from davinci.cpproute import CppLayer

    get = object.__getattribute__
    if not isinstance(layer, CppLayer):
        return layer
    if isinstance(layer, HierCppLayer):
        if get(layer, "_hbase") is None or get(layer, "_hrows") is not None \
                or get(layer, "_hjoin") is not None:
            return None
        return get(layer, "_hbase")
    return get(layer, "_source")


def ref_deep_clean_owner(layer):
    source = ref_product_of(layer)
    if source is None:
        return None
    get = object.__getattribute__
    if get(source, "_lay_type") != "polygon" or _raw(source):
        return None
    if not getattr(source, "_deep_rows", False) or not getattr(source, "_clean", False):
        return None
    return source


def ref_deep(layer, prefers_deep):
    try:
        if object.__getattribute__(layer, "_deep_rows"):
            return True
    except AttributeError:
        pass
    return object.__getattribute__(layer, "_lay_type") == "polygon" and prefers_deep(layer)


def ref_shrunk(layer, dx, dy, mode, held, from_held, merges_read, counter):
    if not from_held or min(dx, dy) >= 0 or max(dx, dy) > 0:
        return None
    region = held(layer)
    if region is None and merges_read and layer._is_read():  # noqa: SLF001
        try:
            region = layer._cpp_region()  # noqa: SLF001
        except NotImplementedError:
            return None
    if region is None:
        return None
    out, refusal = region.sized(dx, dy, mode)
    if out is None:
        counter[{1: "mixed_signs", 2: "coordinate_range", 3: "shrink_without_owners"}.get(refusal, "unknown")] += 1
    return out


def ref_polygons(layer, edges, fits):
    if _kind(layer) != "polygon" or _raw(layer):
        return None
    try:
        region = layer._cpp_region()  # noqa: SLF001
    except NotImplementedError:
        return None
    return None if edges and not fits(region) else region


def ref_angle(layer, name, args, negate):
    from davinci._cppops import edge_angle

    if _kind(layer) == "edge" and not _raw(layer):
        if len(args) == 1 and isinstance(args[0], str) \
                and args[0] in ("ortho", "diagonal", "diagonal_only"):
            edges = layer._cpp_edges()  # noqa: SLF001
            return layer._cpp_selection(name, edges, edges.with_angle_family(args[0], negate))  # noqa: SLF001
        selector = edge_angle(args)
        try:
            edges = None if selector is None else layer._cpp_edges()  # noqa: SLF001
        except NotImplementedError:
            edges = None
        if edges is None:
            return layer._cpp_fallback(name, *args)  # noqa: SLF001
        return layer._cpp_selection(name, edges, edges.with_angle(*selector, negate))  # noqa: SLF001
    hier = filters.hier_filter(layer, "_cpp_angle", (name, args, negate))
    if hier is not None:
        return hier
    return layer._p3_corners(args, negate)  # noqa: SLF001


def shown(value):
    """A comparable face of an answer: layers by type and size, regions by count and box."""
    if isinstance(value, _kernel.Region):
        return "region", int(value.count()), value.bbox()
    if hasattr(value, "size") and not isinstance(value, (int, np.ndarray)):
        return type(value).__name__, int(value.size)
    return value


def same(got, want):
    assert got[0] == want[0]
    if got[0] == "value":
        assert shown(got[1]) == shown(want[1]) and type(got[1]) is type(want[1])
    else:
        assert got[1] == want[1]


def scene(tmp_path, tag):
    """A fresh read of two rectangles and a triangle, and layers derived from it."""
    folder = tmp_path / tag
    folder.mkdir()
    _, layer = read(folder / "a.gds", [rectangle(), rectangle(30, 0, 40, 5), TRIANGLE])
    return layer


def derived(layer):
    return {"read": layer, "merged": layer.merged(), "sized": layer.sized(0.005), "area": layer.with_area(0, 1e6),
            "raw": layer.raw(), "edges": layer.to_edges()}


# The route layers among the derived ones: ``sized`` and ``raw`` answer plain product layers.
ROUTE_LAYERS = ["read", "merged", "area", "edges"]


def test_the_derived_layers_the_method_tests_use_are_route_layers(tmp_path):
    from davinci.cpproute import CppLayer

    layers = derived(scene(tmp_path, "m"))
    assert all(isinstance(layers[name], CppLayer) for name in ROUTE_LAYERS)
    assert not any(isinstance(layers[name], CppLayer) for name in ("sized", "raw"))


# ---------------------------------------------------------------- product_of / deep_clean_owner

@pytest.mark.parametrize("name", ["read", "merged", "sized", "area", "raw", "edges"])
def test_product_layer_of_a_route_layer(tmp_path, name):
    mine, base = derived(scene(tmp_path, "m")), derived(scene(tmp_path, "b"))
    got = outcome(filters.product_of, mine[name])
    want = outcome(ref_product_of, base[name])
    assert got[0] == want[0]
    if got[0] == "value":
        assert (got[1] is None) == (want[1] is None)
        assert type(got[1]) is type(want[1])
    assert outcome(filters.deep_clean_owner, mine[name])[0] == outcome(ref_deep_clean_owner, base[name])[0]


@pytest.mark.parametrize("thing", [None, 5, "text", object()])
def test_product_of_a_non_layer_is_the_object(thing):
    assert filters.product_of(thing) is thing and ref_product_of(thing) is thing


def stub(lay_type="polygon", deep=True, clean=True, raw=False, props=None, net=None):
    values = {"_lay_type": lay_type, "_raw": raw, "_props": props, "_net": net}
    if deep is not None:
        values["_deep_rows"] = deep
    if clean is not None:
        values["_clean"] = clean
    return SimpleNamespace(**values)


STUBS = [stub(), stub(deep=False), stub(clean=False), stub(deep=None), stub(clean=None), stub("edge"),
         stub("polygon_ref"), stub(raw=True), stub(props=1), stub(net=2), stub(deep=None, clean=None)]


@pytest.mark.parametrize("index", range(len(STUBS)))
def test_deep_clean_owner_reads_the_marks_of_its_source(index):
    source = STUBS[index]
    got, want = outcome(filters.deep_clean_owner, source), outcome(ref_deep_clean_owner, source)
    assert got[0] == want[0] and (got[1] is source) == (want[1] is source)
    if index == 0:
        assert got[1] is source          # the one stub that is a clean deep polygon owner
    if index in (1, 2, 5, 7, 8, 9):
        assert got == ("value", None)


@pytest.mark.parametrize("index", range(len(STUBS)))
@pytest.mark.parametrize("prefers", [True, False])
def test_deep_follows_rows_then_the_products_dispatch(monkeypatch, index, prefers):
    from davinci import flatness

    seen = []

    def decide(layer):
        seen.append(layer)
        return prefers

    monkeypatch.setattr(flatness, "prefers_deep", decide)
    source = STUBS[index]
    got = outcome(filters._deep, source)  # noqa: SLF001
    calls = len(seen)
    seen.clear()
    want = outcome(ref_deep, source, decide)
    assert got == want and calls == len(seen)


def test_deep_of_a_stub_without_a_kind_raises_the_attribute_error():
    got, want = outcome(filters._deep, SimpleNamespace()), outcome(ref_deep, SimpleNamespace(), lambda layer: True)  # noqa: SLF001
    assert got[0] is AttributeError and got == want


# ------------------------------------------------------------------------- square rows

def ring_stream(rings):
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    return x, y, np.array([len(ring) for ring in rings], dtype=np.int64)


SQUARE_CASES = [
    ([(0, 0), (0, 5), (5, 5), (5, 0)], True),
    ([(0, 0), (5, 0), (5, 5), (0, 5)], True),                    # starts on a horizontal side
    ([(0, 0), (0, 5), (7, 5), (7, 0)], False),                   # a rectangle
    ([(3, 3), (3, 3), (3, 3), (3, 3)], True),                    # a degenerate box: 0 == 0
    ([(0, 0), (0, 2), (0, 5), (5, 5), (5, 0)], False),           # a collinear fifth vertex
    ([(0, 0), (0, 5), (5, 0)], False),
    ([(0, 5), (5, 0), (10, 5), (5, 10)], False),                 # a diamond
    ([(0, 0), (0, 5), (5, 6), (5, 0)], False),
]


def test_square_rows_pin_the_ring_test():
    x, y, sizes = ring_stream([ring for ring, _ in SQUARE_CASES])
    got = filters.square_rows(x, y, sizes)
    assert got.dtype == np.bool_ and got.tolist() == [flag for _, flag in SQUARE_CASES]


def test_square_rows_of_an_empty_stream():
    empty = np.zeros(0, dtype=np.int64)
    got = filters.square_rows(empty, empty, empty)
    assert got.shape == (0,) and got.dtype == np.bool_


def test_square_rows_keep_the_order_of_many_rings():
    cases = SQUARE_CASES * 25
    got = filters.square_rows(*ring_stream([ring for ring, _ in cases]))
    assert got.tolist() == [flag for _, flag in cases]


# ----------------------------------------------------------------------- held shrink

class StubRegion:
    def __init__(self, refusal):
        self.refusal = refusal
        self.asked = []

    def sized(self, dx, dy, mode):
        self.asked.append((dx, dy, mode))
        return (None, self.refusal) if self.refusal else (("sized", dx, dy, mode), 0)


class StubLayer:
    def __init__(self, read=True, region=None, error=None):
        self.read, self.region, self.error, self.merged = read, region, error, 0

    def _is_read(self):
        return self.read

    def _cpp_region(self):
        self.merged += 1
        if self.error:
            raise self.error
        return self.region


DELTAS = [(-5, -5), (0, 0), (5, 5), (-5, 0), (0, -5), (-5, 3), (3, -5), (0, 3)]


@pytest.mark.parametrize("dx,dy", DELTAS)
@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize("read_layer", [True, False])
@pytest.mark.parametrize("error", [None, NotImplementedError])
@pytest.mark.parametrize("from_held,merges_read", [(True, True), (True, False), (False, True)])
def test_shrunk_from_held_stub_branches(monkeypatch, dx, dy, held, read_layer, error, from_held, merges_read):
    from davinci import _cppcmds

    monkeypatch.setattr(filters, "_SHRINK_FROM_HELD", from_held)
    monkeypatch.setattr(filters, "_SHRINK_MERGES_READ", merges_read)
    live_region, base_region = StubRegion(0), StubRegion(0)
    live_layer = StubLayer(read_layer, live_region, error)
    base_layer = StubLayer(read_layer, base_region, error)
    monkeypatch.setattr(_cppcmds, "_held_region", lambda _layer: live_region if held else None)
    live = filters._shrunk_from_held(live_layer, dx, dy, 3)  # noqa: SLF001
    counter = Counter()
    base = ref_shrunk(base_layer, dx, dy, 3, lambda _layer: base_region if held else None,
                      from_held, merges_read, counter)
    assert live == base and not counter
    assert live_layer.merged == base_layer.merged and live_region.asked == base_region.asked
    if min(dx, dy) >= 0 or max(dx, dy) > 0 or not from_held:
        assert live is None and live_region.asked == []
    elif held:
        assert live == ("sized", dx, dy, 3)


@pytest.mark.parametrize("code,name", [(1, "mixed_signs"), (2, "coordinate_range"), (3, "shrink_without_owners"),
                                       (0, "unknown"), (9, "unknown")])
def test_shrunk_from_held_counts_each_refusal_by_name(monkeypatch, code, name):
    from davinci import _cppcmds

    region = StubRegion(code or 99)
    monkeypatch.setattr(_cppcmds, "_held_region", lambda _layer: region)
    before = Counter(filters.SIZE_REFUSALS)
    assert filters._shrunk_from_held(StubLayer(), -4, -4, 3) is None  # noqa: SLF001
    delta = Counter(filters.SIZE_REFUSALS)
    delta.subtract(before)
    want = Counter()
    ref_shrunk(StubLayer(), -4, -4, 3, lambda _layer: StubRegion(code or 99), True, True, want)
    assert {k: v for k, v in delta.items() if v} == dict(want) == {("unknown" if code in (0, 9) else name): 1}


@pytest.mark.parametrize("dx,dy,mode", [(-2, -2, "square_limit"), (-2, -2, "octagon_limit"), (0, 0, "square_limit"),
                                        (3, 3, "square_limit"), (-2, 0, "square_limit")])
def test_shrunk_from_held_of_a_real_read_matches_the_base(tmp_path, dx, dy, mode):
    code = SIZE_MODES[mode]
    live_layer, base_layer = scene(tmp_path, "m"), scene(tmp_path, "b")
    got = filters._shrunk_from_held(live_layer, dx, dy, code)  # noqa: SLF001
    counter = Counter()
    from davinci._cppcmds import _held_region

    want = ref_shrunk(base_layer, dx, dy, code, _held_region, True, True, counter)
    assert (got is None) == (want is None) and not counter
    if want is not None:
        assert shown(got) == shown(want)
    if min(dx, dy) >= 0 or max(dx, dy) > 0:
        assert got is None                        # only a shrink is sized from the held region
    if (dx, dy, mode) == (-2, -2, "square_limit"):
        assert got is not None and got.count() > 0


# ------------------------------------------------------------------------ _cpp_polygons

@pytest.mark.parametrize("name", ROUTE_LAYERS)
@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("fits", [True, False])
def test_cpp_polygons_matches_the_base(tmp_path, monkeypatch, name, edges, fits):
    mine, base = derived(scene(tmp_path, "m")), derived(scene(tmp_path, "b"))
    monkeypatch.setattr(filters, "fits_int32", lambda _region: fits)
    got = outcome(mine[name]._cpp_polygons, "with_area", edges)  # noqa: SLF001
    want = outcome(ref_polygons, base[name], edges, lambda _region: fits)
    same(got, want)
    if name == "edges":
        assert got == ("value", None)             # an edge receiver is not answered here
    if name == "read":
        assert got[0] == "value" and (got[1] is None) == (edges and not fits)


def test_cpp_polygons_falls_back_when_the_region_is_not_ready(tmp_path, monkeypatch):
    layer = scene(tmp_path, "m")

    def refuse(_self):
        raise NotImplementedError("no region")

    monkeypatch.setattr(type(layer), "_cpp_region", refuse)
    assert layer._cpp_polygons("with_area") is None  # noqa: SLF001
    assert ref_polygons(layer, False, lambda _region: True) is None


# ---------------------------------------------------------------------------- _cpp_angle

POLYGON_ANGLES = [(90,), (0, 45), (45, 90, "absolute"), ("ortho",), ("diagonal",), (0, 90, True), ("bogus",), ()]
EDGE_ANGLES = POLYGON_ANGLES + [(0,), (45,), (30,), (100,), ("diagonal_only",), (0, "absolute"), (0, 45, 7),
                                (-90, 90), (1, 2, 3, 4)]


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("args", EDGE_ANGLES, ids=repr)
@pytest.mark.parametrize("which", ["edges"])
def test_cpp_angle_of_edges_matches_the_base(tmp_path, which, args, negate):
    mine, base = derived(scene(tmp_path, "m"))[which], derived(scene(tmp_path, "b"))[which]
    same(outcome(mine._cpp_angle, "with_angle", args, negate),  # noqa: SLF001
         outcome(ref_angle, base, "with_angle", args, negate))


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("args", POLYGON_ANGLES, ids=repr)
@pytest.mark.parametrize("which", ["read", "merged", "area"])
def test_cpp_angle_of_polygons_matches_the_base(tmp_path, which, args, negate):
    mine, base = derived(scene(tmp_path, "m"))[which], derived(scene(tmp_path, "b"))[which]
    same(outcome(mine._cpp_angle, "with_angle", args, negate),  # noqa: SLF001
         outcome(ref_angle, base, "with_angle", args, negate))


def test_edge_with_angle_through_the_command_selects_the_axis_edges(tmp_path):
    edges = scene(tmp_path, "m").to_edges()
    assert edges.with_angle(0).size > 0 and edges.with_angle(90).size > 0
