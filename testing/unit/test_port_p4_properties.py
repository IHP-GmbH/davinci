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
"""Copied distance-marker properties compared with the preserved flat body.

The preserved flat body's answers on the flat twins are frozen in
``data/frozen/test_port_p4_properties.json`` (see ``_frozen``); each test
also asks the native engine the same question on the twin, which must
give the same frozen answer.
"""

import numpy as np
import pytest

import davinci
from _frozen import Frozen, comparable
from davinci import cpproute
from davinci.layer import Layer
from davinci.settings import settings

from test_cpproute_netdist import _nets, scene_gds

FROZEN = Frozen(__file__)


def _twin_answer(request, ask):
    """The flat twin's native answer, held to the frozen body answer.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Keys the frozen answer.
    ask : callable
        Computes the answer on the flat twin; it must not fall back.

    Returns
    -------
    object
        The frozen answer, in comparable form.
    """
    before = cpproute.route_counts()["fallback"]
    got, want = FROZEN.expect(request, ask())
    assert cpproute.route_counts()["fallback"] == before
    assert got == want
    return want


@pytest.fixture(autouse=True)
def execution_settings():
    """Restore route, device and hierarchy settings after each comparison."""
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device = "cpu"
    settings.flat_ratio_force_flattening = 0.999999
    yield
    settings.device, settings.flat_ratio_force_flattening = before


@pytest.fixture(scope="module", params=("flat", "hier"))
def connected(request, tmp_path_factory):
    """Flat and reused hierarchical nets with touching and shielding cases."""
    path = tmp_path_factory.mktemp("copied-nets") / "scene.gds"
    path.write_bytes(scene_gds(request.param))
    return str(path)


def _flat_oracle(layer):
    """Read extraction-owned projected rings into the preserved flat interface."""
    from davinci.cppnets import net_region

    x, y, sizes, nets = net_region(layer)._rings()
    result = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes, layout=layer._layout)
    result._register(layer._layout.store, is_original=False)
    result._net = nets
    return result


def _markers(layer):
    """Preserve directed edges, symmetry and exact integer marker nets."""
    a = layer.edge_pair_array
    columns = [np.asarray(getattr(a, n)) for n in
               ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")]
    rows = []
    for k, label in enumerate(np.asarray(layer.net_ids)):
        first, second = tuple(int(c[k]) for c in columns[:4]), tuple(int(c[k]) for c in columns[4:])
        symmetric = bool(a.symmetric[k])
        if symmetric and second < first:
            first, second = second, first
        rows.append((first, second, symmetric, int(label)))
    return sorted(rows)


_FORMS = [(name, mode) for name in ("space", "isolated", "separation", "overlap", "enclosing", "enclosed")
          for mode in (None, "eq", "ne")] + [("width", None), ("notch", None)]


@pytest.mark.parametrize("name,mode", _FORMS)
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
def test_copied_marker_properties(request, connected, name, mode, metric, monkeypatch):
    """Every facing relation copies subject nets in C++ on both input forms."""
    from davinci.cpproute import CppLayer

    found = _nets(connected)
    mine, other = found["a"], found["b"]
    ref, partner = _flat_oracle(mine), _flat_oracle(other)
    props = davinci.props_copy
    if mode is not None:
        props = getattr(davinci, "props_" + mode) + props

    def call(a, b):
        args = (b, 0.5) if name in ("separation", "overlap", "enclosing", "enclosed") else (0.5,)
        return getattr(a, name)(*args, metric=metric, prop_constraint=props)

    expected = _twin_answer(request, lambda: _markers(call(ref, partner)))

    def refused(*args, **kwargs):
        raise AssertionError("copied-property check used the preserved body")

    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    got = call(mine, other)
    assert comparable(_markers(got)) == expected
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert got._net_frame is None


@pytest.mark.parametrize("constraint", ("props_eq", "props_ne"))
def test_copy_duplicates_only_different_net_symmetric_pairs(connected, constraint):
    """A same-net pair appears once; a different-net symmetric pair twice."""
    layer = _nets(connected)["a"]
    plain = layer.space(0.5, getattr(davinci, constraint))
    copied = layer.space(0.5, getattr(davinci, constraint) + davinci.props_copy)
    assert copied.size == plain.size * (2 if constraint == "props_ne" else 1)
    assert copied.size > 0


@pytest.mark.parametrize("name", ("separation", "overlap", "enclosing", "enclosed"))
@pytest.mark.parametrize("whole", (False, True))
def test_copy_with_rectangle_filter(request, connected, name, whole):
    """The rectangle filter compacts coordinates and net labels together."""
    found = _nets(connected)
    ref, partner = _flat_oracle(found["a"]), _flat_oracle(found["b"])
    props = davinci.props_ne + davinci.props_copy
    expected = _twin_answer(request, lambda: _markers(
        getattr(ref, name)(partner, 0.5, props, davinci.two_sides_allowed, whole_edges=whole)))
    before = cpproute.route_counts()
    result = getattr(found["a"], name)(found["b"], 0.5, props, davinci.two_sides_allowed, whole_edges=whole)
    assert comparable(_markers(result)) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("different", (False, True))
def test_flat_derived_copy_preserves_large_net_ids(request, connected, different):
    """Flat carriers copy integer labels beyond exact floating-point range."""
    found = _nets(connected)
    layer = _flat_oracle(found["a"])
    layer._net = np.array([(1 << 60) + 1 + (int(label) if different else 0)
                           for label in layer._net], dtype=np.int64)
    before = cpproute.route_counts()
    _twin_answer(request, lambda: _markers(layer.space(0.5, davinci.props_copy)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("name,mode", _FORMS)
def test_equality_with_copied_properties(request, connected, name, mode):
    """Two-bound expressions preserve the copied pair reader's edge multiset."""
    from test_cpproute_distance import _rows

    found = _nets(connected)
    ref, partner = _flat_oracle(found["a"]), _flat_oracle(found["b"])
    props = davinci.props_copy if mode is None else getattr(davinci, "props_" + mode) + davinci.props_copy

    def call(a, b):
        other = b if name in ("separation", "overlap", "enclosing", "enclosed") else None
        return a.drc(davinci.drcexpr.CheckExpr(name, other, (props,)) == 0.5)

    expected = _twin_answer(request, lambda: _rows(call(ref, partner)))
    before = cpproute.route_counts()
    assert comparable(_rows(call(found["a"], found["b"]))) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.fixture(scope="module")
def top_net_scene(tmp_path_factory):
    """One top-connected net reused through arrays and every orthogonal turn."""
    import _gdsgen as g

    def box(x0, y0, x1, y1):
        return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]

    leaves = g.structure("WIRE0", g.boundary(1, 0, box(0, 0, 200, 3000)))
    leaves += g.structure("WIRE1", g.boundary(1, 0, box(0, 0, 200, 3000)))
    mids = g.structure("MID0", g.aref("WIRE0", 0, 0, 2, 2, 600, 4000))
    mids += g.structure("MID1", g.aref("WIRE1", 0, 0, 2, 2, 600, 4000))
    nest = g.structure("NEST", g.sref("MID0", 0, 0) + g.sref("MID1", 1200, 0))
    top = b""
    for i, (quarter, mirror) in enumerate((q, m) for q in range(4) for m in (False, True)):
        dx = i * 20000
        top += g.sref("NEST", dx, 0, angle=quarter * 90, reflect=mirror)
    top += g.boundary(2, 0, box(-10000, -10000, 160000, 10000))
    path = tmp_path_factory.mktemp("top-net-carriers") / "scene.gds"
    path.write_bytes(g.library(leaves + mids + nest + g.structure("TOP", top)))
    return str(path)


def _top_nets(path):
    """Extract a top-resolved label while retaining deep stored wire rows."""
    layout = davinci.Layout(path)
    wires, strap = (layout.read_layer(n, 0) for n in (1, 2))
    conn = layout.connectivity()
    conn.connect(wires, strap)
    return conn.nets(wires)


@pytest.mark.parametrize("derive", ("select", "merged"))
@pytest.mark.parametrize("name,mode", [
    (name, mode) for name in ("space", "isolated", "separation", "overlap", "enclosing", "enclosed")
    for mode in ("eq", "ne", "copy")] + [("width", "copy"), ("notch", "copy")])
@pytest.mark.parametrize("comparison", (False, True))
def test_deep_derived_top_net_checks(request, top_net_scene, derive, name, mode, comparison, monkeypatch):
    """Derived net carriers retain exact checks after native selection or merge."""
    from davinci import flatness
    from davinci.cpproute import CppLayer
    from davinci.cppnets import net_region
    from test_cpproute_distance import _rows

    original = _top_nets(top_net_scene)
    reference = _flat_oracle(original)
    layer = original.select(list(range(original.size))) if derive == "select" else original.merged()
    assert net_region(layer) is None
    assert not flatness._is_flat_already(layer)
    assert not flatness._all_in_top(layer)
    assert layer.net_ids is not None
    props = davinci.props_copy if mode == "copy" else getattr(davinci, "props_" + mode)

    def call(a):
        if comparison:
            other = None if name in ("width", "notch", "space", "isolated") else a
            return a.drc(davinci.drcexpr.CheckExpr(name, other, (props,)) == 0.5)
        args = (0.5,) if name in ("width", "notch", "space", "isolated") else (a, 0.5)
        return getattr(a, name)(*args, prop_constraint=props)

    read = _markers if mode == "copy" and not comparison else _rows
    expected = _twin_answer(request, lambda: read(call(reference)))

    def refused(*args, **kwargs):
        raise AssertionError("top-resolved distance check used the preserved body")

    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    result = call(layer)
    assert comparable(read(result)) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("labels,frames,top,want", [
    ([], [], 0, True), ([0, 1, 1], [3, 3], 3, True),
    ([0, 1], [3, 4], 3, False), ([-1], [3], 3, False),
    ([1 << 60], [3], 3, False), ([2], [3], 3, False)])
def test_top_net_proof_refuses_local_or_unmapped_labels(labels, frames, top, want):
    """Only valid labels resolved in the actual top may use global projection."""
    from davinci import _kernel

    assert _kernel.port_p4_top_nets(np.array(labels, dtype=np.int64),
                                    np.array(frames, dtype=np.int64), top) is want


@pytest.mark.parametrize("name", ("width", "space", "notch", "isolated", "separation", "overlap", "enclosing", "enclosed"))
@pytest.mark.parametrize("options", [
    {"metric": "projection", "projection_limits": (0.2, 1.0)},
    {"metric": "square", "projection_limits": (0.1, None), "whole_edges": True},
    {"angle_limit": 135, "transparent": True, "zero_distance": "always"},
    {"whole_edges": True, "zero_distance": "never"}])
def test_copied_marker_option_combinations(request, connected, name, options):
    """Projection windows, shielding and zero-distance options keep copied labels aligned."""
    found = _nets(connected)
    ref, partner = _flat_oracle(found["a"]), _flat_oracle(found["b"])

    def call(a, b):
        args = (0.5,) if name in ("width", "notch", "space", "isolated") else (b, 0.5)
        return getattr(a, name)(*args, prop_constraint=davinci.props_copy, **options)

    expected = _twin_answer(request, lambda: _markers(call(ref, partner)))
    before = cpproute.route_counts()
    assert comparable(_markers(call(found["a"], found["b"]))) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
