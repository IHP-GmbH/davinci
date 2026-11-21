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
"""Ancestor-resolved net labels with a unique placed row owner."""

import math

import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.placement import host_plan
import _gdsgen as g
from _frozen import Frozen, plain
from test_cpproute_distance import _rows
from test_port_p4_local_nets import _call
import test_port_p4_properties as shared

execution_settings = shared.execution_settings
# The preserved bodies' answers on these scenes and on their independently
# placed flat twins, frozen (see _frozen): data/frozen/test_port_p4_ancestor_nets.json
FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


@pytest.fixture(scope="module", params=[
    (q, m, shape) for q in (0, 90, 180, 270) for m in (False, True)
    for shape in ("rectangle", "slope", "arbitrary", "curve", "hole", "large")])
def ancestor_scene(request, tmp_path_factory):
    """A unique path below the net frame and nested arrays and mirrors above it."""
    q, mirror, shape = request.param
    rings = {
        "rectangle": [(0, 0), (0, 3000), (200, 3000), (200, 0)],
        "slope": [(0, 0), (2000, 2000), (2700, 1300), (700, -700)],
        "arbitrary": [(0, 1), (1101, 2899), (1699, 333), (1301, -301)],
        "curve": [(1000 + round(1000*math.cos(k*math.pi/16)),
                   1000 + round(1000*math.sin(k*math.pi/16))) for k in range(32)],
        "hole": [(0, 0), (0, 3000), (3000, 3000), (3000, 0), (0, 0),
                 (500, 500), (2500, 500), (2500, 2500), (500, 2500), (500, 500)],
        "large": [(0, 0), (0, 3001), (201, 3001), (201, 0)]}
    ring = rings[shape]
    step = max(x for x, _y in ring) - min(x for x, _y in ring) + 400
    body = b""
    for layer, shift in ((1, 0), (2, 101)):
        for offset in (0, step, 2*step):
            body += g.boundary(layer, 0, [(x+offset+shift, y+shift) for x, y in ring])
    leaf = g.structure("LEAF", body)
    chain = g.structure("CHAIN", g.sref("LEAF", 101, 203, angle=90, reflect=True))
    mid = g.structure("MID", g.sref("CHAIN", -301, 199))
    nest = g.structure("NEST", g.aref("MID", 200, 300, 2, 2, 3200, 12000))
    shift = (1 << 29) - 100000 if shape == "large" else 10000
    top = g.structure("TOP", g.sref("NEST", shift, -shift, angle=q, reflect=mirror)
                      + g.sref("NEST", shift+50000, -shift, angle=q, reflect=mirror))
    path = tmp_path_factory.mktemp("ancestor-net") / "scene.gds"
    path.write_bytes(g.library(leaf + chain + mid + nest + top))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(n, 0) for n in (1, 2))
    plan = host_plan(a._layout)
    owner = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    chain_cell = int(np.asarray(plan["s_parent"])[np.asarray(plan["s_ref_cell"]) == owner][0])
    frame = int(np.asarray(plan["s_parent"])[np.asarray(plan["s_ref_cell"]) == chain_cell][0])
    assert plan["_flat_multiplicity"][frame] == plan["_flat_multiplicity"][owner] == 8
    frames = np.array([frame, frame], dtype=np.int64)
    for layer in (a, b):
        layer._net = np.array([0, 0, 1], dtype=np.int64)
        layer._net_frame = frames
    return a.select([0, 1, 2]), b.select([0, 1, 2]), owner, (q, mirror, shift)


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
def test_ancestor_checks(request, ancestor_scene, name, mode, metric, monkeypatch):
    """A proved single lift preserves the deep oracle for every facing and metric."""
    from davinci.cpproute import CppLayer
    from davinci.cppnets import net_region

    a, b, _owner, _meta = ancestor_scene
    assert net_region(a) is None and net_region(b) is None
    constraint = getattr(davinci, "props_" + mode)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    before = cpproute.route_counts()
    assert _matches(request, _rows(_call(a, b, name, constraint, metric)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("selected", ([0], [2], []))
@pytest.mark.parametrize("mode", ("eq", "ne"))
def test_partial_ancestor_partner(request, ancestor_scene, selected, mode, monkeypatch):
    """The shared proof sees both operands, including partial and empty partners."""
    from davinci.cpproute import CppLayer

    a, b, _owner, _meta = ancestor_scene
    b = b.select(selected)
    constraint = getattr(davinci, "props_" + mode)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    before = cpproute.route_counts()
    assert _matches(request, _rows(a.sep(b, 0.5, constraint, whole_edges=True)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("sep", 0) == before["cpp"].get("sep", 0) + 1


def test_ancestor_proof_and_refusals(ancestor_scene):
    """Reject multiple paths, bypasses, cycles, missing labels and conflicting owners."""
    from davinci._port_p4_cmds import net_records

    a, b, owner, _meta = ancestor_scene
    plan = host_plan(a._layout)
    cols, partner = _kernel.port_p4_net_columns(a), _kernel.port_p4_net_columns(b)
    result = _kernel.port_p4_row_net_frames(plan, cols, a._net, a._net_frame, partner, b._net)
    assert np.asarray(result).tolist() == [owner, owner]
    assert a._net_frame.tolist() != [owner, owner]
    assert all(r is not None for r in net_records(a, b))
    assert net_records(a, b, copy_props=True) == (None, None)
    for frame in (-1, plan["n_cells"]):
        assert _kernel.port_p4_row_net_frames(plan, cols, a._net, np.full(2, frame)) is None
    assert _kernel.port_p4_row_net_frames(plan, cols, np.full(3, -1), a._net_frame) is None
    assert _kernel.port_p4_row_net_frames(plan, cols, np.full(3, 2), a._net_frame) is None
    changed = list(partner)
    changed[3] = np.full(3, plan["ident"][a._net_frame[0]], dtype=np.int64)
    assert _kernel.port_p4_row_net_frames(plan, cols, a._net, a._net_frame, changed, b._net) is None
    # Reparenting the unique leaf path to itself cannot pass the bounded climb.
    cyclic = dict(plan)
    cyclic["s_parent"] = np.asarray(plan["s_parent"], dtype=np.int64).copy()
    cyclic["s_parent"][np.asarray(plan["s_ref_cell"]) == owner] = owner
    assert _kernel.port_p4_row_net_frames(cyclic, cols, a._net, a._net_frame) is None
    duplicated = dict(plan)
    for key in ("s_parent", "s_ref_cell", "s_ref_ct", "s_dx", "s_dy"):
        duplicated[key] = np.concatenate((plan[key], np.asarray(plan[key])[np.asarray(plan["s_ref_cell"]) == owner]))
    assert _kernel.port_p4_row_net_frames(duplicated, cols, a._net, a._net_frame) is None


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
def test_ancestor_equality(request, ancestor_scene, name, mode, monkeypatch):
    """Two scans share the proved labels in exact-distance expressions."""
    from davinci.cpproute import CppLayer

    a, b, _owner, meta = ancestor_scene
    ref, partner = _placed_flat(a, meta), _placed_flat(b, meta)
    constraint = getattr(davinci, "props_" + mode)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    # The frozen answer is the original flat body's on independently placed
    # flat rings; the native answer on those rings must equal it too.
    expected = plain(_rows(_call(ref, partner, name, constraint, "euclidian", "eq")))
    assert _matches(request, expected)
    before = cpproute.route_counts()
    assert plain(_rows(_call(a, b, name, constraint, "euclidian", "eq"))) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.fixture(scope="module", params=[(q, m) for q in (0, 90, 180, 270) for m in (False, True)])
def multi_owner_scene(request, tmp_path_factory):
    """Two row-owning cells with disjoint labels and arrays above their junction."""
    q, mirror = request.param
    ring = [(0, 1), (0, 3001), (200, 3001), (200, 1)]
    body = b""
    for layer, shift in ((1, 0), (2, 101)):
        for offset in (0, 600):
            body += g.boundary(layer, 0, [(x+offset+shift, y+shift) for x, y in ring])
    left, right = g.structure("LEFT", body), g.structure("RIGHT", body)
    mid = g.structure("MID", g.sref("LEFT", 0, 0) + g.sref("RIGHT", 1200, 0))
    nest = g.structure("NEST", g.aref("MID", 100, 200, 2, 2, 2400, 4000))
    top = g.structure("TOP", g.sref("NEST", 10000, 15000, angle=q, reflect=mirror))
    path = tmp_path_factory.mktemp("multi-owner-nets") / "scene.gds"
    path.write_bytes(g.library(left + right + mid + nest + top))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(n, 0) for n in (1, 2))
    plan = host_plan(a._layout)
    owner = np.asarray(plan["cell_of"])[np.asarray(a.polygon_array.cell_trans_id)]
    cells = np.unique(owner)
    assert cells.size == 2
    frames = np.array(cells, dtype=np.int64)
    for layer in (a, b):
        owned = np.asarray(plan["cell_of"])[np.asarray(layer.polygon_array.cell_trans_id)]
        layer._net = np.searchsorted(cells, owned).astype(np.int64)
        layer._net_frame = frames
    return a.select(list(range(a.size))), b.select(list(range(b.size))), (q, mirror)


@pytest.mark.parametrize("tables", ("missing", "one_missing", "different"))
@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
def test_multi_owner_unshared_nets(request, multi_owner_scene, tables, name, mode, metric, monkeypatch):
    """Absent namespaces are admissible when each label still has one shared owner."""
    from davinci.cpproute import CppLayer

    a, b, _meta = multi_owner_scene
    a, b = a.select(list(range(a.size))), b.select(list(range(b.size)))
    if tables == "different":
        b._net_frame = b._net_frame.copy()
    else:
        a._net_frame = None
        if tables == "missing":
            b._net_frame = None
    constraint = getattr(davinci, "props_" + mode)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    before = cpproute.route_counts()
    assert _matches(request, _rows(_call(a, b, name, constraint, metric)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


def test_multi_owner_proof(multi_owner_scene):
    """Pairwise owner conflicts decline even when the individual operands pass."""
    a, b, _meta = multi_owner_scene
    plan = host_plan(a._layout)
    cols, partner = _kernel.port_p4_net_columns(a), _kernel.port_p4_net_columns(b)
    assert _kernel.port_p4_local_scope(plan, cols, a._net, partner, b._net) == (-2, 2)
    # Each one-cell subset is unambiguous alone; combined they conflict.
    left, right = a.select([0]), b.select([b.size-1])
    left._net = right._net = np.zeros(1, dtype=np.int64)
    lc, rc = _kernel.port_p4_net_columns(left), _kernel.port_p4_net_columns(right)
    assert _kernel.port_p4_local_scope(plan, lc, left._net) is not None
    assert _kernel.port_p4_local_scope(plan, rc, right._net) is not None
    assert _kernel.port_p4_local_scope(plan, lc, left._net, rc, right._net) is None


def _placed_flat(layer, meta):
    """Independently place the fixture's rings and per-image labels for a flat oracle."""
    from davinci.layer import Layer

    q, mirror, shift = meta
    x, y, sizes, _offsets = layer._host_row_vertices()
    starts = np.concatenate(([0], np.cumsum(sizes)))
    rings, labels = [], []
    placements = ((extra, c, r) for extra in (0, 50000) for c in (0, 1) for r in (0, 1))
    for image, (extra, col, row) in enumerate(placements):
        for j, label in enumerate((0, 0, 1)):
            ring = []
            for vx, vy in zip(x[starts[j]:starts[j+1]], y[starts[j]:starts[j+1]]):
                # The two single placements below MID and its array placement.
                vx, vy = int(vy) + 3200*col, int(vx) + 702 + 12000*row
                if mirror:
                    vy = -vy
                vx, vy = {0: (vx, vy), 90: (-vy, vx), 180: (-vx, -vy), 270: (vy, -vx)}[q]
                ring.append((vx+shift+extra, vy-shift))
            if not mirror:
                ring.reverse()
            rings.append(ring)
            labels.append(2*image + label)
    cols = np.array([v for ring in rings for v in ring], dtype=np.int64).T
    result = Layer.from_vertices(layer.layer, 0, *cols, np.array([len(r) for r in rings]), layout=layer._layout)
    result._register(layer._layout.store, is_original=False)
    result._net = np.array(labels, dtype=np.int64)
    return result


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("comparison", (None, "eq"))
def test_ancestor_against_flat(request, ancestor_scene, name, comparison, monkeypatch):
    """The deep path and its flat counterpart match independently placed oracle rings."""
    from davinci.cpproute import CppLayer

    a, b, _owner, meta = ancestor_scene
    ref, partner = _placed_flat(a, meta), _placed_flat(b, meta)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    deep = _rows(_call(a, b, name, davinci.props_ne, "euclidian", comparison))
    assert _matches(request, deep)
    assert _rows(_call(ref, partner, name, davinci.props_ne, "euclidian", comparison)) == deep
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 2


def _multi_flat(layer, meta):
    """Place the two source cells independently, including their common array images."""
    from davinci.layer import Layer

    q, mirror = meta
    x, y, sizes, _offsets = layer._host_row_vertices()
    starts = np.concatenate(([0], np.cumsum(sizes)))
    rings, labels = [], []
    for image, (col, row) in enumerate((c, r) for c in (0, 1) for r in (0, 1)):
        for j, label in enumerate(layer._net):
            ring = []
            for vx, vy in zip(x[starts[j]:starts[j+1]], y[starts[j]:starts[j+1]]):
                vx, vy = int(vx) + int(label)*1200 + 100 + 2400*col, int(vy) + 200 + 4000*row
                if mirror:
                    vy = -vy
                vx, vy = {0: (vx, vy), 90: (-vy, vx), 180: (-vx, -vy), 270: (vy, -vx)}[q]
                ring.append((vx+10000, vy+15000))
            if mirror:
                ring.reverse()
            rings.append(ring)
            labels.append(2*image + label)
    cols = np.array([v for ring in rings for v in ring], dtype=np.int64).T
    result = Layer.from_vertices(layer.layer, 0, *cols, np.array([len(r) for r in rings]), layout=layer._layout)
    result._register(layer._layout.store, is_original=False)
    result._net = np.array(labels, dtype=np.int64)
    return result


@pytest.mark.parametrize("selected", ([0], [3], []))
@pytest.mark.parametrize("comparison", (None, "eq"))
def test_multi_partial_and_equality(request, multi_owner_scene, selected, comparison, monkeypatch):
    """Multiple owners retain shared identity under sparse and empty operand references."""
    from davinci.cpproute import CppLayer

    a, b, meta = multi_owner_scene
    a, b = a.select(list(range(a.size))), b.select(list(range(b.size)))
    ref, partner = _multi_flat(a, meta), _multi_flat(b, meta)
    partner = partner.select([copy*b.size+j for copy in range(4) for j in selected])
    b = b.select(selected)
    a._net_frame = b._net_frame = None
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    if not selected and comparison:
        # two positive scans on the flat twin prove the empty equality answer
        assert _rows(ref.separation(partner, 0.4, davinci.props_ne)) == []
        assert _rows(ref.separation(partner, 0.401, davinci.props_ne)) == []
    else:
        # the frozen answer is the flat body's on the independently placed twin
        expected = plain(_rows(_call(ref, partner, "separation", davinci.props_ne, "euclidian", comparison)))
        assert _matches(request, expected)
    before = cpproute.route_counts()
    got = _rows(_call(a, b, "separation", davinci.props_ne, "euclidian", comparison))
    assert plain(got) == ([] if not selected and comparison else expected)
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("separation", 0) == before["cpp"].get("separation", 0) + 1


@pytest.mark.parametrize("options", [
    {"whole_edges": True, "zero_distance": "always"},
    {"projection_limits": (0.2, 2.0), "transparent": True, "angle_limit": 135}])
def test_mixed_ancestor_options(request, ancestor_scene, options, monkeypatch):
    """Singleton and reused labels coexist without changing option handling."""
    from davinci.cpproute import CppLayer

    a, b, _owner, _meta = ancestor_scene
    a, b = a.select([0, 1, 2]), b.select([0, 1, 2])
    frames = a._net_frame.copy()
    frames[0] = host_plan(a._layout)["top"]
    a._net_frame = b._net_frame = frames
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(a.separation(b, 0.5, davinci.props_eq, **options)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("separation", 0) == before["cpp"].get("separation", 0) + 1
