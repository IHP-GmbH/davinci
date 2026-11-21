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
"""Local net identities on reused rows, compared with the preserved deep body.

The preserved body's answers on these scenes are frozen in
``data/frozen/test_port_p4_local_nets.json`` (see ``_frozen``).
"""

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from davinci import cpproute
import _gdsgen as g
import test_port_p4_properties as shared

execution_settings = shared.execution_settings
FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


@pytest.fixture(scope="module", params=[(q, m) for q in (0, 90, 180, 270) for m in (False, True)])
def local_scene(request, tmp_path_factory):
    """Three-level repeated local nets with arrays and nested oriented placements."""
    q, mirror = request.param
    body = b""
    for layer, grow in ((1, 0), (2, 100)):
        for x in (0, 600, 1200):
            body += g.boundary(layer, 0, [(x-grow, -grow), (x-grow, 3000+grow),
                                          (x+200+grow, 3000+grow), (x+200+grow, -grow)])
    leaf = g.structure("LEAF", body)
    mid = g.structure("MID", g.aref("LEAF", 100, 200, 2, 2, 1800, 4000))
    nest = g.structure("NEST", g.sref("MID", -100, 200))
    top = g.structure("TOP", g.sref("NEST", 10000, 15000, angle=q, reflect=mirror)
                      + g.sref("NEST", 30000, 15000, angle=q, reflect=mirror))
    path = tmp_path_factory.mktemp("reused-local-nets") / "scene.gds"
    path.write_bytes(g.library(leaf + mid + nest + top))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(n, 0) for n in (1, 2))
    from davinci.placement import host_plan

    plan = host_plan(a._layout)
    cell = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    assert plan["_flat_multiplicity"][cell] == 8
    frames = np.full(2, cell, dtype=np.int64)
    for layer in (a, b):
        layer._net = np.array([0, 0, 1], dtype=np.int64)
        layer._net_frame = frames
    return a.select([0, 1, 2]), b.select([0, 1, 2]), q, mirror


def _call(a, b, name, constraint, metric, comparison=None, **options):
    """The same distance call for both routes and both argument spellings."""
    other = b if name in ("separation", "enclosed", "enclosing", "overlap") else None
    if comparison is not None:
        expr = davinci.drcexpr.CheckExpr(name, other, (constraint,), {"metric": metric, **options})
        return a.drc(expr == 0.4 if comparison == "eq" else expr != 0.4)
    args = (0.5,) if other is None else (other, 0.5)
    return getattr(a, name)(*args, prop_constraint=constraint, metric=metric, **options)


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
def test_reused_local_checks(request, local_scene, name, mode, metric, monkeypatch):
    """Local images compare as separate nets while both operands agree on identity."""
    from davinci.cpproute import CppLayer
    from davinci.cppnets import net_region
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    assert net_region(a) is None and net_region(b) is None
    assert a._net_frame is b._net_frame
    constraint = getattr(davinci, "props_" + mode)

    def refused(*args, **kwargs):
        raise AssertionError("reused local labels used a Python check fallback")

    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    assert _matches(request, _rows(_call(a, b, name, constraint, metric)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("options", [
    {"whole_edges": True}, {"projection_limits": (0.2, 2.0)},
    {"transparent": True, "angle_limit": 135}, {"zero_distance": "always"}])
def test_reused_options(request, local_scene, mode, options, monkeypatch):
    """Net qualification also applies to shields, clipping and whole-edge output."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(_call(a, b, "space", constraint, "euclidian", **options)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]


def test_shared_projection_and_refusals(local_scene):
    """References share keys; unknown, ancestor and missing frames decline."""
    from davinci import _kernel
    from davinci._port_p4_cmds import net_records
    from davinci.placement import host_plan

    a, b, _q, _mirror = local_scene
    mine, theirs = net_records(a, b)
    ar, an = mine.merged(1 << 16)
    br, bn = theirs.merged(2 << 16)
    assert ar.count() == br.count() == 24
    assert sorted(an.tolist()) == sorted(bn.tolist())
    assert np.unique(an).size == 16
    columns = _kernel.port_p4_net_columns(a)
    plan = host_plan(a._layout)
    with pytest.raises(RuntimeError, match="projection budget"):
        _kernel.port_p4_local_net_rings(plan, columns, a._net, a._net_frame, 1)
    invalid = a._net_frame.copy()
    invalid[:] = -1
    with pytest.raises(ValueError, match="resolution frame"):
        _kernel.port_p4_local_net_rings(plan, columns, a._net, invalid, 1 << 20)
    missing = a.select([0, 1])
    missing._net_frame = None
    assert all(record is not None for record in net_records(missing, b))
    independent = b.select([0, 1, 2])
    independent._net_frame = b._net_frame.copy()
    assert all(record is not None for record in net_records(a, independent))


def _flat_reference(layer, q, mirror):
    """Build the fixture's placed rings and identities independently of projection."""
    from davinci.layer import Layer

    grow = 0 if layer.layer == 1 else 100
    rings, labels = [], []
    placements = ((dx, c, r) for dx in (10000, 30000) for c in (0, 1) for r in (0, 1))
    for copy, (dx, col, row) in enumerate(placements):
        for j, base in enumerate((0, 600, 1200)):
            ring = []
            for x, y in ((base-grow, -grow), (base-grow, 3000+grow),
                         (base+200+grow, 3000+grow), (base+200+grow, -grow)):
                x, y = x + col*1800, y + 400 + row*4000
                if mirror:
                    y = -y
                x, y = {0: (x, y), 90: (-y, x), 180: (-x, -y), 270: (y, -x)}[q]
                ring.append((x+dx, y+15000))
            rings.append(ring)
            labels.append(2*copy + (1 if j == 2 else 0))
    columns = np.asarray(rings, dtype=np.int64).reshape(-1, 2).T
    result = Layer.from_vertices(layer.layer, 0, *columns, np.full(len(rings), 4, dtype=np.int64),
                                 layout=layer._layout)
    result._register(layer._layout.store, is_original=False)
    result._net = np.asarray(labels, dtype=np.int64)
    return result


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("comparison", (None, "eq"))
def test_flat_and_two_bound_local_nets(request, local_scene, name, comparison, monkeypatch):
    """Flat and deep checks match independently placed rings, including two bounds."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, q, mirror = local_scene
    ref, partner = _flat_reference(a, q, mirror), _flat_reference(b, q, mirror)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    before = cpproute.route_counts()
    deep = _rows(_call(a, b, name, davinci.props_ne, "euclidian", comparison))
    assert _matches(request, deep)
    assert _rows(_call(ref, partner, name, davinci.props_ne, "euclidian", comparison)) == deep
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 2


@pytest.mark.parametrize("selected", ([0], [1], [2], [0, 2], []))
def test_partial_local_references(request, local_scene, selected, monkeypatch):
    """Independent row subsets retain shared identities rather than reranking labels."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    b = b.select(selected)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    before = cpproute.route_counts()
    assert _matches(request, _rows(a.separation(b, 0.5, davinci.props_ne)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("separation", 0) == before["cpp"].get("separation", 0) + 1


def test_projection_identity_and_bounds(local_scene):
    """Reordered rows preserve keys; invalid ancestry and overflowing coordinates refuse."""
    from davinci import _kernel
    from davinci.placement import host_plan

    a, _b, _q, _mirror = local_scene
    plan = host_plan(a._layout)
    x, y, sizes, owners = _kernel.port_p4_net_columns(a)
    budget = 1 << 20
    original = _kernel.port_p4_local_net_rings(plan, (x, y, sizes, owners), a._net, a._net_frame, budget)
    # This bypasses the public reference-set interface deliberately: the
    # native reader must not depend on a column's first encountered row.
    order = [2, 0, 1]
    permuted = (np.asarray(x).reshape(3, 4)[order].ravel(), np.asarray(y).reshape(3, 4)[order].ravel(),
                np.asarray(sizes)[order], np.asarray(owners)[order])
    answer = _kernel.port_p4_local_net_rings(plan, permuted, np.asarray(a._net)[order], a._net_frame, budget)

    def rows(columns):
        """Read projected columns with their labels as an exact sorted multiset."""
        vx, vy, _sizes, labels = columns
        return sorted((tuple(zip(vx[k*4:k*4+4], vy[k*4:k*4+4])), int(label))
                      for k, label in enumerate(labels))
    assert rows(answer) == rows(original)
    invalid = a._net_frame.copy()
    cell = int(invalid[0])
    invalid[:] = next(c for c, n in enumerate(plan["_flat_multiplicity"]) if n > 1 and c != cell)
    with pytest.raises(ValueError, match="resolution frame"):
        _kernel.port_p4_local_net_rings(plan, (x, y, sizes, owners), a._net, invalid, budget)
    far = dict(plan)
    far["s_dx"] = np.asarray(plan["s_dx"], dtype=np.int64).copy()
    far["s_dx"][np.asarray(plan["s_parent"]) == plan["top"]] += np.iinfo(np.int32).max
    with pytest.raises(OverflowError, match="outside int32"):
        _kernel.port_p4_local_net_rings(far, (x, y, sizes, owners), a._net, a._net_frame, budget, narrow=True)


@pytest.fixture(scope="module", params=("slope", "arbitrary", "curve", "hole", "large"))
def shaped_scene(request, tmp_path_factory):
    """Small sloped, curved, holed and large-grid local carriers reused by arrays."""
    import math

    rings = {
        "slope": [(0, 0), (2000, 2000), (2700, 1300), (700, -700)],
        "arbitrary": [(0, 1), (1101, 2899), (1699, 333), (1301, -301)],
        "curve": [(1000 + round(1000*math.cos(k*math.pi/16)),
                   1000 + round(1000*math.sin(k*math.pi/16))) for k in range(32)],
        "hole": [(0, 0), (0, 3000), (3000, 3000), (3000, 0), (0, 0),
                 (500, 500), (2500, 500), (2500, 2500), (500, 2500), (500, 500)],
        "large": [(0, 0), (0, 3001), (201, 3001), (201, 0)]}
    ring = rings[request.param]
    pitch = max(x for x, _y in ring) - min(x for x, _y in ring) + 400
    leaf = g.structure("LEAF", g.boundary(1, 0, ring)
                       + g.boundary(2, 0, [(x+101, y+99) for x, y in ring]))
    mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, pitch, 5000))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    shift = (1 << 29) - 20000 if request.param == "large" else 10000
    top = g.structure("TOP", g.sref("NEST", shift, -shift, angle=90, reflect=True))
    path = tmp_path_factory.mktemp("shaped-local-nets") / "scene.gds"
    path.write_bytes(g.library(leaf + mid + nest + top))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(n, 0) for n in (1, 2))
    from davinci.placement import host_plan

    plan = host_plan(a._layout)
    cell = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    frames = np.array([cell], dtype=np.int64)
    for layer in (a, b):
        layer._net = np.zeros(layer.size, dtype=np.int64)
        layer._net_frame = frames
    return a.select(list(range(a.size))), b.select(list(range(b.size)))


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
def test_shaped_local_nets(request, shaped_scene, name, metric, mode, monkeypatch):
    """Nonrectangular local labels keep the preserved scanner's exact markers."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b = shaped_scene
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(_call(a, b, name, constraint, metric)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("tables", ("missing", "one_missing", "different"))
@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
def test_single_cell_without_shared_frames(request, local_scene, tables, name, mode, metric, monkeypatch):
    """Single-cell sources follow the preserved full-lift rule without shared tables."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    a, b = a.select([0, 1, 2]), b.select([0, 1, 2])
    if tables == "different":
        b._net_frame = b._net_frame.copy()
    else:
        a._net_frame = None
        if tables == "missing":
            b._net_frame = None
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(_call(a, b, name, constraint, metric)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("selected", ([0], [2], []))
@pytest.mark.parametrize("comparison", (False, True))
def test_shared_scope_with_partial_partner(request, local_scene, selected, comparison, monkeypatch):
    """Partial and empty partners share the same stride for sparse local labels."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, q, mirror = local_scene
    a, b = a.select([0, 1, 2]), b.select(selected)
    a._net_frame = b._net_frame = None
    # Two labels with wide gaps require a stride shared across operands,
    # even when the partner keeps only the smaller label.
    a._net = np.asarray(a._net, dtype=np.int64) * 9 + (1 << 58)
    b._net = np.asarray(b._net, dtype=np.int64) * 9 + (1 << 58)
    constraint = davinci.props_ne
    if comparison and not selected:
        # Two positive scans on the flat twin prove the empty equality
        # answer independently of the interval path.
        ref, partner = _flat_reference(local_scene[0], q, mirror), _flat_reference(local_scene[1], q, mirror)
        partner = partner.select([copy*3+j for copy in range(8) for j in selected])
        assert _rows(ref.separation(partner, 0.4, constraint)) == []
        assert _rows(ref.separation(partner, 0.401, constraint)) == []
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    if comparison:
        result = a.separation(b, 0.4, constraint, filtering_option="==")
    else:
        result = a.separation(b, 0.5, constraint)
    assert _matches(request, _rows(result))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("separation", 0) == before["cpp"].get("separation", 0) + 1


def test_scope_proof_declines_ambiguous_sources(local_scene):
    """Multiple owner cells, bad indices and unencodable labels fail the native proof."""
    from davinci import _kernel
    from davinci.placement import host_plan

    a, _b, _q, _mirror = local_scene
    plan = host_plan(a._layout)
    columns = list(_kernel.port_p4_net_columns(a))
    assert _kernel.port_p4_local_scope(plan, columns, a._net)[1] == 2
    assert _kernel.port_p4_local_scope(plan, columns, np.full(3, np.iinfo(np.int64).max)) is None
    assert _kernel.port_p4_local_scope(plan, columns, np.full(3, -1)) is None
    wide = np.full(3, 1 << 62, dtype=np.int64)
    cell, stride = _kernel.port_p4_local_scope(plan, columns, wide)
    with pytest.raises(OverflowError, match="label overflow"):
        _kernel.port_p4_local_net_rings(
            plan, columns, wide, None, 1 << 20, scope_cell=cell, label_stride=stride)
    original = np.asarray(columns[3], dtype=np.int64)
    changed = original.copy()
    changed[0] = plan["ident"][plan["top"]]
    columns[3] = changed
    assert _kernel.port_p4_local_scope(plan, columns, a._net) is None
    columns[3] = np.full(3, -1, dtype=np.int64)
    assert _kernel.port_p4_local_scope(plan, columns, a._net) is None


@pytest.fixture(scope="module", params=[
    (pitch, q, m) for pitch in (0, 100, 200) for q, m in ((0, False), (90, True))])
def contact_scene(request, tmp_path_factory):
    """Local net images coincide, overlap or abut after three nested placements."""
    pitch, q, mirror = request.param
    a = [(0, 0), (0, 3000), (200, 3000), (200, 0)]
    b = [(-100, -100), (-100, 3100), (300, 3100), (300, -100)]
    leaf = g.structure("LEAF", g.boundary(1, 0, a) + g.boundary(2, 0, b))
    mid = g.structure("MID", g.sref("LEAF", 0, 0) + g.sref("LEAF", pitch, 0))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    top = g.structure("TOP", g.sref("NEST", 1000, 2000, angle=q, reflect=mirror))
    path = tmp_path_factory.mktemp("contact-local-nets") / "scene.gds"
    path.write_bytes(g.library(leaf + mid + nest + top))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(n, 0) for n in (1, 2))
    from davinci.placement import host_plan

    plan = host_plan(a._layout)
    cell = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    frames = np.array([cell], dtype=np.int64)
    for layer in (a, b):
        layer._net = np.zeros(layer.size, dtype=np.int64)
        layer._net_frame = frames
    return a.select([0]), b.select([0])


@pytest.mark.parametrize("name", ("separation", "enclosed", "space", "enclosing", "overlap", "isolated"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
@pytest.mark.parametrize("metric", ("euclidian", "square", "projection"))
@pytest.mark.parametrize("frames", (True, False))
def test_contact_local_net_boundaries(request, contact_scene, name, mode, metric, frames, monkeypatch):
    """Different net images retain their boundaries even where their geometry meets."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b = contact_scene
    a, b = a.select([0]), b.select([0])
    if not frames:
        a._net_frame = b._net_frame = None
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(_call(a, b, name, constraint, metric, zero_distance="always")))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("mode", ("eq", "ne"))
def test_local_separation_alias(request, local_scene, mode, monkeypatch):
    """The short spelling and positional constraint reach the same native reader."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(a.sep(b, 0.5, constraint)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get("sep", 0) == before["cpp"].get("sep", 0) + 1


@pytest.mark.parametrize("name", ("separation", "enclosed", "enclosing", "overlap"))
@pytest.mark.parametrize("mode", ("eq", "ne"))
def test_singleton_tables_stay_independent(request, local_scene, name, mode, monkeypatch):
    """Singly placed frames still need a common namespace across two derived operands."""
    from davinci import _kernel
    from davinci.cpproute import CppLayer
    from davinci.cppnets import net_region
    from davinci.placement import host_plan
    from test_cpproute_distance import _rows

    a, b, _q, _mirror = local_scene
    a, b = a.select([0, 1, 2]), b.select([0, 1, 2])
    plan = host_plan(a._layout)
    for layer in (a, b):
        layer._net = np.zeros(3, dtype=np.int64)
        layer._net_frame = np.array([plan["top"]], dtype=np.int64)
        assert net_region(layer) is None
        assert _kernel.port_p4_singleton_nets(layer._net, layer._net_frame, plan["_flat_multiplicity"])
    assert a._net_frame is not b._net_frame
    constraint = getattr(davinci, "props_" + mode)
    before = cpproute.route_counts()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", lambda *a, **k: pytest.fail("unexpected fallback"))
    assert _matches(request, _rows(_call(a, b, name, constraint, "euclidian")))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
