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
"""Native distance labels for singly placed lower resolution frames.

The preserved body's answers are frozen in
``data/frozen/test_port_p4_singleton_nets.json`` (see ``_frozen``).
"""

import numpy as np
import pytest

import davinci
from _frozen import Frozen, comparable
from davinci import cpproute
import _gdsgen as g
import test_port_p4_properties as shared

execution_settings = shared.execution_settings
FROZEN = Frozen(__file__)


@pytest.fixture(scope="module", params=[(q, m) for q in (0, 90, 180, 270) for m in (False, True)])
def local_carriers(request, tmp_path_factory):
    """A lower-frame net placed once through three nested cells."""
    from davinci.layer import Layer
    from davinci.placement import host_plan

    q, mirror = request.param
    body = g.boundary(1, 0, [(0, 0), (0, 3000), (200, 3000), (200, 0)])
    body += g.boundary(1, 0, [(600, 0), (600, 3000), (800, 3000), (800, 0)])
    leaf = g.structure("LEAF", body)
    middle = g.structure("MID", g.sref("LEAF", 1000, 2000))
    nest = g.structure("NEST", g.sref("MID", -100, 200))
    top = g.structure("TOP", g.sref("NEST", 10000, 15000, angle=q, reflect=mirror))
    path = tmp_path_factory.mktemp("singleton-nets") / "scene.gds"
    path.write_bytes(g.library(leaf + middle + nest + top))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    plan = host_plan(source._layout)
    owners = np.asarray(source._polygon_array.cell_trans_id)
    cell = int(plan["cell_of"][owners[0]])
    assert cell != plan["top"] and plan["_flat_multiplicity"][cell] == 1
    source._net = np.array([0, 1], dtype=np.int64)
    source._net_frame = np.full(2, cell, dtype=np.int64)
    # A derived reference has neither the native extraction token nor a flat
    # row carrier; the proof must accept the actual lower resolution cell.
    reference = source.flatten()
    reference._net = np.array([0, 1], dtype=np.int64)
    source = source.select([0, 1])
    assert isinstance(reference, Layer)
    return source, reference


@pytest.mark.parametrize("name,mode", [
    (name, mode) for name in ("separation", "enclosed", "space", "enclosing", "overlap", "isolated")
    for mode in ("eq", "ne", "copy")] + [("width", "copy"), ("notch", "copy")])
@pytest.mark.parametrize("comparison", (False, True))
def test_singleton_local_net_checks(request, local_carriers, name, mode, comparison, monkeypatch):
    """Matching, copied labels and two bounds use the proved global identities."""
    from davinci.cppnets import net_region
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    layer, reference = local_carriers
    assert net_region(layer) is None
    prop = davinci.props_copy if mode == "copy" else getattr(davinci, "props_" + mode)

    def call(a):
        other = None if name in ("width", "notch", "space", "isolated") else a
        if comparison:
            return a.drc(davinci.drcexpr.CheckExpr(name, other, (prop,)) == 0.4)
        args = (0.5,) if other is None else (other, 0.5)
        return getattr(a, name)(*args, prop_constraint=prop)

    read = shared._markers if mode == "copy" and not comparison else _rows
    # the preserved body's answer on the flat twin, frozen; the native
    # answer on the twin itself must agree with it too
    fallbacks = cpproute.route_counts()["fallback"]
    got, expected = FROZEN.expect(request, read(call(reference)))
    assert cpproute.route_counts()["fallback"] == fallbacks
    assert got == expected

    def refused(*args, **kwargs):
        raise AssertionError("singleton net check used a Python fallback")

    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    assert comparable(read(call(layer))) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("labels,frames,copies,want", [
    ([], [], [], True), ([0, 1], [1, 2], [1, 1, 1], True),
    ([0], [1], [1, 2], False), ([0], [1], [1, 0], False),
    ([-1], [0], [1], False), ([2], [0], [1], False),
    ([0], [-1], [1], False), ([0], [2], [1], False)])
def test_singleton_net_identity_proof(labels, frames, copies, want):
    """Reused, unreachable, invalid and missing identities never pass the proof."""
    from davinci import _kernel

    columns = [np.array(c, dtype=np.int64) for c in (labels, frames, copies)]
    assert _kernel.port_p4_singleton_nets(*columns) is want
