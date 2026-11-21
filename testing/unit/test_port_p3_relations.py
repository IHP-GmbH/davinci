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
"""Relational selector forms on raw, merged and deeply placed small designs.

The preserved bodies' answers (on the flattened design) are frozen in
``data/frozen/test_port_p3_relations.json`` (see ``_frozen``).
"""
import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci.settings import settings
from davinci import _kernel
from _frozen import Frozen
from _routecheck import pinned_routes
from test_port_p3_payloads import checked

FROZEN = Frozen(__file__)


def _matches(request, got, route=None):
    """Whether an answer equals the preserved body's frozen answer (one per test, every route)."""
    got, want = FROZEN.expect(request, got, route=route)
    return got == want


@pytest.fixture(autouse=True)
def host():
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device, settings.flat_ratio_force_flattening = "cpu", 0.0
    yield
    settings.device, settings.flat_ratio_force_flattening = before


def layout(tmp_path, deep):
    rings = [[(0, 0), (0, 1000), (1000, 1000), (1000, 0)],
             [(2000, 0), (2000, 1000), (3000, 1000), (3000, 0)],
             [(4000, 0), (4500, 1500), (5000, 0)],
             [(6000, 0), (6000, 3000), (9000, 3000), (9000, 0), (6000, 0),
              (6500, 500), (8500, 500), (8500, 2500), (6500, 2500), (6500, 500), (6000, 0)]]
    partners = [[(-100, -100), (-100, 1100), (1100, 1100), (1100, -100)],
                [(2500, 200), (2500, 800), (3500, 800), (3500, 200)],
                [(4300, 400), (4300, 600), (4400, 600), (4400, 400)],
                [(6800, 800), (6800, 1200), (7200, 1200), (7200, 800)]]
    body = b"".join(g.boundary(1, 0, r) for r in rings)
    body += b"".join(g.boundary(2, 0, r) for r in partners)
    if deep:
        cells = g.structure("LEAF", body)
        cells += g.structure("INNER", g.sref("LEAF", 0, 0))
        cells += g.structure("MIDDLE", g.sref("INNER", 0, 0))
        refs = b"".join(g.sref("MIDDLE", i*20000, 0, angle=i*90, reflect=bool(i % 2)) for i in range(4))
        refs += g.aref("MIDDLE", 100000, 0, 2, 2, 20000, 10000)
        cells += g.structure("TOP", refs)
    else:
        cells = g.structure("TOP", body)
    path = tmp_path / "relations.gds"
    path.write_bytes(g.library(cells))
    return str(path)


def boundaries(layer):
    """Compare each polygon's physical edges, excluding retraced hole cuts."""
    x, y, sizes, off = layer.as_flat()._host_row_vertices()
    result = []
    for n, start in zip(sizes, off):
        one = _kernel.Region.from_rings(0, x[start:start+n], y[start:start+n], np.array([n], dtype=np.int64))
        result.append(tuple(sorted(map(tuple, one.to_edges().rows().tolist()))))
    return sorted(result)


FORMS = [("inside", ()), ("not_inside", ()), ("outside", ()), ("not_outside", ()),
         ("overlapping", ()), ("not_overlapping", ()), ("interacting", ()),
         ("not_interacting", ()), ("interacting", (2, 2)), ("not_interacting", (2,)),
         ("covering", ()), ("not_covering", ()), ("covering", (2, 2)),
         ("select_inside", ()), ("select_not_inside", ()), ("select_interacting", ()),
         ("select_not_interacting", ()), ("select_covering", ()),
         ("select_not_covering", ()), ("select_outside", ()), ("select_not_outside", ()),
         ("select_overlapping", ()), ("select_not_overlapping", ())]


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("command,args", FORMS)
def test_native_relational_forms_equal_preserved_rows(request, tmp_path, monkeypatch, deep, raw, command, args):
    path = layout(tmp_path, deep)
    opened = davinci.Layout(path)
    a, b = opened.read_layer(1, 0), opened.read_layer(2, 0)
    a, b = (a.raw(), b.raw()) if raw else (a, b)
    checked(monkeypatch)
    assert _matches(request, boundaries(getattr(a, command)(b, *args)))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("receiver,argument,command,args", [
    ("polygon", "edge", "interacting", ()),
    ("polygon", "edge", "not_interacting", (2,)),
    ("edge", "polygon", "inside", ()),
    ("edge", "polygon", "not_outside", ()),
    ("edge", "polygon", "interacting", (2,)),
    ("edge", "edge", "inside", ()),
    ("edge", "edge", "outside", ()),
    ("edge", "edge", "interacting", ()),
    ("edge", "edge", "not_interacting", (2, 2)),
])
@pytest.mark.parametrize("route", pinned_routes("cpp"))
def test_mixed_relations_keep_native_placed_rows(request, tmp_path, monkeypatch, route, deep, raw, receiver,
                                                 argument, command, args):
    from davinci.cpproute import CppLayer
    path = layout(tmp_path, deep)
    opened = davinci.Layout(path)
    operands = [opened.read_layer(1, 0), opened.read_layer(2, 0)]
    a, b = [item.to_edges() if kind == "edge" else item for item, kind in zip(operands, (receiver, argument))]
    a, b = (a.raw(), b.raw()) if raw else (a, b)
    checked(monkeypatch)
    result = getattr(a, command)(b, *args)
    answer = (boundaries(result) if receiver == "polygon" else
              sorted(map(tuple, CppLayer.adopt(result)._cpp_edges().rows().tolist())))
    # the frozen answer is the preserved body's on the flattened design
    assert _matches(request, answer, route)
