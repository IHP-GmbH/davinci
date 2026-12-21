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
"""Net-carrying receivers of every kind the distance checks bind, for the differential tests.

* ``extracted``: the ``nets`` answers of a connected scene, flat or hierarchical (their
  extraction record is native);
* ``merged``: such an answer merged (a derived carrier, flat or hierarchical);
* ``local``: reused rows labelled per cell, both operands one frame table (test_port_p4_local_nets);
* ``ancestor``: labels resolved in an ancestor frame through a unique placed path
  (test_port_p4_ancestor_nets).
"""

import math

import numpy as np

import davinci
import _gdsgen as g
import _layoutgen

KINDS = ("extracted flat", "extracted hier", "merged flat", "merged hier", "local", "ancestor")


def _extracted(path, form):
    from test_cpproute_netdist import _nets, scene_gds

    _layoutgen.write(path, scene_gds(form))
    found = _nets(path)
    return found["a"], found["b"]


def _local(path, q=90, mirror=True):
    """test_port_p4_local_nets' scene: three-level repeated local nets."""
    body = b""
    for layer, grow in ((1, 0), (2, 100)):  # loop-ok: fixture
        for x in (0, 600, 1200):  # loop-ok: fixture
            body += g.boundary(layer, 0, [(x - grow, -grow), (x - grow, 3000 + grow),
                                          (x + 200 + grow, 3000 + grow), (x + 200 + grow, -grow)])
    leaf = g.structure("LEAF", body)
    mid = g.structure("MID", g.aref("LEAF", 100, 200, 2, 2, 1800, 4000))
    nest = g.structure("NEST", g.sref("MID", -100, 200))
    top = g.structure("TOP", g.sref("NEST", 10000, 15000, angle=q, reflect=mirror)
                      + g.sref("NEST", 30000, 15000, angle=q, reflect=mirror))
    with open(path, "wb") as out:
        out.write(g.library(leaf + mid + nest + top))
    from davinci.placement import host_plan

    layout = davinci.Layout(path)
    a, b = (layout.read_layer(n, 0) for n in (1, 2))  # loop-ok: two
    plan = host_plan(a._layout)
    cell = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    frames = np.full(2, cell, dtype=np.int64)
    for layer in (a, b):  # loop-ok: two
        layer._net = np.array([0, 0, 1], dtype=np.int64)
        layer._net_frame = frames
    return a.select([0, 1, 2]), b.select([0, 1, 2])


def _ancestor(path, q=90, mirror=True, shape="slope"):
    """test_port_p4_ancestor_nets' scene: a unique path below the frame, arrays and mirrors above."""
    rings = {"rectangle": [(0, 0), (0, 3000), (200, 3000), (200, 0)],
             "slope": [(0, 0), (2000, 2000), (2700, 1300), (700, -700)],
             "curve": [(1000 + round(1000 * math.cos(k * math.pi / 16)),
                        1000 + round(1000 * math.sin(k * math.pi / 16))) for k in range(32)]}  # loop-ok
    ring = rings[shape]
    step = max(x for x, _y in ring) - min(x for x, _y in ring) + 400  # loop-ok: fixture
    body = b""
    for layer, shift in ((1, 0), (2, 101)):  # loop-ok: fixture
        for offset in (0, step, 2 * step):  # loop-ok: fixture
            body += g.boundary(layer, 0, [(x + offset + shift, y + shift) for x, y in ring])  # loop-ok
    leaf = g.structure("LEAF", body)
    chain = g.structure("CHAIN", g.sref("LEAF", 101, 203, angle=90, reflect=True))
    mid = g.structure("MID", g.sref("CHAIN", -301, 199))
    nest = g.structure("NEST", g.aref("MID", 200, 300, 2, 2, 3200, 12000))
    top = g.structure("TOP", g.sref("NEST", 10000, -10000, angle=q, reflect=mirror)
                      + g.sref("NEST", 60000, -10000, angle=q, reflect=mirror))
    with open(path, "wb") as out:
        out.write(g.library(leaf + chain + mid + nest + top))
    from davinci.placement import host_plan

    layout = davinci.Layout(path)
    a, b = (layout.read_layer(n, 0) for n in (1, 2))  # loop-ok: two
    plan = host_plan(a._layout)
    owner = int(plan["cell_of"][np.asarray(a.polygon_array.cell_trans_id)[0]])
    chain_cell = int(np.asarray(plan["s_parent"])[np.asarray(plan["s_ref_cell"]) == owner][0])
    frame = int(np.asarray(plan["s_parent"])[np.asarray(plan["s_ref_cell"]) == chain_cell][0])
    frames = np.array([frame, frame], dtype=np.int64)
    for layer in (a, b):  # loop-ok: two
        layer._net = np.array([0, 0, 1], dtype=np.int64)
        layer._net_frame = frames
    return a.select([0, 1, 2]), b.select([0, 1, 2])


def receivers(kind, folder):
    """Two net-carrying operands of ``kind`` (one of :data:`KINDS`), built fresh under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = str(folder / (kind.replace(" ", "_") + ".gds"))
    if kind.startswith("extracted") or kind.startswith("merged"):
        a, b = _extracted(path, kind.split()[1])
        return (a.merged(), b.merged()) if kind.startswith("merged") else (a, b)
    return _local(path) if kind == "local" else _ancestor(path)


def call(a, b, name, constraint, comparison=None, metric="euclidian"):
    """One distance call, as a deck spells it: plain, compared (``eq`` / ``ne``) or filtered."""
    other = b if name in ("separation", "enclosed", "enclosing", "overlap") else None
    if comparison in ("eq", "ne"):
        expr = davinci.drcexpr.CheckExpr(name, other, (constraint,), {"metric": metric})
        return a.drc(expr == 0.4 if comparison == "eq" else expr != 0.4)
    args = (0.5,) if other is None else (other, 0.5)
    extra = {"filtering_option": "<"} if comparison == "filtered" else {}
    return getattr(a, name)(*args, prop_constraint=constraint, metric=metric, **extra)
