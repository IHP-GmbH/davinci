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
"""Uncounted edge ``interacting`` / ``not_interacting``: the whole-layer meeting kernels.

The merged receiver's edges that share a point with an edge argument (as it
is) or with a polygon argument (its merged region, outline and material),
answered by one compiled call -- ``Edges.meeting`` / ``Edges.meeting_region``
-- with the counted relation engine patched to fail. Every answer is
compared with klayout.db on the flattened layout (``Edges.interacting``),
flat and deep (turned, mirrored, arrayed placements), on int32 (GDS) and
int64 (OASIS past int32) coordinates.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import _kernel
from davinci.settings import settings


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled CPU route."""
    monkeypatch.setattr(settings, "device", "cpu")


def _write(tmp_path, deep, width):
    """Receivers 1/0, edge-argument source 2/0 and polygon argument 3/0, flat or placed."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    cell = layout.create_cell("LEAF" if deep else "TOP")
    r, e, p = layout.layer(1, 0), layout.layer(2, 0), layout.layer(3, 0)
    for box in ((0, 0, 100, 100), (100, 0, 200, 50), (300, 0, 400, 100), (600, 600, 700, 700)):
        cell.shapes(r).insert(kdb.Box(*box))
    for box in ((200, 20, 260, 40), (395, 95, 450, 150), (800, 800, 900, 900)):   # touches at an edge / a corner / not
        cell.shapes(e).insert(kdb.Box(*box))
    cell.shapes(p).insert(kdb.Polygon([kdb.Point(*q) for q in ((650, 650), (900, 650), (900, 900))]))
    cell.shapes(p).insert(kdb.Box(20, 20, 40, 40))                                 # material inside a receiver
    if deep:
        top = layout.create_cell("TOP")
        for k, trans in enumerate((kdb.Trans(0, False, 0, 0), kdb.Trans(1, False, 5000, 0),
                                   kdb.Trans(2, True, 10000, 0))):
            top.insert(kdb.CellInstArray(cell.cell_index(), trans))
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 20000, 0),
                                     kdb.Vector(2000, 0), kdb.Vector(0, 2000), 2, 2))
        top.shapes(e).insert(kdb.Box(19990, -10, 20000, 100))                      # touching one image only
    else:
        top = cell
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / (f"meet_{int(deep)}.oas" if width == 64 else f"meet_{int(deep)}.gds")
    layout.write(str(path))
    return path, layout, top


def _region(layout, top, layer):
    return kdb.Region(top.begin_shapes_rec(layout.layer(layer, 0)))


def _edges(layer):
    """A davinci edge layer, flat, as a klayout edge collection."""
    flat = layer.as_flat()
    arr = flat.edge_array
    out = kdb.Edges()
    for x1, y1, x2, y2 in zip(*(arr.__getattribute__(k).tolist() for k in ("x1", "y1", "x2", "y2"))):  # loop-ok: answer
        out.insert(kdb.Edge(int(x1), int(y1), int(x2), int(y2)))
    return out


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("argument", ["edges", "polygons"])
def test_uncounted_meeting_equals_klayout(tmp_path, monkeypatch, deep, width, negate, argument):
    """The meeting kernel answers alone and equals klayout.db's edge interaction."""
    path, layout, top = _write(tmp_path, deep, width)
    opened = davinci.Layout(str(path))
    if width == 64:
        opened.read_layer(99, 0)
    from davinci import _port_p3_cmds

    calls = []
    real = _port_p3_cmds._edges_meeting

    def counted(*args, **kwargs):
        got = real(*args, **kwargs)
        calls.append(got is not None)
        return got

    def refused(*args, **kwargs):
        raise AssertionError("the counted relation engine answered an uncounted interacting")

    monkeypatch.setattr(_port_p3_cmds, "_edges_meeting", counted)
    monkeypatch.setattr(_kernel, "port_p3_edge_relation", refused)
    receiver = opened.read_layer(1, 0).to_edges()
    other = opened.read_layer(2, 0).to_edges() if argument == "edges" else opened.read_layer(3, 0)
    got = receiver.not_interacting(other) if negate else receiver.interacting(other)
    assert calls and all(calls), "the whole-layer meeting kernel did not answer"
    mine = _region(layout, top, 1).merged().edges()
    theirs = _region(layout, top, 2).edges() if argument == "edges" else _region(layout, top, 3)
    want = mine.not_interacting(theirs) if negate else mine.interacting(theirs)
    assert (_edges(got) ^ want).is_empty()
    assert not want.is_empty()
