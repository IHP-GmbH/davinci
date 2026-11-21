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
"""Answers over a DEEP read reach the geometry core, with and without a driver.

The flat bridge (``cpproute.region_of``) reads any polygon layer as the
merged region of its flat projection. Three answers over a hierarchical
read used to miss it:

* a deferred ``flatten()`` (an execution mode removed in 1.3.1): its handle
  kept the source layout and no registry id, so the bridge took its already
  flat rows for rows in their cells' frames and composed them again (``'NoneType' object has no attribute
  'cell_trans_id'``), and its ``merged()`` failed the same way -- eager
  ``flatten()`` answered;
* a ``with_area`` selection, a REFERENCE into the deep read: refused in
  both modes ("no C++ bridge for a 'polygon_ref' layer");
* ``flatten().to_edges()``: refused in both modes, the flat answer having
  no layout registry to register the edges in.

Held here against KLayout 0.30.9 on a cell placed four times -- plain,
shifted, rotated by 90 degrees and mirrored at 45 degrees -- holding three
boxes and a sloped triangle, with one box in the top cell, with the
hierarchical driver on and off.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cpphier, cpproute

#: The near cell's placements: identity, a shift, R90 and M45.
PLACEMENTS = (kdb.Trans(0, 0), kdb.Trans(20000, 0),
              kdb.Trans(kdb.Trans.R90, 30000, 5000),
              kdb.Trans(kdb.Trans.M45, 40000, -3000))


@pytest.fixture(params=[True, False], ids=["driver", "nodriver"])
def driver(request):
    """The hierarchical driver on, then off, for one test.

    Yields
    ------
    bool
        Whether the driver is on.
    """
    was = _cpphier.set_enabled(request.param)
    yield request.param
    _cpphier.set_enabled(was)


def _write(tmp_path):
    """The test design, written as a GDS.

    Returns
    -------
    tuple
        ``(path, layout)``: the file and the KLayout layout written.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    near = ly.create_cell("NEAR")
    shapes = near.shapes(ly.layer(2, 0))
    # Areas 0.5, 0.4 and 0.25 um^2, and a 0.36 um^2 triangle.
    for box in ((0, 0, 1000, 500), (1200, 0, 2000, 500), (0, 800, 500, 1300)):
        shapes.insert(kdb.Box(*box))
    shapes.insert(kdb.Polygon([kdb.Point(2500, 0), kdb.Point(3300, 0),
                               kdb.Point(2500, 900)]))
    for trans in PLACEMENTS:
        top.insert(kdb.CellInstArray(near.cell_index(), trans))
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(-5000, -5000, -4000, -4400))
    path = str(tmp_path / "deep_bridge.gds")
    ly.write(path)
    return path, ly


def _reference(ly):
    """KLayout's flat region of layer 2/0 of the written design."""
    return kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(2, 0)))


def _held(layer, want, label):
    """The bridged region of ``layer`` is KLayout's, exactly."""
    x, y, sizes = cpproute.region_of(layer).rings()
    x, y = x.tolist(), y.tolist()
    rows, at = [], 0
    for n in sizes.tolist():
        rows.append(kdb.Polygon([kdb.Point(x[i], y[i])
                                 for i in range(at, at + n)]))
        at += n
    got = kdb.Region(rows).merged()
    want = want.merged()
    assert (got ^ want).is_empty(), \
        f"{label}: ours {got.count()} polygons {got.area()} dbu^2, " \
        f"KLayout {want.count()} polygons {want.area()} dbu^2"


def test_flatten_and_its_merge_reach_the_bridge(tmp_path, driver):
    """A deep ``flatten()`` and its ``merged()`` bridge to KLayout's region.

    The flattened rows themselves are KLayout's flat shapes, vertex for
    vertex, with and without the driver.
    """
    path, ly = _write(tmp_path)
    active = davinci.Layout(path).read_layer(2, 0)
    flat = active.flatten()
    merged = flat.merged()
    want = _reference(ly)
    _held(flat, want, "flatten")
    _held(merged, want, "flatten.merged")
    got = sorted(zip(np.asarray(flat.x).tolist(),
                     np.asarray(flat.y).tolist()))
    ref = sorted((p.x, p.y) for poly in want.each()
                 for p in poly.each_point_hull())
    assert got == ref, f"flatten rows {got}, KLayout {ref}"


def test_a_reference_into_a_deep_read_reaches_the_bridge(tmp_path, driver):
    """``with_area`` over the deep read bridges to KLayout's selection.

    The selection is a reference naming rows of the read, whose rows sit
    in their cells' frames; the bridge projects the rows it names.
    """
    path, ly = _write(tmp_path)
    active = davinci.Layout(path).read_layer(2, 0)
    big = active.with_area(0.3, None)
    small = active.with_area(None, 0.3)
    want = _reference(ly)
    _held(big, want.with_area(300000, None, False), ">= 0.3")
    _held(small, want.with_area(None, 300000, False), "< 0.3")


def _edge(x1, y1, x2, y2):
    """A directed edge as a tuple."""
    return int(x1), int(y1), int(x2), int(y2)


def test_the_edges_of_a_flattened_deep_read(tmp_path, driver):
    """``flatten().to_edges()`` is KLayout's edges of the flat region.

    Directed, one per polygon side: the shapes do not overlap, so the edges
    of the merged region are the edges of every polygon.
    """
    path, ly = _write(tmp_path)
    active = davinci.Layout(path).read_layer(2, 0)
    edges = active.flatten().to_edges()
    arr = edges.edge_array
    got = sorted(_edge(*row) for row in zip(*[
        np.asarray(getattr(arr, name)).tolist()
        for name in ("x1", "y1", "x2", "y2")]))
    ref = sorted(_edge(e.p1.x, e.p1.y, e.p2.x, e.p2.y)
                 for e in _reference(ly).edges().each())
    assert got == ref, f"ours {got}, KLayout {ref}"
