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
"""The area of a route answer in a deep run reads its region and writes no rows out.

``(a | b).area()`` on a hierarchical layout under ``settings.mode = "deep"``:
the answer is a hollow route layer whose merged region the route already
holds. The cell-frame certificate asked first must not build the answer's
host rows (a density deck's global areas kept them for the rest of the
run); the total is KLayout's deep ``(a + b).merged().area()``.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci.cpproute import _set_slot
from davinci.settings import settings

A_KEY, B_KEY = (1, 0), (2, 0)


def _write(path, turned):
    """A leaf with two overlapping boxes, placed in an array and once turned, plus a top box."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    a, b = layout.layer(*A_KEY), layout.layer(*B_KEY)
    leaf.shapes(a).insert(kdb.Box(0, 0, 1000, 400))
    leaf.shapes(b).insert(kdb.Box(600, 200, 1400, 900))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(), kdb.Vector(3000, 0), kdb.Vector(0, 2500), 4, 3))
    angle = 30.0 if turned else 90.0
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(1.0, angle, False, 20000, 1000)))
    top.shapes(a).insert(kdb.Box(-2000, -2000, 500, -500))
    top.shapes(b).insert(kdb.Box(0, -1000, 3500, 300))
    layout.write(str(path))
    return path


def _klayout_area(path):
    layout = kdb.Layout()
    layout.read(str(path))
    store = kdb.DeepShapeStore()
    top = layout.top_cell()
    a = kdb.Region(top.begin_shapes_rec(layout.layer(*A_KEY)), store)
    b = kdb.Region(top.begin_shapes_rec(layout.layer(*B_KEY)), store)
    total = (a + b).merged().area()
    del a, b, store
    return total


@pytest.mark.parametrize("turned", [False, True])
def test_hollow_answer_area_builds_no_rows(tmp_path, monkeypatch, turned):
    """The union's area equals KLayout's and leaves the answer without host rows."""
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "mode", "deep")
    path = _write(tmp_path / "hier.gds", turned)
    layout = davinci.Layout(str(path))
    union = layout.read_layer(*A_KEY) | layout.read_layer(*B_KEY)
    assert union._cpp_hollow()
    got = int(union.area().value)
    assert _set_slot(union, "_rings") is None, "the area wrote the answer's rows out"
    assert _set_slot(union, "_lay_id") is None, "the area registered the answer's rows"
    assert got == _klayout_area(path)


def _write_mirrored(path):
    """The same leaf placed plain, mirrored and mirrored-turned: a mirror-only plan."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    a, b = layout.layer(*A_KEY), layout.layer(*B_KEY)
    leaf.shapes(a).insert(kdb.Box(0, 0, 1000, 400))
    leaf.shapes(a).insert(kdb.Polygon([kdb.Point(1500, 0), kdb.Point(1500, 900), kdb.Point(2400, 0)]))
    leaf.shapes(b).insert(kdb.Box(600, 200, 1400, 900))
    for k, trans in enumerate((kdb.Trans(0, False, 0, 0), kdb.Trans(0, True, 0, 0), kdb.Trans(1, True, 0, 0))):
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(kdb.Vector(6000 * k, 3000)) * trans))
    layout.write(str(path))
    return path


def _klayout_edges(path):
    """KLayout's ``(a - b).edges()``, flat: every placement here is a mirror or a quarter turn, so no rounding."""
    layout = kdb.Layout()
    layout.read(str(path))
    top = layout.top_cell()
    a = kdb.Region(top.begin_shapes_rec(layout.layer(*A_KEY)))
    b = kdb.Region(top.begin_shapes_rec(layout.layer(*B_KEY)))
    return (a - b).edges()


def test_hollow_answer_to_edges_under_a_mirror_builds_no_rows(tmp_path, monkeypatch):
    """``(a - b).to_edges()`` on a mirroring layout reads the region: edges equal KLayout's, no rows built.

    The edge generators ask the cell-frame certificate with ``mirrors`` and
    ``any_route``; on a hollow answer that asked the flatness of the
    answer's slots and wrote every row out first (greyhound_09's Gat.a2:
    +400 MiB at the table's peak).
    """
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "mode", "deep")
    path = _write_mirrored(tmp_path / "mirrored.gds")
    layout = davinci.Layout(str(path))
    cut = layout.read_layer(*A_KEY) - layout.read_layer(*B_KEY)
    assert cut._cpp_hollow()
    edges = cut.to_edges()
    assert _set_slot(cut, "_rings") is None, "to_edges wrote the answer's rows out"
    assert _set_slot(cut, "_lay_id") is None, "to_edges registered the answer's rows"
    columns = [list(map(int, getattr(edges.edge_array, n))) for n in ("x1", "y1", "x2", "y2")]
    got = kdb.Edges([kdb.Edge(*e) for e in zip(*columns)])
    want = _klayout_edges(path)
    assert got.count() == want.count()
    assert (got ^ want).is_empty()
