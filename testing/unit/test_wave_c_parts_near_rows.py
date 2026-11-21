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
"""A small subject's parts read only the deep argument's rows near it.

``small.to_edges().inside_part(big)`` cuts the subject's edges at the
argument's raw boundaries; only the rows whose images reach a subject edge's
box can cut one, so for a deep argument only those are projected (the walk
drops every other placement) -- counted, and the pieces are the ones the
whole projection gives.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _port_p2_cmds
from davinci.settings import settings


@pytest.fixture(autouse=True)
def _deep_cpp(monkeypatch):
    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")


def _write(path, n=50):
    """1/0: a cell of two overlapping boxes (a seam inside) placed n x n; 2/0: three boxes in one corner."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    cell, top = layout.create_cell("C"), layout.create_cell("TOP")
    big, small = layout.layer(1, 0), layout.layer(2, 0)
    cell.shapes(big).insert(kdb.Box(0, 0, 600, 400))
    cell.shapes(big).insert(kdb.Box(400, 200, 900, 700))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(), kdb.Vector(1000, 0), kdb.Vector(0, 1000), n, n))
    for x0, y0 in ((100, 100), (1300, 450), (2500, 2500)):
        top.shapes(small).insert(kdb.Box(x0, y0, x0 + 700, y0 + 500))
    layout.write(path)
    return path


def _pieces(path, operation):
    layout = davinci.Layout(path)
    out = getattr(layout.read_layer(2, 0).to_edges(), operation)(layout.read_layer(1, 0))
    arr = out.edge_array
    return sorted(zip(*(np.asarray(getattr(arr, n)).tolist() for n in ("x1", "y1", "x2", "y2"))))


@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
def test_only_the_rows_near_the_subject_are_projected(tmp_path, monkeypatch, operation):
    """Near rows only (counted), and the same pieces as the whole projection."""
    path = _write(str(tmp_path / "array.gds"))
    kept = []
    rows_near = _port_p2_cmds._rows_near_subject

    def recorded(source, edges):
        got = rows_near(source, edges)
        kept.append(None if got is None else len(got[2]))
        return got

    monkeypatch.setattr(_port_p2_cmds, "_rows_near_subject", recorded)
    before = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    near = _pieces(path, operation)
    after = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    assert (after["near"] - before["near"], after["whole"] - before["whole"]) == (1, 0)
    assert kept and 0 < kept[0] <= 40, f"rows kept of the 5,000 placed: {kept}"
    assert near, "the subject crosses the argument: there are pieces"
    monkeypatch.setattr(_port_p2_cmds, "_NEAR_BREAK_EVEN", 10 ** 9)
    assert _pieces(path, operation) == near
    assert _port_p2_cmds.CUTTING_PROJECTIONS["whole"] == after["whole"] + 1


@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
def test_a_subject_without_edges_reads_nothing_of_the_argument(tmp_path, monkeypatch, operation):
    """No subject edge: no piece, and neither the argument's merge nor its rows are read (counted)."""
    path = _write(str(tmp_path / "array.gds"))
    layout = davinci.Layout(path)
    subject = layout.read_layer(3, 0).to_edges()
    argument = layout.read_layer(1, 0)

    def refused(*_args, **_kwargs):
        raise AssertionError("the argument was read for a subject without edges")

    monkeypatch.setattr(_port_p2_cmds, "_held_material", refused)
    monkeypatch.setattr(_port_p2_cmds, "_cutting_rows", refused)
    before = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    out = getattr(subject, operation)(argument)
    after = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    assert {k: after[k] - before[k] for k in after} == {"whole": 0, "near": 0, "none": 1}
    assert out.lay_type == "edge"
    assert len(np.asarray(out.edge_array.x1)) == 0


def test_a_subject_as_large_as_the_argument_takes_the_whole_projection(tmp_path):
    """12 subject edges against 2 x 2 placements (8 rows): past the break-even, the whole projection answers."""
    path = _write(str(tmp_path / "small.gds"), n=2)
    before = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    assert _pieces(path, "inside_part")
    after = dict(_port_p2_cmds.CUTTING_PROJECTIONS)
    assert (after["near"] - before["near"], after["whole"] - before["whole"]) == (0, 1)
