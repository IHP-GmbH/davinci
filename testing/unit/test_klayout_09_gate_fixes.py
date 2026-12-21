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
"""Differences against KLayout 0.30.9 found by the deck test layouts, each on its smallest scene.

Every expectation is KLayout's own answer, computed in-process by the
klayout wheel the suite pins (0.30.9), never written by hand.

- A two-bound comparison (``width(d, filtering_option="!=")``, the GF180
  EF.02 spelling of ``drc(width != d)``) is a flat answer: its edges belong
  to the top cell, so a report flattened through the placements holds each
  edge once.
- ``in_`` / ``not_in`` on edges read both operands MERGED, as the
  reference's ``in`` does: the pieces of one edge cut apart by a covered
  boundary (``inside_part`` against overlapping polygons, GF180 MDP.9c)
  match the whole edge.
- ``fill`` equals the reference's ``Region.fill`` with the same footprint
  box; the reference's DRC ``fill`` without ``dim`` takes the STEP as the
  footprint, which is a different call.
"""

import importlib
import xml.etree.ElementTree as ET

import klayout.db as kdb
import numpy as np
import pytest

import davinci


def _write(tmp_path, name, build):
    layout = kdb.Layout()
    layout.dbu = 0.001
    build(layout)
    path = tmp_path / name
    layout.write(str(path))
    return path


def _edge_rows(layer):
    array = layer.edge_array
    return sorted(zip(*(np.asarray(getattr(array, k)).tolist() for k in ("x1", "y1", "x2", "y2"))))


def _kl_rows(edges):
    return sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in edges.each())


def _hier_fuse(layout):
    """Fuse strips in a child placed twice and in the top cell (EF.02 on a hierarchical layout)."""
    top = layout.create_cell("TOP")
    child = layout.create_cell("CHILD")
    layer = layout.layer(125, 5)
    child.shapes(layer).insert(kdb.Box(0, 0, 180, 1260))
    child.shapes(layer).insert(kdb.Box(200, 0, 1000, 1260))
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(kdb.Point(0, 0))))
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(kdb.Point(0, 5000))))
    top.shapes(layer).insert(kdb.Box(5000, 0, 5170, 1260))
    top.shapes(layer).insert(kdb.Box(6000, 0, 6250, 1260))


@pytest.mark.parametrize("comparison", ["!=", "=="])
def test_comparison_edges_are_reported_once_in_the_top_cell(tmp_path, comparison):
    path = _write(tmp_path, "fuse.gds", _hier_fuse)
    layout = davinci.Layout(str(path))
    result = layout.read_layer(125, 5).width(0.18, filtering_option=comparison)
    assert result.size > 0
    report_path = tmp_path / "fuse.lyrdb"
    report = importlib.import_module("davinci.report").report(str(report_path), layout, threads=1)
    assert report.add_output(result, "EF.02", notes=None) == result.size
    report.save()
    items = ET.parse(report_path).findall("./items/item")
    assert {item.findtext("cell") for item in items} == {"TOP"}
    assert len(items) == result.size


def _overlapping_partner(layout):
    """MDP.9c's smallest scene: a box inside the union of two overlapping boxes."""
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(30, 0)).insert(kdb.Box(-618810, 242687, -617210, 247487))
    partner = layout.layer(11, 39)
    top.shapes(partner).insert(kdb.Box(-618210, 242287, -615950, 247887))
    top.shapes(partner).insert(kdb.Box(-619182, 242287, -615950, 247887))


def _mdp9c(tmp_path):
    """The reference's edges and pieces of MDP.9c's scene, then Davinci's."""
    path = _write(tmp_path, "mdp9c.gds", _overlapping_partner)
    reference = kdb.Layout()
    reference.read(str(path))
    top = reference.top_cell()
    edges = kdb.Region(top.begin_shapes_rec(reference.layer(30, 0))).edges()
    parts = edges.inside_part(kdb.Region(top.begin_shapes_rec(reference.layer(11, 39))))
    layout = davinci.Layout(str(path))
    mine = layout.read_layer(30, 0).to_edges()
    return edges, parts, mine, mine.inside_part(layout.read_layer(11, 39))


def test_in_reads_both_operands_merged(tmp_path):
    edges, parts, mine, pieces = _mdp9c(tmp_path)
    want_in = _kl_rows(edges.in_(parts))
    assert len(_edge_rows(pieces)) == 6          # the covered boundary still cuts the pieces, as in the reference
    assert _edge_rows(mine.in_(pieces)) == want_in
    assert len(want_in) == 4
    assert _edge_rows(mine.not_in(pieces)) == _kl_rows(edges.not_in(parts))


def test_in_answers_merged_edges_for_an_unmerged_receiver(tmp_path):
    edges, parts, mine, pieces = _mdp9c(tmp_path)
    want_in = _kl_rows(parts.in_(edges))
    assert _edge_rows(pieces.in_(mine)) == want_in
    assert len(want_in) == 4                     # the six pieces answer as the four whole edges
    assert _edge_rows(pieces.not_in(mine)) == _kl_rows(parts.not_in(edges)) == []


# Directed edges on one line or not: the merged read joins one direction's touching and overlapping
# pieces, cancels an edge against its reverse, and keeps a lone zero-length edge, as the reference.
_MERGE_CASES = {
    "touch": [[0, 0, 10, 0], [10, 0, 20, 0]],
    "overlap": [[0, 0, 10, 0], [5, 0, 15, 0]],
    "duplicate": [[0, 0, 10, 0], [0, 0, 10, 0]],
    "reverse": [[0, 0, 10, 0], [10, 0, 0, 0]],
    "reverse_partial": [[0, 0, 20, 0], [15, 0, 5, 0]],
    "reverse_touch": [[0, 0, 10, 0], [20, 0, 10, 0]],
    "chain": [[0, 0, 10, 0], [10, 0, 20, 0], [20, 0, 30, 0], [0, 5, 30, 5]],
    "diagonal": [[0, 0, 10, 10], [10, 10, 20, 20], [5, 5, 15, 15]],
    "dot_on_edge": [[0, 0, 10, 0], [5, 0, 5, 0]],
    "dot_alone": [[0, 0, 10, 0], [50, 50, 50, 50]],
}


@pytest.mark.parametrize("case", sorted(_MERGE_CASES))
def test_the_merged_edge_read_is_the_references(case):
    from davinci import _kernel

    rows = _MERGE_CASES[case]
    want = _kl_rows(kdb.Edges([kdb.Edge(*r) for r in rows]).merged())
    edges = _kernel.Edges.from_rows(1 << 16, np.array(rows, dtype=np.int32))
    merged = edges.merged()
    assert sorted(map(tuple, np.asarray((edges if merged is None else merged).rows()).tolist())) == want


def _wire(layout):
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(120400, 0, 123800, 300))


@pytest.mark.parametrize("footprint", [(0, 0, 100, 100), (0, 0, 200, 200)])
def test_fill_is_the_reference_region_fill(tmp_path, footprint):
    path = _write(tmp_path, "wire.gds", _wire)
    reference = kdb.Layout()
    reference.read(str(path))
    region = kdb.Region(reference.top_cell().begin_shapes_rec(reference.layer(1, 0)))
    out = kdb.Layout()
    target = out.create_cell("T")
    fill_cell = out.create_cell("FC")
    region.fill(target, fill_cell.cell_index(), kdb.Box(*footprint), kdb.Vector(200, 0), kdb.Vector(0, 200), kdb.Point(0, 0))
    want = sum(inst.size() for inst in target.each_inst())
    got = davinci.Layout(str(path)).read_layer(1, 0).fill(
        tuple(v / 1000 for v in footprint), hstep=0.2, vstep=0.2, origin=(0, 0))
    assert got.size == want
    assert want == (34 if footprint[2] == 100 else 17)
