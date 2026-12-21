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
"""Explicit world-frame, edge-seam and symmetric-pair conventions."""

import pytest

import davinci
from davinci.cpproute import CppLayer, route_counts
from hiercorpus import write
from hiercorpus.commands import COMMANDS, AREA_COMMANDS, run
from hiercorpus.compare import assert_deep_reference, edge_frame_dependent, kl_snapshot, snapshot
from hiercorpus.oracle import Oracle
from hiercorpus.runtime import corpus_runtime as corpus_runtime

pytestmark = [pytest.mark.host]
__all__ = ["corpus_runtime"]
COMMAND = {c.name: c for c in COMMANDS}
WORLD_CASES = [(family, command) for family in ("deep", "orientations", "offgrid", "rows")
               for command in ("start_segments", "end_segments", "extended")]
WORLD_CASES += [("fill", "centers"), ("twins", "space")]
WORLD_CASES += [("magnified", command) for command in
                ("centers", "start_segments", "end_segments", "extended", "extended_in", "extended_out", "space", "isolated")]
WORLD_CASES += [("oblique", command) for command in
                ("centers", "start_segments", "end_segments", "extended", "extended_in", "extended_out",
                 "space", "isolated", "overlap", "enclosing", "enclosed")]
# Not here: whether a polygon is a square (or box, or rectilinear) under a bent
# placement is decided on the shape as its cell holds it, as the deep reference
# decides it (test_wave_c_cell_frames.py).


def _forbidden(*_args, **_kwargs):
    raise AssertionError("preserved geometry body executed")


@pytest.mark.parametrize("family,command", WORLD_CASES)
@pytest.mark.parametrize("flat", [False, True])
def test_world_frame_convention_matches_independent_flat_reference(tmp_path, monkeypatch, family, command, flat):
    """These commands measure the placed shapes, except where the hierarchy decides.

    On the flattened file every case equals the reference on that file. On
    the hierarchical file the edge generators of an isolated receiver whose
    copies mirror or turn off the quarter take each stored edge in its cell's
    frame (``edge_frame_dependent``): those cases are held to the deep
    reference on the hierarchical file, as ``test_deep_reference`` is.
    """
    paths = write(tmp_path, family)
    spec = COMMAND[command]
    merged = command in AREA_COMMANDS
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    layout = davinci.Layout(str(paths[int(flat)]), top_cell="TOP")
    before = route_counts()["cpp"].get(command, 0)
    answer = run(spec, layout, tmp_path)
    if not flat and edge_frame_dependent(family, command):
        assert_deep_reference(answer, paths[0], spec)
    else:
        reference = Oracle(paths[1])
        want = kl_snapshot(reference.run(spec), merged=merged)
        assert snapshot(answer, properties=False, merged=merged) == want
    assert route_counts()["cpp"].get(command, 0) > before


@pytest.mark.parametrize("family", ["arrays", "frames", "holes", "mixed", "overlaps", "rows", "twins"])
@pytest.mark.parametrize("flat", [False, True])
def test_boundary_edges_coalesce_collinear_seams(tmp_path, monkeypatch, family, flat):
    """Directed boundaries equal the deep reference after its own edge merge."""
    paths = write(tmp_path, family)
    reference = Oracle(paths[0])
    edges = reference.region(1).edges()
    want = kl_snapshot(edges.merged())
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    a = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0)
    assert snapshot(a.to_edges(), properties=False) == want


@pytest.mark.parametrize("family", ["angles", "magnified", "oblique", "offgrid", "rows"])
@pytest.mark.parametrize("flat", [False, True])
def test_pair_sides_are_the_references_own(tmp_path, monkeypatch, family, flat):
    """Pair geometry is exact; first_edges / second_edges are the reference's own.

    A width pair is two edges of one polygon, and the reference hands out as
    its first edge the one its box scanner reports first -- the polygon's
    order, or the scanner's sweep above 100 edges (decision 349;
    ``test_first_edges_pick``). The flattened file is the reference's input
    for both files: a layout placed at right angles is checked flat.
    """
    paths = write(tmp_path, family)
    reference = Oracle(paths[1])
    pairs = reference.region(1).width_check(150)
    want = kl_snapshot(pairs)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    a = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0).width(0.15)
    assert snapshot(a, properties=False) == want
    for name in ("first_edges", "second_edges"):
        before = route_counts()["cpp"].get(name, 0)
        got = snapshot(getattr(a, name)(), properties=False)
        assert got == kl_snapshot(getattr(pairs, name)())
        assert route_counts()["cpp"].get(name, 0) > before


def _contains(outer, inner):
    """Whether one directed edge contains another along the same carrier."""
    x1, y1, x2, y2 = outer
    dx, dy = x2 - x1, y2 - y1
    if dx * (inner[2] - inner[0]) + dy * (inner[3] - inner[1]) <= 0:
        return False
    return all(dx * (y - y1) == dy * (x - x1)
               and min(x1, x2) <= x <= max(x1, x2)
               and min(y1, y2) <= y <= max(y1, y2)
               for x, y in ((inner[0], inner[1]), (inner[2], inner[3])))


def test_space_suppresses_contained_pair_markers(tmp_path, monkeypatch):
    """The reference's additional pairs are contained in a retained pair."""
    paths = write(tmp_path, "overlaps")
    reference = Oracle(paths[0])
    want = kl_snapshot(reference.region(1).space_check(150))[1]
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    a = davinci.Layout(str(paths[0]), top_cell="TOP").read_layer(1, 0)
    got = snapshot(a.space(0.15), properties=False)[1]
    assert len(got) == 2 and len(want) == 4
    assert all(p in want for p in got)
    assert all(any(_contains(p[0], q[0]) and _contains(p[1], q[1]) for p in got) for q in want)


@pytest.mark.parametrize("flat", [False, True])
def test_space_pairs_equal_reference_on_merged_input(tmp_path, monkeypatch, flat):
    """The reference's extra pairs come from its input fragmentation, not the geometry.

    Given the same layer already merged into one polygon (and told not to merge
    again), the reference reports exactly the native pairs. Its four pairs on the
    raw input end at the raw shapes' boundaries (y = 600 and y = 850), which do
    not exist on the merged polygon.
    """
    import klayout.db as db

    paths = write(tmp_path, "overlaps")
    reference = Oracle(paths[0])
    region = db.Region([db.Polygon(p) for p in reference.region(1).merged().each()])
    region.merged_semantics = False
    want = kl_snapshot(region.space_check(150))
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    a = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0)
    before = route_counts()["cpp"].get("space", 0)
    assert snapshot(a.space(0.15), properties=False) == want
    assert route_counts()["cpp"].get("space", 0) > before


def test_reference_pair_sides_are_not_a_function_of_geometry(tmp_path):
    """Why a two-polygon pair's sides are not computed from its geometry.

    The reference's first edge of a symmetric pair depends on its scan order:
    translated copies of the same two edges come out in both orders, and space
    and isolated order the same edges differently. No rule computed from the
    pair's geometry alone can reproduce it: for one polygon's two edges the
    engine replays the scanner over the polygon (``test_first_edges_pick``);
    for two polygons it keeps the polygon met first, and only the union of the
    two sides is compared with the reference.
    """
    import klayout.db as db

    def key(e):
        return (e.y1, e.x1, e.y2, e.x2)

    paths = write(tmp_path, "fill")
    reference = Oracle(paths[1])
    orders = {}
    for check in ("space_check", "isolated_check"):
        for p in getattr(reference.region(1), check)(150).each():
            assert p.symmetric
            low, high = sorted((p.first, p.second), key=key)
            shift = db.Vector(-low.x1, -low.y1)
            shape = (str(low.moved(shift)), str(high.moved(shift)))
            orders.setdefault((check, shape), set()).add(key(p.first) < key(p.second))
    assert any(len(seen) > 1 for seen in orders.values())
