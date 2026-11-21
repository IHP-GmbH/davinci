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
"""The corpus's structural promises, independent of engine implementation."""

import random

import davinci
import klayout.db as db
import pytest

from hiercorpus import FAMILIES, IHP, build, write
from hiercorpus.compare import assert_equal, kl_snapshot, merged_polygons, pair, polygon, snapshot
from hiercorpus.oracle import Oracle
from hiercorpus.runtime import corpus_runtime as corpus_runtime

pytestmark = [pytest.mark.host]
__all__ = ["corpus_runtime"]


@pytest.mark.parametrize("family", FAMILIES)
def test_small_is_seeded_bounded_and_really_hierarchical(family, tmp_path):
    state = random.getstate()
    first, second = build(family), build(family)
    assert random.getstate() == state
    assert first.cell("TOP").child_cells() > 0
    assert first.cells() > 1
    counts = []
    for name, spec in IHP.items():
        a = db.Region(first.cell("TOP").begin_shapes_rec(first.layer(*spec)))
        b = db.Region(second.cell("TOP").begin_shapes_rec(second.layer(*spec)))
        assert kl_snapshot(a) == kl_snapshot(b), (family, name)
        counts.append(a.count())
    assert sum(counts) <= 20000
    assert counts[0] > 0 or family == "empty"
    assert db.Region(first.cell("TOP").begin_shapes_rec(first.layer(200, 0))).is_empty()
    hier, flat = write(tmp_path, family)
    layouts = []
    for path in (hier, flat):
        layout = db.Layout()
        layout.read(str(path))
        layouts.append(layout)
    assert not any(layouts[1].cell("TOP").each_inst())
    for spec in IHP.values():
        regions = [db.Region(layout.cell("TOP").begin_shapes_rec(layout.layer(*spec)))
                   for layout in layouts]
        assert kl_snapshot(regions[0]) == kl_snapshot(regions[1])


def test_deep_sharing_arrays_orientations_and_reuse():
    assert build("deep").cell("TOP").hierarchy_levels() >= 7
    layout = build("orientations")
    leaf = layout.cell("SHARED_LEAF")
    orientations = {i.cplx_trans.to_s().split(" ")[0]
                    for i in layout.cell("ORIENTATION_GROUP").each_inst()
                    if i.cell_index == leaf.cell_index()}
    assert len(orientations) == 8
    arrays = build("arrays")
    top = arrays.cell("TOP")
    assert any(i.is_regular_array() for i in top.each_inst())
    rails = list(arrays.cell("SHARED_LEAF").shapes(arrays.layer(*IHP["NWell"])).each())
    rail_width = rails[-1].bbox().width()
    assert rail_width == 1000
    assert 750 < rail_width < 1400  # The three array steps overlap/abut/gap.
    layout = build("reuse")
    region = db.Region(layout.cell("TOP").begin_shapes_rec(layout.layer(1, 0)))
    assert region.count() == 2050


@pytest.mark.parametrize("family", FAMILIES)
def test_input_projection_and_stored_count_against_deep_reference(family, tmp_path):
    hier, _ = write(tmp_path, family)
    source = davinci.Layout(str(hier), top_cell="TOP").read_layer(1, 0)
    oracle = Oracle(hier)
    region = oracle.region(1)
    assert source.hier_count() == region.hier_count()
    assert source.count() == region.count()
    assert_equal(snapshot(source, properties=False), kl_snapshot(region))


def test_comparison_keeps_holes_duplicates_direction_and_one_dbu():
    box = db.Polygon(db.Box(0, 0, 100, 100))
    donut = box.dup()
    donut.insert_hole(db.Box(20, 20, 80, 80))
    assert polygon(box) != polygon(donut)
    assert polygon(box) != polygon(box.moved(1, 0))
    first, second = (0, 0, 10, 0), (0, 1, 10, 1)
    assert pair(first, second, True) == pair(second, first, True)
    assert pair(first, second, False) != pair(second, first, False)
    assert pair(first, second, True) != pair((10, 0, 0, 0), second, True)
    with pytest.raises(AssertionError, match="length 2 != 1"):
        assert_equal([polygon(box)] * 2, [polygon(box)])


def test_area_contract_keeps_holes_properties_and_edge_fragmentation():
    """Only polygon coverage may discard seams; property boundaries remain observable."""
    box = db.Polygon(db.Box(0, 0, 100, 100))
    pieces = [db.Polygon(db.Box(0, 0, 50, 100)), db.Polygon(db.Box(50, 0, 100, 100))]
    rows = [polygon(p) for p in pieces]
    whole = [polygon(box)]
    assert rows != whole
    assert merged_polygons(rows, False) == merged_polygons(whole, False)
    tag = ("[#tag] float: 7",)
    assert merged_polygons([(p, tag) for p in rows], True) == [(polygon(box), tag)]
    assert merged_polygons([(rows[0], tag), (rows[1], ())], True) != [(polygon(box), tag)]
    donut = box.dup()
    donut.insert_hole(db.Box(20, 20, 80, 80))
    assert merged_polygons([polygon(donut)], False) != merged_polygons(whole, False)
    assert merged_polygons([polygon(box.moved(1, 0))], False) != merged_polygons(whole, False)
    edge = db.Edges([db.Edge(0, 0, 100, 0)])
    split = db.Edges([db.Edge(0, 0, 50, 0), db.Edge(50, 0, 100, 0)])
    assert kl_snapshot(edge, merged=True) != kl_snapshot(split, merged=True)


@pytest.mark.parametrize("family", ("magnified", "oblique"))
def test_bent_placements_answer_exactly_or_refuse_by_name(family, tmp_path):
    hier, flat = write(tmp_path, family)
    oracle = Oracle(hier)
    source = davinci.Layout(str(hier), top_cell="TOP").read_layer(1, 0)
    assert_equal(snapshot(source.flatten(), properties=False), kl_snapshot(oracle.region(1)))
    other = davinci.Layout(str(flat), top_cell="TOP").read_layer(1, 0)
    # A raw edge measure cannot quietly reuse cell-frame lengths under a scale
    # or a rounding rotation. Either exact projected geometry or a named refusal.
    try:
        got = source.to_edges().raw().with_length(0.1, 0.8)
    except NotImplementedError as exc:
        message = str(exc)
        assert "with_length" in message
        assert any(word in message for word in ("magnif", "quarter", "orthogonal"))
    else:
        assert_equal(snapshot(got), snapshot(other.to_edges().raw().with_length(0.1, 0.8)))


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_large_projection(family, tmp_path):
    """Separate large-fixture opt-in; full command coverage still uses small inputs."""
    _assert_explicit_projection(family, tmp_path, "large")


@pytest.mark.parametrize("family", FAMILIES)
def test_explicit_projection(family, tmp_path):
    """Exercise the large projection's contract on bounded small inputs in CI."""
    _assert_explicit_projection(family, tmp_path, "small")


def _assert_explicit_projection(family, tmp_path, size):
    hier, flat = write(tmp_path, family, size=size)
    layers = [davinci.Layout(str(p), top_cell="TOP").read_layer(1, 0) for p in (hier, flat)]
    # as_flat() is a guarded command fallback and may refuse a deep receiver.
    # flatten() is the explicit projection API, independent of routing thresholds.
    assert_equal(snapshot(layers[0].flatten()), snapshot(layers[1]))
