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
"""The merge's group handback: ``port_p2_merge_groups`` answers what the merge and the contributor walk answered.

The merge hands back, per merged polygon, the source rows of the cluster that wrote it; a cluster that wrote
several polygons, or holds a row of no area, is walked instead (together with the others like it, in one call).
Pinned here, byte for byte against the walk (``port_p2_contributors`` over ``port_p2_merge(source, 1)``): the
merged geometry, the groups' start column and their rows, on named fixtures (disjoint, abutting, a corner
contact, a hole, a rectangle inside another row, two boxes in contact whose rings are apart, a row of no area in
the box contact of a member) and on random sets of all of those (W326a), with a negative control that shows the
comparison can fail. The counters (W324) say which clusters took which way.
"""
import numpy as np
import pytest

from davinci import _kernel


def _source(rings):
    """A raw-row region (no merge) from a list of rings, each a list of (x, y)."""
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    return _kernel.Region.from_rings(0, x, y, sizes, merge=False)


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _walked(source, rings):
    """The merge and the contributor walk's columns, the reference. Both name the region's rows, also after a
    row of fewer than three vertices (the polygon relation's numbering, test_short_rows.py)."""
    merged = _kernel.port_p2_merge(source, 1)
    return merged, _kernel.port_p2_contributors(source, merged).columns()


def _differences(rings):
    """What the handback answers differently from the merge and the walk (an empty list when nothing)."""
    source = _source(rings)
    merged, (start, rows) = _walked(source, rings)
    handed, groups = _kernel.port_p2_merge_groups(source)
    got_start, got_rows = groups.columns()
    out = []
    if [a.tolist() for a in handed.rings()] != [a.tolist() for a in merged.rings()]:
        out.append("geometry")
    if start.dtype != got_start.dtype or not np.array_equal(start, got_start):
        out.append("start")
    if rows.dtype != got_rows.dtype or not np.array_equal(rows, got_rows):
        out.append("rows")
    return out


FIXTURES = {
    "disjoint": [_box(0, 0, 10, 10), _box(20, 0, 30, 10), _box(0, 20, 10, 30)],
    "abutting": [_box(0, 0, 10, 10), _box(10, 0, 20, 10), _box(20, 0, 30, 10)],
    "corner contact": [_box(0, 0, 10, 10), _box(10, 10, 20, 20)],
    "overlapping": [_box(0, 0, 10, 10), _box(5, 5, 20, 20), _box(15, 15, 25, 25)],
    # a donut as one keyhole ring, with a box in its hole that touches nothing, and one that touches the inside
    "hole": [[(0, 0), (30, 0), (30, 30), (0, 30), (0, 10), (10, 10), (10, 20), (20, 20), (20, 10), (0, 10)],
             _box(13, 13, 17, 17), _box(10, 12, 12, 14)],
    "held rectangle": [_box(0, 0, 40, 40), _box(10, 10, 20, 20), _box(12, 12, 14, 14), _box(50, 0, 60, 10)],
    # two L shapes whose boxes overlap while their rings are apart: one cluster, two polygons
    "boxes in contact, rings apart": [[(0, 0), (30, 0), (30, 5), (5, 5), (5, 30), (0, 30)],
                                      [(10, 10), (40, 10), (40, 40), (35, 40), (35, 15), (10, 15)]],
    # a row of no area inside the box contact of a member but touching no polygon: the walk leaves it out
    "zero-area row in the box contact": [[(0, 0), (30, 0), (30, 5), (5, 5), (5, 30), (0, 30)],
                                         [(20, 20), (25, 25), (20, 20), (25, 25)]],
    "zero-area row touching a member": [_box(0, 0, 10, 10), [(10, 5), (15, 5), (10, 5), (15, 5)]],
    "two-vertex row": [_box(0, 0, 10, 10), [(3, 3), (6, 6)]],
    "clockwise row": [list(reversed(_box(0, 0, 10, 10))), _box(5, 5, 15, 15)],
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_handback_answers_what_the_walk_answers(name):
    """Every fixture: the same merged polygons, and per polygon the same rows, ascending, as int32."""
    assert _differences(FIXTURES[name]) == []


def test_a_cluster_of_one_polygon_and_area_rows_takes_its_rows_as_they_stand():
    """A cluster of rows with area that wrote ONE polygon is not walked; one that wrote two, or holds a row of no
    area, is -- and the walk counter does not move either way (W324)."""
    _kernel.port_p2_merge_group_work(reset=True)
    _kernel.port_p2_contributor_walks(reset=True)
    _kernel.port_p2_merge_groups(_source(FIXTURES["overlapping"] + [_box(100, 0, 110, 10)]))
    assert _kernel.port_p2_merge_group_work(reset=True) == (1, 2, 2, 0, 0)
    _kernel.port_p2_merge_groups(_source(FIXTURES["boxes in contact, rings apart"]))
    assert _kernel.port_p2_merge_group_work(reset=True) == (1, 1, 0, 1, 2)
    _kernel.port_p2_merge_groups(_source(FIXTURES["zero-area row in the box contact"]))
    assert _kernel.port_p2_merge_group_work(reset=True) == (1, 1, 0, 1, 2)
    assert _kernel.port_p2_contributor_walks(reset=True) == 0


def test_a_held_rectangle_is_a_row_of_its_holders_polygon():
    """A rectangle the merge drops before clustering (inside another row) is listed with the polygon of the row
    that holds it -- through a chain of holders too."""
    _, groups = _kernel.port_p2_merge_groups(_source(FIXTURES["held rectangle"]))
    start, rows = groups.columns()
    assert start.tolist() == [0, 3, 4]
    assert rows.tolist() == [0, 1, 2, 3]


def _random_rings(rng):
    """Small boxes, L shapes, donuts, rows of no area and clockwise rows on a coarse grid, so that rows overlap,
    abut, meet at corners and sit in each other's boxes."""
    rings = []
    for _ in range(int(rng.integers(1, 40))):
        kind = rng.integers(0, 10)
        x0, y0 = (int(v) * 5 for v in rng.integers(0, 16, size=2))
        w, h = (int(v) * 5 for v in rng.integers(1, 5, size=2))
        if kind < 5:
            ring = _box(x0, y0, x0 + w, y0 + h)
        elif kind == 5:
            ring = [(x0, y0), (x0 + 3 * w, y0), (x0 + 3 * w, y0 + 5), (x0 + 5, y0 + 5), (x0 + 5, y0 + 3 * h),
                    (x0, y0 + 3 * h)]
        elif kind == 6:
            ring = [(x0, y0), (x0 + 15, y0), (x0 + 15, y0 + 15), (x0, y0 + 15), (x0, y0 + 5), (x0 + 5, y0 + 5),
                    (x0 + 5, y0 + 10), (x0 + 10, y0 + 10), (x0 + 10, y0 + 5), (x0, y0 + 5)]
        elif kind == 7:
            ring = [(x0, y0), (x0 + w, y0 + h), (x0, y0), (x0 + w, y0 + h)]
        elif kind == 8:
            ring = [(x0, y0), (x0 + w, y0 + h)]
        else:
            ring = list(reversed(_box(x0, y0, x0 + w, y0 + h)))
        rings.append(ring)
    return rings


@pytest.mark.parametrize("seed", range(300))
def test_random_sets_answer_what_the_walk_answers(seed):
    """W326a: random sets of every fixture's kind, byte for byte against the walk."""
    rng = np.random.default_rng(seed)
    assert _differences(_random_rings(rng)) == []


def test_the_comparison_can_fail():
    """The negative control: a group table with one row moved, one with a group boundary moved, and the old
    numbering after a row of two vertices (one short of the region's rows) are each told apart."""
    rings = FIXTURES["overlapping"] + [_box(100, 0, 110, 10)]
    source = _source(rings)
    _, (start, rows) = _walked(source, rings)
    _, groups = _kernel.port_p2_merge_groups(source)
    got_start, got_rows = groups.columns()
    assert np.array_equal(start, got_start) and np.array_equal(rows, got_rows)
    moved = got_rows.copy()
    moved[0], moved[-1] = moved[-1], moved[0]
    assert not np.array_equal(rows, moved)
    shifted = got_start.copy()
    shifted[1] += 1
    assert not np.array_equal(start, shifted)
    # a two-vertex row first: the numbering the walk had (one short after it) differs from the region's rows
    rings = [[(200, 200), (205, 205)]] + rings
    source = _source(rings)
    _, groups = _kernel.port_p2_merge_groups(source)
    region_rows = groups.columns()[1]
    kept = np.flatnonzero(np.array([len(ring) for ring in rings]) >= 3)
    old_rows = np.searchsorted(kept, region_rows).astype(np.int32)    # rank among the rows of 3+ vertices
    assert not np.array_equal(old_rows, region_rows)
    assert _differences(rings) == []


def test_a_short_row_keeps_the_rows_after_it_on_their_properties():
    """The joined properties read through the handback name the region's rows -- the properties' rows -- also
    after a row of fewer than three vertices."""
    from davinci.props import Props

    rings = [[(200, 200), (205, 205)], _box(0, 0, 10, 10), _box(5, 5, 20, 20), _box(40, 0, 50, 10)]
    source = _source(rings)
    props = Props(len(rings))
    props.put("w", np.array([100.0, 1.0, 7.0, 3.0]))
    merged, held = _kernel.port_p2_merge_groups(source)
    got = _kernel.port_p2_merged_properties(source, merged, props, False, held).as_dict()
    assert list(got["w"]) == [7.0, 3.0]
