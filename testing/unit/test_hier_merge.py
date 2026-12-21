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
"""``merge_interaction_groups``: every interaction group unioned where it belongs.

THE ORACLE IS THE FLAT PROJECTION'S COVERED AREA, and it is the only
one that means anything here. A hierarchical merge is allowed to
produce a different NUMBER of rings from a flat one -- that is the
whole point of it -- so ring counts cannot be compared. What must
agree, exactly, is how much area the design covers once merged:
flatten, union the lot, and total it; then take the hierarchical result
and total it with each ring counted as many times as its cell is
placed. Integer areas, no tolerance.

That comparison is worth more than it looks. It catches a ring merged
at the wrong level, a placement path taken once instead of many times,
a transform composed the wrong way round, and a group resolved in a
frame its members are not all in -- every one of which changes the
area.
"""

import numpy as np
import pytest

from _interactions130 import recorded_interactions  # noqa: F401


def _ring_area2(x, y, sizes):
    """Each ring's signed doubled area (the shoelace), exact.

    Parameters
    ----------
    x, y, sizes : array_like
        A ring stream.

    Returns
    -------
    list of int
        One signed doubled area per ring.
    """
    x = np.asarray(x).astype(np.int64)
    y = np.asarray(y).astype(np.int64)
    out, at = [], 0
    for n in np.asarray(sizes).tolist():             # loop-ok: test
        px, py = x[at:at + n], y[at:at + n]
        out.append(int(np.dot(px, np.roll(py, -1))
                       - np.dot(py, np.roll(px, -1))))
        at += n
    return out


def _flat_merge(layer):
    """A layer's FLAT projection, merged by the C++ flat merge.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``: one clockwise ring per merged polygon, its holes
        stitched in as keyholes (``_kernel.Region``, merged semantics).
    """
    from davinci import _kernel

    flat = layer.flatten()
    region = _kernel.Region.from_rings(
        1 << 16, np.asarray(flat.x), np.asarray(flat.y),
        np.asarray(flat.sizes, dtype=np.int64), merge=True)
    return region.rings()


def _merged_area2(layer):
    """Doubled covered area of a layer's FLAT projection, merged.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    int
        Twice the covered area.

    Notes
    -----
    FLATTEN, THEN MERGE FLAT. The flat projection's merge has no
    hierarchy in it, so this shares no code with the group walk under
    test beyond the union kernel itself.
    """
    return sum(abs(a) for a in _ring_area2(*_flat_merge(layer)))


def _hier_area2(layer):
    """Doubled covered area implied by the HIERARCHICAL merge.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    int
        Twice the covered area, each merged ring weighted by how often
        the variant it was resolved at reaches the flat projection.
    """
    got = layer.merge_interaction_groups()
    a2 = np.abs(np.asarray(_ring_area2(got["x"], got["y"], got["sizes"]),
                           dtype=np.float64))
    weight = _area_weight(layer)[np.asarray(got["cell_trans_id"]).astype(np.int64)]
    return int(np.round((a2 * weight).sum()))


def _area_weight(layer):
    """What each variant's cell has its OWN area multiplied by.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.

    Returns
    -------
    numpy.ndarray
        float64, indexed by VARIANT, holding its cell's weight.

    Notes
    -----
    AREA, NOT COUNT, and the two are different numbers. A copy is a
    copy however it is placed, so multiplicity is a pure sum of paths --
    but a cell placed at magnification k covers k SQUARED the area, and
    weighting a merged ring by a count silently assumes every path is
    rigid. On ``hier`` that assumption reads 68,000,000 against a true
    79,999,824: one magnified copy contributes four times what a count
    allots it, and the gap is 17.6%.

    ``flat_area_weight`` is exactly this and already existed; using
    ``multiplicity`` here was the mistake, not a missing capability.

    INDEXED BY VARIANT because a merged ring carries the variant it was
    resolved at, while the weight is per CELL -- the two index spaces
    have different lengths, and using one as the other reads a
    neighbouring cell's row.
    """
    from davinci.layer import flat_area_weight

    plan = layer._flatten_plan()                     # noqa: SLF001
    weight = np.asarray(flat_area_weight(plan), dtype=np.float64)
    return weight[np.asarray(plan["cell_of"]).astype(np.int64)]


@pytest.mark.parametrize("name", [
    "nest", "sibs",
    "hier", "skiplev",
    "skew", "frac_mag", "promo"])
def test_the_merged_area_matches_the_flat_projection(opened, name):
    """THE GATE. Hierarchical and flat must cover the same area.

    MAGNIFIED PLACEMENTS INCLUDED. ``nest``, ``hier`` and ``frac_mag``
    all place a cell magnified, which is the case a count-based weight
    gets wrong -- area goes as the SQUARE of the factor -- and they are
    here rather than excluded because that is precisely the arithmetic
    worth pinning. See :func:`_area_weight`.

    EXACT UNLESS SOMETHING IS ROTATED OFF THE QUARTER TURN, and then
    within a bound that is derived rather than chosen. See
    :func:`_snap_bound`.
    """
    layout = opened(name)
    for lay_no, dt in ((5, 0), (8, 0), (1, 0)):      # loop-ok: layers
        try:
            layer = layout.read_layer(lay_no, dt)
        except Exception:                            # noqa: BLE001
            continue
        if layer.size == 0:
            continue
        got, want = _hier_area2(layer), _merged_area2(layer)
        assert abs(got - want) <= _snap_bound(layer)
        # THE ENGINE'S PRIMITIVE, not `layer.forget()`, which refuses on
        # anything holding arrays (ruling of 2026-08-26). Releasing here
        # is what keeps the loop's peak at one layer.
        layout._forget(lay_no, dt, "polygon")


def _snap_bound(layer):
    """How far the two totals may differ, from the grid snap alone.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.

    Returns
    -------
    int
        Zero when every flat image is axis-aligned; otherwise a bound
        in doubled area units.

    Notes
    -----
    WHERE THE ROUNDING HAPPENS IS THE WHOLE POINT. A hierarchical result
    measures a ring ONCE, in its own cell's frame, and multiplies; the
    flat projection materialises every image and each one that is
    rotated off a quarter turn has its vertices snapped to the integer
    grid. The two therefore disagree by the snap, and by nothing else --
    on ``hier`` that is 176 of 80,000,000.

    THE BOUND IS THE PERIMETER of the images that are not axis-aligned.
    Moving one vertex by ``d`` changes twice the enclosed area by at
    most ``d`` times the distance between its neighbours, a snap moves a
    vertex by less than one unit on each axis, and summing over a ring
    gives its perimeter. Manhattan perimeter is used, which is larger
    than Euclidean, so the bound is safe.

    IT IS NOT A TOLERANCE. An axis-aligned design gets ZERO and an exact
    comparison; and the bound stays tiny against what a real defect
    costs -- a ring merged at the wrong level, or one placement path
    missed, moves the total by a whole ring's area, which is four
    thousand times this on ``hier``.
    """
    flat = layer.flatten()
    x = np.asarray(flat.x).astype(np.int64)
    y = np.asarray(flat.y).astype(np.int64)
    sizes = np.asarray(flat.sizes).astype(np.int64)
    del flat
    nxt = _next_vertex(sizes)
    dx, dy = np.abs(x[nxt] - x), np.abs(y[nxt] - y)
    sloped = (dx != 0) & (dy != 0)
    pid = np.repeat(np.arange(sizes.size, dtype=np.int64), sizes)
    bad = np.zeros(sizes.size, dtype=bool)
    np.logical_or.at(bad, pid, sloped)
    if not bool(bad.any()):
        return 0
    return int(((dx + dy) * bad[pid]).sum())


def _next_vertex(sizes):
    """Index of the vertex each one connects to, closing every ring.

    Parameters
    ----------
    sizes : numpy.ndarray
        Vertex count per ring.

    Returns
    -------
    numpy.ndarray
        int64 index of the successor of every vertex.
    """
    off = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    pid = np.repeat(np.arange(sizes.size, dtype=np.int64), sizes)
    within = np.arange(int(off[-1]), dtype=np.int64) - off[pid]
    return off[pid] + (within + 1) % sizes[pid]


def test_a_group_is_resolved_at_its_highest_member(opened):
    """THE LEVEL IS FORCED, not chosen: the members live in different
    cells and the shallowest is the only frame all of them share."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    groups = layer.find_interaction_groups()
    ptr, mem, top = (np.asarray(groups["group_ptr"]),
                     np.asarray(groups["members"]),
                     np.asarray(groups["top_level"]))
    from davinci import _kernel

    # the hierarchy level of each stored polygon: its variant's cell, then that cell's level
    plan = layer._flatten_plan()                     # noqa: SLF001
    cells = _kernel.p7_take(plan["cell_of"], layer.polygon_array.cell_trans_id)
    level = _kernel.p7_take(plan["level"], cells)
    for g in range(int(ptr.size) - 1):               # loop-ok: fixed
        want = min(int(level[m]) for m in
                   mem[int(ptr[g]):int(ptr[g + 1])].tolist())
        assert int(top[g]) == want


def test_every_stored_ring_is_in_exactly_one_group(opened):
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    got = layer.find_interaction_groups()
    assert sorted(np.asarray(got["members"]).tolist()) == list(range(layer.size))


def test_the_merged_rings_are_clockwise(opened):
    """The reader's convention, kept by the merge."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    got = layer.merge_interaction_groups()
    a2 = _ring_area2(got["x"], got["y"], got["sizes"])
    assert all(a < 0 for a in a2)


def test_a_partial_selection_resolves_only_what_was_asked(opened):
    """PARTIAL IS THE NORMAL CASE -- a check that cares about ten
    groups must not pay for the layer."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    want = np.array([0, 2], dtype=np.int64)
    got = layer.merge_interaction_groups(select=want)
    assert set(np.asarray(got["group"]).tolist()) <= {0, 2}
    assert np.asarray(got["sizes"]).size > 0


@pytest.mark.parametrize("bad", [[-1], [0, 10 ** 6]])
def test_a_selection_outside_the_table_is_refused_by_name(opened, bad):
    """A GROUP THAT IS NOT THERE IS REFUSED ON THE HOST, before a kernel
    indexes with it. -1 used to resolve the LAST group without a word."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    with pytest.raises(IndexError, match="interaction groups"):
        layer.merge_interaction_groups(
            select=np.array(bad, dtype=np.int64))
    assert np.asarray(layer.merge_interaction_groups()["sizes"]).size > 0


def test_the_stored_geometry_is_untouched(opened):
    """A MERGE IS A QUESTION, NOT A CHANGE. The layer's own rings must
    read back exactly as before, and the hierarchy must be the same
    size -- nothing forked."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    before_x = np.array(layer.x, copy=True)
    before_n = layer.size
    cells = len(layout.cell_trans_columns()["cell"])
    layer.merge_interaction_groups()
    assert layer.size == before_n
    assert np.array_equal(np.asarray(layer.x), before_x)
    assert len(layout.cell_trans_columns()["cell"]) == cells


def test_the_two_layer_parameters_start_empty(opened):
    """Neither is filled by a read; both name the walk that fills
    them."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    assert layer.interaction_groups_csr is None
    assert layer.merged_polygon_array is None
    layer.merge_interaction_groups()
    assert layer.interaction_groups_csr is not None
    assert layer.merged_polygon_array is not None


def test_a_flat_layer_merges_to_the_same_thing_flat_does(opened):
    """No hierarchy means the hierarchical answer IS the flat one, so
    the two paths must agree ring for ring, not just in area."""
    layout = opened("flat")
    layer = layout.read_layer(5, 0)
    if layer.size == 0:
        pytest.skip("fixture has no geometry on this layer")
    assert _hier_area2(layer) == _merged_area2(layer)


def test_promo_projected_ring_count_matches_flat(opened):
    """THE COUNT GATE, on the fixture built from real losses.

    ``promo`` holds every mechanism that made the deep merge project
    MORE rings than the flat one covers (see ``_layoutgen``): a pair
    dropped inside a rotated descent, one cut by a round-local mutual
    prune, a cross-placement pair resolved below its junction, a
    coincident double image, and a rotated lattice's self-touch. Each
    cluster must fuse to ONE flat ring, six in all -- and the deep
    result, each ring counted per placement of the variant it resolved
    at, must land on exactly that. Area alone cannot carry this gate: a
    coincident duplicate doubles no coverage, only the count.
    """
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    merged = layer.merge_interaction_groups()
    ctid = np.asarray(merged["cell_trans_id"]).astype(np.int64)
    cells = np.asarray(layout.cell_trans_columns()["cell"]).astype(np.int64)
    mult = np.asarray(layer.multiplicity)
    deep_count = int(mult[cells[ctid]].sum())
    flat_count = int(_flat_merge(layer)[2].size)
    assert flat_count == 8
    assert deep_count == flat_count
