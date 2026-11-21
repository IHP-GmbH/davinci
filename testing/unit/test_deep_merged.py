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
"""``merged()`` on a DEEP receiver, and the filters over its output.

THE GATE IS THE PROJECTION, TWICE OVER. A deep merge is allowed a
different ring COUNT from a flat one -- that is its point -- so the
assertions here project: the deep output's flat image, re-merged, must
equal the flat oracle ring for ring and area for area; and the deep
output's raw projection must ALREADY be fully fused (projecting it adds
no merging), which is the stronger statement that every cross-placement
contact was resolved somewhere above its junction.

THE OUTPUT IS A NEW KIND OF LAYER -- deep-generated: rows a command
computed that still sit in their cells' own frames, registered with
``deep_rows`` so the router reads the hierarchy honestly instead of
taking "generated" as "flat". The tests at the bottom pin that
distinction, because it is load-bearing for every command run on a
merged result.
"""

import numpy as np
import pytest


def _merged_rings(x, y, sizes):
    """The merged rings of a flat set: ``(x, y, sizes)`` int64 arrays.

    The C++ flat merge (``_kernel.Region``, merged semantics): one
    clockwise ring per polygon, its holes stitched in as keyholes.
    """
    from davinci import _kernel

    region = _kernel.Region.from_rings(1 << 16, np.asarray(x), np.asarray(y),
                                       np.asarray(sizes, dtype=np.int64),
                                       merge=True)
    return region.rings()


def _edge_signature(x, y, sizes):
    """The merged geometry's boundary as maximal collinear segments,
    sorted -- an oracle that sees SHAPE where count-and-area sees
    only size, and sees THROUGH the merge's representation: a
    keyhole's cut line is walked twice (out and back) and dropped by
    its even multiplicity, and a boundary edge the cut splits is
    re-joined by the union of intervals along its line."""
    from collections import Counter, defaultdict
    from math import gcd

    mx, my, msz = _merged_rings(x, y, sizes)
    off = np.concatenate(([0], np.cumsum(msz))).tolist()
    seen = Counter()
    xs, ys = mx.tolist(), my.tolist()
    for r in range(int(msz.size)):                   # loop-ok: test
        a, b = int(off[r]), int(off[r + 1])
        for k in range(a, b):                        # loop-ok: test
            j = a + (k + 1 - a) % (b - a)
            p, q = (xs[k], ys[k]), (xs[j], ys[j])
            if p != q:
                seen[p + q if p <= q else q + p] += 1
    lines = defaultdict(list)
    for (x1, y1, x2, y2), n in seen.items():         # loop-ok: test
        if n % 2 == 0:
            continue
        dx, dy = x2 - x1, y2 - y1
        g = gcd(abs(dx), abs(dy))
        dx, dy = dx // g, dy // g
        if (dx, dy) < (0, 0) or (dx == 0 and dy < 0):
            dx, dy = -dx, -dy
        c = dx * y1 - dy * x1
        t1, t2 = dx * x1 + dy * y1, dx * x2 + dy * y2
        lines[(dx, dy, c)].append((min(t1, t2), max(t1, t2)))
    out = []
    for key, spans in lines.items():                 # loop-ok: test
        spans.sort()
        lo, hi = spans[0]
        for a, b in spans[1:]:                       # loop-ok: test
            if a <= hi:
                hi = max(hi, b)
            else:
                out.append(key + (lo, hi))
                lo, hi = a, b
        out.append(key + (lo, hi))
    return sorted(out)


def _merge_projection(x, y, sizes):
    """Ring count and doubled area of a flat set, merged flat."""
    mx, my, msz = _merged_rings(x, y, sizes)
    a2, at = 0, 0
    for n in msz.tolist():                           # loop-ok: test
        px, py = mx[at:at + n], my[at:at + n]
        a2 += abs(int(np.dot(px, np.roll(py, -1))
                      - np.dot(py, np.roll(px, -1))))
        at += n
    return int(msz.size), a2


@pytest.mark.parametrize("name,lay", [("promo", 5), ("nest", 5),
                                      ("skiplev", 5)])
def test_deep_merged_projects_to_the_flat_merge(opened, name, lay):
    layout = opened(name)
    layer = layout.read_layer(lay, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    m = layer.merged()
    assert m._deep_rows                              # noqa: SLF001
    fl = layer.flatten()
    want_n, want_a2 = _merge_projection(fl.x, fl.y, fl.sizes)
    mf = m.flatten()
    got_n, got_a2 = _merge_projection(mf.x, mf.y, mf.sizes)
    assert (got_n, got_a2) == (want_n, want_a2)
    # THE STRONGER HALF: the deep output's projection is ALREADY
    # fused -- re-merging it merged nothing.
    assert int(np.asarray(mf.sizes).size) == want_n


def test_the_promo_projection_is_fully_fused(opened):
    """Eight flat rings: six fused clusters, each a mechanism that
    once produced phantoms, plus GA's two near-miss images, which must
    NOT fuse (see ``_layoutgen._build_promo``)."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    m = layer.merged()
    assert m.count() == 8


def test_a_dead_sibling_top_does_not_poison_the_walk(opened):
    """A second top sharing cells with the chosen one must change
    NOTHING: its placements weigh zero in the arithmetic, and after
    the plan prunes them (e4 sweep find, 2026-09-08) the walk agrees
    -- this merged() raised "a group member is not reachable from the
    level its group resolves at" before the pruning."""
    layout = opened("twintop", top_cell="WTOP")
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    m = layer.merged()
    assert m._deep_rows                              # noqa: SLF001
    fl = layer.flatten()
    want = _merge_projection(fl.x, fl.y, fl.sizes)
    mf = m.flatten()
    assert _merge_projection(mf.x, mf.y, mf.sizes) == want
    # The dead placements weigh zero on the scalar side too.
    assert layer.count() == int(np.asarray(fl.sizes).size)


def test_deep_merged_carries_the_deep_flag_through_the_store(opened):
    """A reference onto the merged output must read as deep-generated
    too -- the flag lives on the record a reference resolves through."""
    from davinci import flatness

    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    m = layer.merged()
    ref = m.select(np.array([0, 1]))
    assert not flatness._generated(ref)              # noqa: SLF001
    assert not flatness._generated(m)                # noqa: SLF001


def test_overlap_two_on_a_deep_receiver(opened):
    """JC's two rings overlap only ACROSS the two placements, so the
    ground two images share exists nowhere inside one frame -- an
    overlap-2 answer that is empty unless the junction machinery
    materialised both images somewhere above it."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    m2 = layer.merged(2)
    fl = layer.flatten()
    flat = type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes, dtype=np.int64))
    want = flat.merged(2)
    assert m2.count() == want.size
    got_a2 = 2 * int(m2.area().value)
    want_a2 = 2 * int(want.area().value)
    assert got_a2 == want_a2


class TestDeepRowFilters:
    """Window filters measured on STORED rows, against the projection.

    The equality asserted is multiplicity-weighted: the deep filter
    selects stored rows, the flat filter selects images, and the deep
    selection's image count must equal the flat row count exactly --
    same rows, counted where they live.
    """

    @pytest.fixture
    def pair(self, opened):
        layout = opened("promo")
        layer = layout.read_layer(5, 0)
        fl = layer.flatten()
        flat = type(layer).from_rings(layer, fl.x, fl.y,
                                      np.asarray(fl.sizes, dtype=np.int64))
        mult = layer.multiplicity
        ct = layout.cell_trans_columns()
        cells = np.asarray(ct["cell"]).astype(np.int64)
        ctid = np.asarray(
            layer.polygon_array.cell_trans_id.astype("int64"))
        w = np.asarray(mult)[cells[ctid]]
        return layer, flat, w

    def _weigh(self, deep_ref, w):
        sel = deep_ref.index_ref if deep_ref.is_ref else \
            np.arange(deep_ref.size)
        return int(w[sel].sum())

    @pytest.mark.parametrize("call", [
        lambda ly: ly.with_area(0.9, None),
        lambda ly: ly.with_area(0.25, 0.9),
        lambda ly: ly.without_area(0.9, None),
        lambda ly: ly.with_perimeter(4.0, None),
        lambda ly: ly.with_bbox_min(0.26, None),
        lambda ly: ly.with_bbox_max(0.5, None),
        lambda ly: ly.rectangles(),
        lambda ly: ly.rectilinear(),
        lambda ly: ly.with_holes(),
        lambda ly: ly.without_holes(1, None),
        lambda ly: ly.with_area_ratio(1.0, None),
        lambda ly: ly.with_bbox_aspect_ratio(1.5, None),
    ], ids=["with_area-lo", "with_area-win", "without_area",
            "with_perimeter", "bbox_min", "bbox_max", "rectangles",
            "rectilinear", "with_holes", "without_holes", "area_ratio",
            "aspect"])
    def test_a_filter_selects_the_same_rows(self, pair, call):
        layer, flat, _w = pair
        # IMAGES OF THE MERGED DEEP SELECTION against the merged flat rows:
        # both sides read the merged polygons, the deep one in the
        # cells' frames and counted where the rows live.
        assert int(call(layer).count()) == call(flat).size

    def test_a_swap_class_measure_answers_per_image_on_a_rotated_design(
            self, pair):
        """promo carries an R90 lattice, and a 90-degree image swaps
        width for height -- so each stored row is measured both ways and
        kept where all its images agree (the C++ frame classes); the images
        of the selection are the flat filter's rows."""
        layer, flat, _ = pair
        assert int(layer.with_bbox_width(1.0, None).count()) == \
            flat.with_bbox_width(1.0, None).size

    def test_a_swap_class_measure_answers_on_an_unrotated_one(self,
                                                              opened):
        layout = opened("skiplev")
        layer = layout.read_layer(5, 0)
        assert layer.flatness_ratio <= 0.9, \
            "fixture stopped being deep; the deep route is no longer tested"
        fl = layer.flatten()
        flat = type(layer).from_rings(layer, fl.x, fl.y,
                                      np.asarray(fl.sizes, dtype=np.int64))
        got = layer.with_bbox_width(0.5, None)
        assert got.size and flat.with_bbox_width(0.5, None).size

    def test_filters_run_on_the_merged_output(self, pair):
        layer, flat, _ = pair
        got = layer.merged().with_area(0.9, None)
        want = flat.merged().with_area(0.9, None)
        assert got.count() == want.size
