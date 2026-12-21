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
"""``polygons`` -- each edge pair as the polygon spanned by its two edges.

The reference's ``EdgePairs#polygons(e)``: the pair NORMALISED (both
edges antiparallel, the loop clockwise), each non-degenerate edge
extended by ``e`` at both ends and shifted ``e`` outwards, the four
endpoints a hull, and a hull the compression leaves with fewer than
three vertices DROPPED -- so at ``e = 0`` a coincident pair, a point
pair and a pair sharing a line produce nothing, and the ported decks
write ``.polygons(0.001)`` sixty times. Every stored answer is KLayout
0.30.9's, both containers; the kernel block replays 1,034 hand-built
pairs through the reference's own scripting API, and the blocks below
isolate one shape each.
"""

import davinci
import numpy as np
import pytest
from davinci import _kernel as _geometry_kernel

import _cmdpairconv as pc
import _cmdpairs as cp
from test_flatoracle_polygons import ADJUDICATED_ON_CPP


ORACLE = pc.load("polygons")

#: The largest enlargement the rounding is proven for (``_kernel.pair_polygons``
#: answers None past ``2**30``): an offset is ``a * e / sqrt(R)`` with
#: ``|a| < 2**31``, so ``2 |a e| < 2**62`` holds up to here.
E_MAX = 1 << 30
TABLE = pc.load_pair_table()


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request):
    """The case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


#: KLayout 0.30.9's answers Davinci does not give. The stored answer was
#: re-run on KLayout 0.30.9 on 15 Dec 2026 (native build and wheel agree)
#: and regenerated from its output; the difference is recorded, not waived.
DAVINCI_DIFFERS = {
    "layer_222_0": "the bow-tie's merge: KLayout 0.30.9 answers 24,237,513 dbu^2, "
                   "Davinci 24,237,512 (one dbu^2 at the self-intersection)",
}


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record, request):
    # Pair conversion uses the native union on every route. Its bow-tie
    # and square-metric answers match the stored reference exactly.
    if record["category"] in DAVINCI_DIFFERS:
        request.applymarker(pytest.mark.xfail(strict=True, reason=DAVINCI_DIFFERS[record["category"]]))
    pc.assert_record(record, case, ADJUDICATED_ON_CPP)


def _columns(records):
    """The table's pairs as eight int64 host columns and the symmetric flags."""
    first = tuple(np.array([r["first"][k] for r in records], dtype=np.int64)
                  for k in range(4))
    second = tuple(np.array([r["second"][k] for r in records], dtype=np.int64)
                   for k in range(4))
    return first, second, np.array([r["symmetric"] for r in records], dtype=bool)


def _by_name(name):
    return next(r for r in TABLE["pairs"] if r["name"] == name)


def _kernel(first, second, e):
    """The compiled pair kernel (``_kernel.pair_polygons``, the command's own) on host columns."""
    got = _geometry_kernel.pair_polygons(first, second, e)
    assert got is not None, "inside the proven bound"
    return tuple(np.asarray(c) for c in got)


def _rings_of(name, e):
    """The kernel's rings for one named pair, exact sequences."""
    r = _by_name(name)
    f = tuple(np.array([v], dtype=np.int64) for v in r["first"])
    s = tuple(np.array([v], dtype=np.int64) for v in r["second"])
    x, y, sizes, keep = _kernel(f, s, e)
    return pc._rings(x.tolist(), y.tolist(), sizes.tolist()), bool(keep[0])


class TestTheKernel:
    """The reference's own API, 1,034 hand-built pairs, six enlargements -- on the compiled kernel."""

    @pytest.mark.parametrize("e", TABLE["e_values"])
    def test_every_hand_built_pair(self, e):
        records = TABLE["pairs"]
        first, second, _sym = _columns(records)
        x, y, sizes, keep = _kernel(first, second, e)
        rings = pc._rings(x.tolist(), y.tolist(), sizes.tolist())
        # the rings come back in row order; re-associate by walking the
        # kept rows in order, since _rings sorted them
        x, y, sizes = x.tolist(), y.tolist(), sizes.tolist()
        got, off = [], 0
        for n in sizes:                                 # loop-ok: rows
            got.append([[x[i], y[i]] for i in range(off, off + n)])
            off += n
        keep = keep.tolist()
        k, bad = 0, []
        for r, kept in zip(records, keep):              # loop-ok: rows
            want = r["polygons"][str(e)]
            mine = [got[k]] if kept else []
            k += kept
            if mine != want:
                bad.append(r["name"])
        assert not bad, f"e={e}: {len(bad)} of {len(records)} differ, first {bad[:5]}"
        assert len(rings) == sum(1 for r in records if r["polygons"][str(e)])

    def test_the_split_of_the_table(self):
        records = TABLE["pairs"]
        first, second, sym = _columns(records)
        lo, hi = _host_split(first, second, sym)
        lo, hi = np.stack(lo, 1).tolist(), np.stack(hi, 1).tolist()
        for r, a, b in zip(records, lo, hi):            # loop-ok: rows
            # the reference's first is what was INSERTED first, symmetric
            # or not, and so is ours: the pair's own order (decision 349)
            assert [a] == r["first_edges"] and [b] == r["second_edges"], r["name"]

    def test_a_coincident_pair_vanishes_at_zero_and_is_a_strip_at_one(self):
        rings, kept = _rings_of("coincident_anti", 0)
        assert rings == [] and not kept
        rings, kept = _rings_of("coincident_anti", 1)
        assert kept and rings == [[[-1, -1], [-1, 1], [11, 1], [11, -1]]]

    def test_a_point_pair_is_a_box_of_half_width_e(self):
        assert _rings_of("point_point_same", 0) == ([], False)
        rings, _ = _rings_of("point_point_same", 1)
        assert rings == [[[2, 3], [2, 5], [4, 5], [4, 3]]]
        rings, _ = _rings_of("point_point_diff", 1)
        assert rings == [[[4, 3], [2, 5], [7, 10], [9, 8]]]

    def test_two_edges_sharing_an_endpoint_make_a_triangle(self):
        rings, _ = _rings_of("share_end_L", 0)
        assert rings == [[[0, 0], [10, 10], [10, 0]]]
        rings, _ = _rings_of("share_end_L", 1)
        assert rings == [[[-1, -1], [11, 11], [11, -1]]]

    def test_parallel_and_antiparallel_edges_normalise_to_one_quad(self):
        assert _rings_of("parallel_same_dir", 0) == _rings_of("antiparallel_h", 0)
        assert _rings_of("antiparallel_h", 0)[0] == [[[0, 0], [0, 5], [10, 5], [10, 0]]]

    def test_a_sloped_pair_is_enlarged_with_the_reference_rounding(self):
        rings, _ = _rings_of("sloped_45_anti", 1)
        assert rings == [[[10, -1], [-1, 0], [30, 31], [31, 20]]]
        rings, _ = _rings_of("big_sloped_hairline", 1)
        assert rings == [[[-900, -701], [-900, -699], [799, 502], [801, 500]]]

    def test_a_negative_enlargement_shrinks_and_can_turn_the_edge(self):
        rings, _ = _rings_of("unit_short", -1)
        assert rings == [[[0, -1], [0, 2], [1, 2], [1, -1]]]

    def test_a_crossing_pair_is_a_bow_tie_the_reference_reverses(self):
        rings, _ = _rings_of("crossing_x", 0)
        assert rings == [[[0, 0], [10, 10], [0, 10], [10, 0]]]

    def test_an_enlargement_past_the_proven_bound_is_refused(self):
        # the compiled kernel refuses by answering None (the command then
        # refuses the call)
        f = tuple(np.array([v], dtype=np.int64) for v in (0, 0, 10, 0))
        s = tuple(np.array([v], dtype=np.int64) for v in (10, 5, 0, 5))
        assert _geometry_kernel.pair_polygons(f, s, E_MAX + 1) is None
        assert _geometry_kernel.pair_polygons(tuple(t + (1 << 30) for t in f), s, 0) is None


class TestTheCommand:
    """What a ``polygons`` answer is."""

    def test_it_is_an_owning_merged_polygon_layer(self, case):
        pairs = case["a"].width(0.5, davinci.angle_limit(180))
        got = pairs.polygons()
        assert got.lay_type == "polygon" and not got.is_ref
        assert got.lay_id is not None
        # one raw ring per pair, and the merge joins the overlapping ones
        assert len(pc.kernel_rings(pairs, 0)) == pairs.size
        assert got.size < pairs.size

    def test_e_is_microns(self, case):
        og = case["a"].ongrid(0.005)
        assert og.polygons().size == 0
        got = og.polygons(0.001)
        assert got.size == og.size == 7
        assert got.area().value == 7 * 4
        assert og.polygons("0.001").size == 7

    def test_a_reference_receiver_answers_for_its_rows(self, case):
        og = case["a"].ongrid(0.005)
        assert og.select([0, 3]).polygons(0.001).size == 2

    def test_a_negative_enlargement_shrinks(self, case):
        sp = case["a"].space(0.5)
        assert sp.polygons(-0.05).area().value < sp.polygons().area().value

    def test_refusals(self, case):
        with pytest.raises(TypeError):
            case["a"].polygons()
        with pytest.raises(TypeError):
            case["ae"].polygons()
        sp = case["a"].space(0.5)
        with pytest.raises((TypeError, ValueError)):
            sp.polygons("wide")
        with pytest.raises(TypeError):
            sp.polygons(True)
        with pytest.raises(OverflowError):
            sp.polygons(1 << 31)


def _host_split(first, second, symmetric):
    """The kernel's split of a pair table: each pair in its own order (decision 349).

    Returns
    -------
    tuple
        ``(lo, hi)``, four int64 columns each (``_kernel.facade_split_pairs``,
        what ``first_edges`` / ``second_edges`` read).
    """
    from davinci import _kernel

    rows = _kernel.facade_sequence(len(first[0]), increment=True)
    lo = _kernel.facade_split_pairs((*first, *second), symmetric, rows, 0)
    hi = _kernel.facade_split_pairs((*first, *second), symmetric, rows, 1)
    return lo[1:], hi[1:]
