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
"""``sized`` on a DEEP receiver, against the flat command's own answer.

THE GATE IS ``test_deep_merged``'s, WITH THE OFFSET IN THE MIDDLE: the
deep output's flat image, re-merged, must equal the flat route's sized
answer ring for ring and area for area, and on ``promo`` the deep
output's raw projection must ALREADY be fully fused -- no two sized rings
from different frames may so much as abut. That holds because ``promo``
is Manhattan and every grown corner stays inside its ring's box grown by
the offset, which the halo ``2 max(dx, dy)`` the groups were built at
covers; a miter reaching beyond the offset (a 90-degree tip off the axes,
an acute spike) can make two frames' rows overlap, and only the merged
answer is the flat one then.

THE DISTANCES ARE THE ADVERSARIAL PART. ``promo``'s GA cluster is one
ring 150 dbu from its own image across two placements, so the sweep
brackets 75 = 150/2: below it the images stay apart, at it they abut,
above it they fuse -- the cross-placement fusion that exists in NO
stored frame and reaches the union only through the halo map's
junction-raised resolution. The shrink side brackets collapses
(PLEAF's 260-wide ring dies at -130) for the loop-cancellation the
offset kernel is built on, running in a resolved frame.
"""

import numpy as np
import pytest

from test_deep_merged import _merge_projection


def _flat_oracle(layer, *args):
    """The flat sized answer, from the projection.

    Notes
    -----
    AGAINST ITS OWN FLAT FORM. The C++ route sizes a deep receiver per
    frame with its own sizer, and is held to what it answers on the
    flattened layer. On ``mirrorall`` under octagon_limit and acute_limit
    growth that sizer (deep and flat alike) lands on KLayout 0.30.9's
    answer exactly -- every case of this file, measured against KLayout's
    deep ``sized``.
    """
    fl = layer.flatten()
    flat = type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes).astype(np.int64))
    return flat.sized(*args)


def _deep_layer(opened, name, lay=5):
    layout = opened(name)
    layer = layout.read_layer(lay, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    return layer


# 75 is GA's fusing offset (gap 150), 100 is JC's in-frame pair (gap
# 200); -130 consumes PLEAF's 260-wide ring. Each is bracketed a dbu
# to both sides where a boundary hides.
_DISTANCES = (-0.130, -0.075, -0.010, 0.0, 0.074, 0.075, 0.076,
              0.100, 0.101, 0.250)


@pytest.mark.parametrize("d", _DISTANCES)
def test_deep_sized_projects_to_the_flat_size(opened, d, monkeypatch):
    # The per-frame route under test: on the C++ route a shrink of an
    # unmerged read would otherwise be merged first and answered flat
    # (test_cpproute_deep_sized holds that answer to KLayout's).
    from davinci import _cppfilters

    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", False)
    layer = _deep_layer(opened, "promo")
    got = layer.sized(d)
    assert got._deep_rows                            # noqa: SLF001
    want = _flat_oracle(layer, d)
    want_n, want_a2 = _merge_projection(want.x, want.y, want.sizes)
    gf = got.flatten()
    got_n, got_a2 = _merge_projection(gf.x, gf.y, gf.sizes)
    assert (got_n, got_a2) == (want_n, want_a2)
    # THE STRONGER HALF: no fusion was left to the projection.
    assert int(np.asarray(gf.sizes).size) == want_n


def test_ga_fuses_exactly_at_the_halo_boundary(opened):
    """One ring below the boundary, one ring fewer above it -- the
    fusion across placements happened, and only it."""
    layer = _deep_layer(opened, "promo")
    apart = layer.sized(0.074).flatten()
    fused = layer.sized(0.076).flatten()
    n_apart = int(np.asarray(apart.sizes).size)
    n_fused = int(np.asarray(fused.sizes).size)
    assert n_apart - n_fused == 1
    # AT the boundary the sized images abut, and the union merges an
    # abutment: 75 answers like 76, not like 74.
    at = layer.sized(0.075).flatten()
    assert int(np.asarray(at.sizes).size) == n_fused


def test_a_zero_offset_is_the_deep_merge(opened):
    layer = _deep_layer(opened, "promo")
    got = layer.sized(0.0)
    assert got._deep_rows                            # noqa: SLF001
    gf = got.flatten()
    mf = layer.merged().flatten()
    assert _merge_projection(gf.x, gf.y, gf.sizes) == \
        _merge_projection(mf.x, mf.y, mf.sizes)


def test_an_anisotropic_offset_measures_where_axes_survive(opened):
    """``skiplev`` is placed R0 only, so dx and dy mean the same thing
    in every frame and the anisotropic form runs deep exactly."""
    layer = _deep_layer(opened, "skiplev")
    got = layer.sized(0.050, 0.120)
    assert got._deep_rows                            # noqa: SLF001
    want = _flat_oracle(layer, 0.050, 0.120)
    gf = got.flatten()
    assert _merge_projection(gf.x, gf.y, gf.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)


def test_an_anisotropic_offset_under_a_quarter_turn_is_sized_as_the_flat_layout(opened):
    """An axis-swapping image gets its offset in the top frame."""
    layer = _deep_layer(opened, "promo")
    got = layer.sized(0.010, 0.020).flatten()
    want = _flat_oracle(layer, 0.010, 0.020)
    assert _merge_projection(got.x, got.y, got.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)


def test_a_magnified_placement_is_sized_as_the_flat_layout(opened):
    """The offset is measured after the placement magnifies its image."""
    layer = _deep_layer(opened, "nest")
    got = layer.sized(0.050).flatten()
    want = _flat_oracle(layer, 0.050)
    assert _merge_projection(got.x, got.y, got.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)


@pytest.mark.parametrize("mode", ["no_limit", "square_limit"])
def test_the_integer_footed_modes_ride_rotated_frames(opened, mode):
    """Ortho geometry offset in these modes lands on integers, so the
    quarter-turn and mirrored placements of ``promo`` carry it."""
    layer = _deep_layer(opened, "promo")
    got = layer.sized(0.060, mode)
    want = _flat_oracle(layer, 0.060, mode)
    gf = got.flatten()
    assert _merge_projection(gf.x, gf.y, gf.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)


@pytest.mark.parametrize("name", ["promo", "promo2", "twins", "mirrorall"])
@pytest.mark.parametrize("mode", ["diamond_limit", "octagon_limit",
                                  "acute_limit"])
@pytest.mark.parametrize("d", [0.060, 0.137, -0.010])
def test_a_beveling_mode_rides_rotated_frames_per_class(opened, name,
                                                        mode, d):
    """The cap construction rounds feet the placement group does not
    carry (measured divergent by the e4 sweep), so each frame is
    offset in the orientation of each class of its images -- where
    the flat route offsets them -- and turned back; a frame placed in
    two classes answers per image. promo's MR cluster is placed plain
    AND under R180+mirror, the torn case."""
    layer = _deep_layer(opened, name)
    got = layer.sized(d, mode)
    want = _flat_oracle(layer, d, mode)
    gf = got.flatten()
    assert _merge_projection(gf.x, gf.y, gf.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)
    assert want.size > 0


@pytest.mark.parametrize("mode", ["octagon_limit", "acute_limit"])
@pytest.mark.parametrize("d", [0.060, 0.137])
def test_mirrorall_growth_is_klayouts(layouts, opened, d, mode):
    """Four of the asks above, held to KLayout 0.30.9's deep ``sized`` of
    the same file, merged: the C++ route's sizer answers them exactly
    (empty XOR), deep and flat alike."""
    import klayout.db as kdb

    layer = _deep_layer(opened, "mirrorall")
    got = layer.sized(d, mode).flatten()

    layout = kdb.Layout()
    layout.read(layouts["mirrorall"])
    store = kdb.DeepShapeStore()       # held: the deep regions live in it
    deep = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(5, 0)),
                      store)
    code = ("diamond_limit", "octagon_limit", "square_limit",
            "acute_limit", "no_limit").index(mode)
    answer = deep.sized(round(d / layout.dbu), code)
    answer.flatten()
    want = kdb.Region(list(answer.each())).merged()
    del answer, deep, store

    x, y = np.asarray(got.x).tolist(), np.asarray(got.y).tolist()
    ours = kdb.Region()
    end = 0
    for size in np.asarray(got.sizes).tolist():  # loop-ok: a few rings
        ours.insert(kdb.Polygon([kdb.Point(a, b) for a, b in
                                 zip(x[end:end + size], y[end:end + size])],
                                True))
        end += size
    xor = ours.merged() ^ want
    assert want.count() > 0
    assert xor.is_empty()


@pytest.mark.parametrize("mode", ["diamond_limit", "octagon_limit",
                                  "acute_limit", "no_limit"])
def test_every_mode_rides_translation_only_frames(opened, mode):
    """``skiplev`` is placed R0-unmirrored only, and integer
    translation commutes with the whole construction."""
    layer = _deep_layer(opened, "skiplev")
    got = layer.sized(0.060, mode)
    want = _flat_oracle(layer, 0.060, mode)
    gf = got.flatten()
    assert _merge_projection(gf.x, gf.y, gf.sizes) == \
        _merge_projection(want.x, want.y, want.sizes)


def test_a_full_collapse_is_the_empty_layer(opened):
    """Every promo ring is at most 1000 wide, so -501 consumes all."""
    layer = _deep_layer(opened, "promo")
    got = layer.sized(-0.501)
    assert got.size == 0
    want = _flat_oracle(layer, -0.501)
    assert want.size == 0


def test_the_deep_sized_output_takes_the_scalars(opened):
    """The output is deep-generated, and P1's reductions read it."""
    layer = _deep_layer(opened, "promo")
    got = layer.sized(0.060)
    want = _flat_oracle(layer, 0.060)
    assert float(got.area().value) == pytest.approx(
        float(want.area().value))
    assert float(got.perimeter().value) == pytest.approx(
        float(want.perimeter().value))
