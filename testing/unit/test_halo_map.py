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
"""The HALO MAP: candidate pairs within a distance, found deep.

TWO ONE-SIDED BOUNDS MAKE THE CONTRACT. COMPLETE: every stored pair
with two flat images whose boxes come within the halo -- Chebyshev,
per axis -- must be in the map; a distance check fed an incomplete
candidate set silently passes a violation, which is the one failure a
DRC tool must not have. SOUND AT THE BOX TIER: every pair the map
holds realises at box distance no more than the halo somewhere; the
exact tier is deliberately absent (the checks measure each candidate
exactly), so soundness is asserted against boxes, not geometry.

THE ORACLE is ``test_lazy_merge``'s independent image expansion --
plain python placement recursion, no walk code -- with a brute-force
box-distance pass over the images.
"""

import pytest

from test_lazy_merge import _images


def _oracle_pairs(layout, layer, halo):
    """Stored pairs with some image pair within ``halo``, brute force."""
    src, xs, ys, ns = _images(layout, layer)
    import numpy as np

    off = np.concatenate(([0], np.cumsum(ns)))
    boxes = []
    for k in range(len(src)):
        a, b = off[k], off[k + 1]
        boxes.append((xs[a:b].min(), ys[a:b].min(),
                      xs[a:b].max(), ys[a:b].max()))
    out = set()
    for i in range(len(src)):
        for j in range(i + 1, len(src)):
            if src[i] == src[j]:
                continue
            a, c = boxes[i], boxes[j]
            gap_x = max(a[0], c[0]) - min(a[2], c[2])
            gap_y = max(a[1], c[1]) - min(a[3], c[3])
            if gap_x <= halo and gap_y <= halo:
                out.add((min(src[i], src[j]), max(src[i], src[j])))
    return out


def _map_pairs(layer, halo):
    ia = layer.find_polygon_interactions(halo=halo)
    return set(zip(ia.pid_1.tolist(), ia.pid_2.tolist()))


@pytest.mark.parametrize("name,halo", [
    ("promo", 100), ("promo", 500), ("promo", 5000),
    ("skiplev", 100), ("skiplev", 9500), ("sibs", 250)])
def test_the_halo_map_is_complete(opened, name, halo):
    """Every within-halo pair of the flat projection is a candidate."""
    layout = opened(name)
    layer = layout.read_layer(5, 0)
    want = _oracle_pairs(layout, layer, halo)
    got = _map_pairs(layer, halo)
    missing = want - got
    assert not missing, f"halo map missing {sorted(missing)[:8]}"


@pytest.mark.parametrize("name,halo", [("promo", 100), ("promo", 500),
                                       ("skiplev", 100)])
def test_the_halo_map_is_box_sound(opened, name, halo):
    """No candidate lies beyond the halo at the box tier."""
    layout = opened(name)
    layer = layout.read_layer(5, 0)
    got = _map_pairs(layer, halo)
    wide = _oracle_pairs(layout, layer, halo)
    stray = got - wide
    assert not stray, f"halo map invented {sorted(stray)[:8]}"


def test_the_exact_map_is_untouched_by_a_halo_build(opened):
    """Groups and the merge read the exact map; a proximity pair
    leaking into it would group rings that never touch."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    before = _map_pairs(layer, 0)
    bigger = _map_pairs(layer, 5000)
    after = _map_pairs(layer, 0)
    assert before == after
    assert before <= bigger
    assert len(bigger) > len(before)


def test_a_larger_cached_halo_serves_a_smaller_ask(opened):
    """The cache keeps the largest distance built; a smaller rule gets
    the superset and filters exactly -- the recorded one-map doctrine."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    big = _map_pairs(layer, 5000)
    small = _map_pairs(layer, 100)
    assert small == big                      # served from the cache
    assert layer._halo_map[0] == 5000        # noqa: SLF001


def test_halo_pairs_carry_frames_too(opened):
    """A candidate the checks cannot re-create is a candidate nothing
    can measure -- the halo map records realisations like the exact
    map does."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    layer.find_polygon_interactions(halo=500)
    _, ia, _, frames = layer._halo_map        # noqa: SLF001
    if ia.size:
        cnt = frames["ptr"][1:] - frames["ptr"][:-1]
        assert int(cnt.min()) >= 1


def test_a_magnified_design_refuses_a_halo(opened):
    """A halo is a flat-space distance; a magnified frame rescales it.
    The per-class margins are the study's one sanctioned fork and are
    not built, so the honest answer is the named refusal -- ``nest``
    places at magnification 2 and pins it."""
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    with pytest.raises(NotImplementedError, match="magnified"):
        layer.find_polygon_interactions(halo=100)
