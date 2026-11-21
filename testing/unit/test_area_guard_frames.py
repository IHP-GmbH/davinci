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
"""A deep area filter is judged by the frames ITS rows occur in, not the whole layout's.

A stored row's area is its image's area under every quarter-turn, mirrored,
unmagnified placement, so a deep window filter may select stored rows as the
flat filter selects images. The guard that checks this used to ask the whole
layout: one magnified macro anywhere refused every deep area filter of the
design (an IHP chip whose 67/0 rows sit in 112 cells, none of them ever
placed magnified, stopped at its first ``with_area``). It now asks the
placement tree which frames the layer's own rows occur in; magnified rows
are now filtered by their occurrence classes against the same window.
"""

import pytest

import _gdsgen as G
import davinci
from davinci.placement import layout_tree

#: 2 um x 1 um at a 1 nm dbu: 2 um2.
RECT = [(0, 0), (2000, 0), (2000, 1000), (0, 1000)]


def _layout(tmp_path):
    """Open a layout: PLAIN placed four times by quarter turns, BIG four times at mag 2.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the GDS is written.

    Returns
    -------
    davinci.Layout
        The opened layout: 1/0 lives only in PLAIN, 2/0 only in BIG.
    """
    plain = G.structure("PLAIN", G.boundary(1, 0, RECT))
    big = G.structure("BIG", G.boundary(2, 0, RECT))
    places = (G.sref("PLAIN", 0, 0) + G.sref("PLAIN", 10000, 0, angle=90.0)
              + G.sref("PLAIN", 20000, 0, reflect=True)
              + G.sref("PLAIN", 30000, 0, angle=180.0))
    places += b"".join(G.sref("BIG", 10000 * k, 20000, mag=2.0) for k in range(4))
    path = tmp_path / "frames.gds"
    path.write_bytes(G.library(plain + big + G.structure("TOP", places)))
    return davinci.Layout(str(path))


def test_the_tree_tells_the_frames_of_each_layers_rows(tmp_path):
    lay = _layout(tmp_path)
    plain, big = lay.read_layer(1, 0), lay.read_layer(2, 0)
    tree = layout_tree(plain._layout)
    assert tree.frames_of_variants(plain.polygon_array.cell_trans_id) == 1 | 2
    assert tree.frames_of_variants(big.polygon_array.cell_trans_id) & 4
    assert tree.frames_of_variants([]) == 0
    with pytest.raises(IndexError):
        tree.frames_of_variants([10_000])


def test_the_tree_refuses_frames_once_its_layout_is_closed(tmp_path):
    # the tree keeps its layout weakly and the frames are read from the
    # layout's live registry: a closed layout must refuse, not be read
    # (the core layout alone, so no route cache or plan holds it alive)
    import gc

    import numpy as np

    from davinci._core import Layout as CoreLayout, PlacementTree

    _layout(tmp_path)
    core = CoreLayout(str(tmp_path / "frames.gds"))
    tree = PlacementTree(core, -1)
    ids = np.arange(len(core.cell_trans_columns()["cell"]), dtype=np.uint32)
    assert tree.frames_of_variants(ids) != 0
    del core
    gc.collect()
    with pytest.raises(RuntimeError, match="closed"):
        tree.matches_store  # noqa: B018 -- the precondition: the layout is gone
    with pytest.raises(RuntimeError, match="closed"):
        tree.frames_of_variants(ids)


def test_rows_no_magnification_reaches_are_filtered_deep(tmp_path):
    lay = _layout(tmp_path)
    plain = lay.read_layer(1, 0)
    assert plain.flatness_ratio <= 0.9, "the layer routed flat; the case tests nothing"
    # each of the four images is 2 um2: the window keeps them all, the next drops them all
    assert plain.with_area(1.5, 2.5).count() == 4
    assert plain.with_area(2.5, 10.0).count() == 0


def test_rows_under_a_magnification_are_filtered_per_class(tmp_path):
    """The 2 um2 stored row has 8 um2 images under its 2x placements."""
    lay = _layout(tmp_path)
    big = lay.read_layer(2, 0)
    assert big.flatness_ratio <= 0.9, "the layer routed flat; the case tests nothing"
    assert big.with_area(1.5, 10.0).count() == 4
    assert big.with_area(1.5, 5.0).count() == 0


def test_a_turn_selects_only_the_passing_width_images(tmp_path):
    """The class verdict differs under R90, so passing images are generated."""
    lay = _layout(tmp_path)
    plain = lay.read_layer(1, 0)
    answer = plain.with_bbox_width(1.5, 2.5)
    assert answer.count() == 3


def test_a_magnified_shape_predicate_answers_the_projection(tmp_path):
    """A shape predicate under a magnification answers what the flat projection does."""
    big = _layout(tmp_path).read_layer(2, 0)
    assert big.rectilinear().count() == big.flatten().rectilinear().count()
