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
"""``Layout.extent`` is the reference's ``extent``, answered by probing (decision 349).

Rulings 4 and 11 (2026-11-30) made the extent the running box of the layers read, grown by each
read from the origin's point box; ruling 308 dropped the origin. Decision 349 (2026-12-15) restored
the reference's definition -- the chosen top cell's box over every layer and text of the file -- and
asked for it by probing, never by reading: the box is built from the per-cell boxes the open already
holds (hierarchy/klayout_extent.cpp), the reads no longer maintain any box, and no read moves it.

The oracle is the reference itself: its Python module reads the fixture and its top cell's box is
the answer. Covered: every fixture of the former module (quarter-turn and off-quarter placements,
magnified, mirrored, labels, sub-tops of multi-top files), reads in any order not moving it, that
asking reads nothing, int64 coordinates, a magnified placement carried past 32 bits, and one carried
past 64 bits refused.
"""
import itertools

import pytest

from davinci.layout import Layout

pytestmark = pytest.mark.usefixtures("layouts")


def kl_box(path, top=None):
    """The reference's top-cell box, dbu (the oracle)."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(path)
    cell = ly.cell(top) if top else ly.top_cell()
    bb = cell.bbox()
    return None if bb.empty() else (bb.left, bb.bottom, bb.right, bb.top)


def reads_of(layout):
    """Every read the file allows, polygon layers first: ``(kind, layer, datatype)``."""
    polygons = [("polygon", int(lay), int(dt)) for lay, dt in layout.core.layers]  # loop-ok: layers
    labels = [("text", int(lay), int(tt)) for lay, tt in layout.core.label_layers]  # loop-ok: layers
    return polygons + labels


def read(layout, kind, lay, dt):
    """One read."""
    return layout.read_layer(lay, dt) if kind == "polygon" else layout.read_labels(lay, dt)


FIXTURES = (("chip_extent", None), ("placed_extent", None), ("labelled_extent", "TOP"),
            ("labelled_extent", "OTHER"), ("label_only_cell", "TOP"), ("two_top_same", "ALPHA"),
            ("two_top_same", "BETA"), ("skew_sub_tops", "PIN"), ("skew_sub_tops", "BLK"),
            ("labelled_skew", None), ("hier", None), ("mirrorall", None), ("skew", None), ("frac_mag", None))


@pytest.mark.parametrize("name, top", FIXTURES)
def test_the_extent_is_the_references_box_and_reads_never_move_it(layouts, name, top):
    if name not in layouts:
        pytest.fail(f"fixture {name} unavailable")
    layout = Layout(layouts[name], top_cell=top) if top else Layout(layouts[name])
    want = kl_box(layouts[name], top)
    assert layout.extent.coords_dbu == want
    for kind, lay, dt in reads_of(layout):  # loop-ok: the reads
        read(layout, kind, lay, dt)
        assert layout.extent.coords_dbu == want, (kind, lay, dt)


@pytest.mark.parametrize("name, top", [("labelled_extent", "TOP"), ("placed_extent", None), ("skew_sub_tops", "BLK")])
def test_the_order_of_the_reads_does_not_matter(layouts, name, top):
    answers = set()
    first = Layout(layouts[name], top_cell=top) if top else Layout(layouts[name])
    for order in itertools.permutations(reads_of(first)):  # loop-ok: every order
        layout = Layout(layouts[name], top_cell=top) if top else Layout(layouts[name])
        for kind, lay, dt in order:  # loop-ok: the reads
            read(layout, kind, lay, dt)
        answers.add(layout.extent.coords_dbu)
    assert answers == {kl_box(layouts[name], top)}


def test_asking_reads_nothing_and_a_forgotten_read_changes_nothing(layouts):
    layout = Layout(layouts["labelled_extent"], top_cell="TOP")
    for _ in range(3):  # loop-ok: asked again and again
        assert layout.extent.coords_dbu == (-200, 1000, 1000, 1300)
    for lay, dt in layout.core.layers:  # loop-ok: layers
        assert layout.core.store.id_of(lay, dt, "polygon") is None
    for lay, texttype in layout.core.label_layers:  # loop-ok: layers
        assert layout.core.store.id_of(lay, texttype, "text") is None
    held = layout.read_layer(1, 0)
    held.forget()
    assert layout.extent.coords_dbu == (-200, 1000, 1000, 1300)


def test_int64_coordinates_are_kept_exactly(tmp_path):
    from klayout import db

    big = 2_000_000_000
    lay = db.Layout()
    lay.dbu = 0.001
    top = lay.create_cell("TOP")
    top.shapes(lay.layer(1, 0)).insert(db.Box(big, 3, big + 10, 13))
    top.shapes(lay.layer(1, 0)).insert(db.Box(-big, -5, -big + 1, -4))
    path = str(tmp_path / "wide.gds")
    lay.write(path)
    layout = Layout(path)
    assert layout.extent.coords_dbu == (-big, -5, big + 10, 13) == kl_box(path)
    assert layout.extent.width.value == 2 * big + 10


def test_a_magnified_placement_past_32_bits_is_answered_at_64(tmp_path):
    import _gdsgen as G

    box = [(0, 0), (2_000_000, 0), (2_000_000, 2_000_000), (0, 2_000_000)]
    path = tmp_path / "wide.gds"
    path.write_bytes(G.library(G.structure("LEAF", G.boundary(1, 0, box))
                               + G.structure("TOP", G.sref("LEAF", 0, 0, mag=5000.0, angle=30.0))))
    extent = Layout(str(path)).extent
    assert extent.coords_dbu[2] > 2**31
    assert extent.coord_width == 64


def test_a_placement_carried_past_64_bits_is_refused(tmp_path):
    import _gdsgen as G

    box = [(0, 0), (2_000_000, 0), (2_000_000, 2_000_000), (0, 2_000_000)]
    path = tmp_path / "wider.gds"
    path.write_bytes(G.library(G.structure("LEAF", G.boundary(1, 0, box))
                               + G.structure("TOP", G.sref("LEAF", 0, 0, mag=1e15, angle=30.0))))
    with pytest.raises(OverflowError, match="passes 64 bits"):
        Layout(str(path)).extent
