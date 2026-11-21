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
"""``with_bbox_width`` / ``with_bbox_height`` on a DEEP layer under quarter turns.

A 90 or 270 degree placement trades a row's width for its height in that
image, so the stored row's width is not the flat one. The deep filter
measures each stored row both ways and keeps it where every image of its
cell agrees; a row placed both upright and turned with a verdict that
differs between the two is refused by name. This used to refuse every
deep layer whose layout held any quarter turn -- trident's ``Cnt.a``
(``cont_sq.without_bbox_width(0.16)`` over squares, which no turn
changes) was refused there.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci


def _write(path, cells):
    """Write one cell per (w, h, turns) on 1/0, each placed per turn twice.

    Parameters
    ----------
    path : str
        The GDS to write.
    cells : list of tuple
        ``(width, height, rotations)`` -- the rectangle in dbu and the
        quarter-turn codes (0 to 3, counter-clockwise) it is placed
        under.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    l1 = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    for k, (w, h, rots) in enumerate(cells):
        cell = layout.create_cell(f"C{k}")
        cell.shapes(l1).insert(kdb.Box(0, 0, w, h))
        for r, rot in enumerate(rots):
            for copy in range(2):
                top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(
                    rot, False, 2000 * k, 2000 * (2 * r + copy))))
    layout.write(path)


def _boxes(selection):
    """A selection's flat images as sorted boxes -- the answer as geometry.

    The selection is a reference; its merge is an owner that flattens
    (the images here lie 2 um apart, so the merge joins nothing).
    """
    flat = selection.merged().flatten()
    x = np.asarray(flat.x).tolist()
    y = np.asarray(flat.y).tolist()
    out, off = [], 0
    for n in [int(v) for v in np.asarray(flat.sizes)]:
        xs, ys = x[off:off + n], y[off:off + n]
        out.append((min(xs), min(ys), max(xs), max(ys)))
        off += n
    return sorted(out)


def _flat_twin(layer):
    """The same rows flattened: the flat route's receiver."""
    fl = layer.flatten()
    return type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes, dtype=np.int64))


# rotation codes as kdb.Trans takes them: 0 = R0, 1 = R90, 3 = R270
AGREEING = [(100, 300, [0]),           # flat width 100
            (300, 100, [1]),           # flat width 100
            (160, 160, [0, 1]),        # a square, both ways
            (100, 300, [3])]           # flat width 300


@pytest.fixture
def agreeing(tmp_path):
    path = str(tmp_path / "turns.gds")
    _write(path, AGREEING)
    layer = davinci.Layout(path).read_layer(1, 0)
    assert layer.flatness_ratio <= 0.9, "the fixture must route deep"
    return layer


@pytest.mark.parametrize("call", [
    lambda lay: lay.with_bbox_width(0.1),
    lambda lay: lay.without_bbox_width(0.16),
    lambda lay: lay.with_bbox_width(0.15, 0.4),
    lambda lay: lay.with_bbox_height(0.3),
    lambda lay: lay.without_bbox_height(0.1, 0.2),
], ids=["width==0.1", "width!=0.16", "width in [0.15,0.4)", "height==0.3",
        "height not in [0.1,0.2)"])
def test_the_deep_filter_is_the_flat_one(agreeing, call):
    """The deep selection is a reference over stored rows: its images
    are the flat filter's rows, by count and by geometry."""
    got = call(agreeing)
    want = call(_flat_twin(agreeing))
    assert int(got.count()) == want.size
    assert _boxes(got) == _boxes(want)


def test_the_square_case_keeps_every_image(agreeing):
    """Cnt.a's shape: squares 0.16 wide pass ``without_bbox_width(0.16)``
    in no image, upright or turned."""
    got = agreeing.without_bbox_width(0.16)
    # the three rectangle cells, two images each; the square's four go
    assert int(got.count()) == 6
    assert all(b[2] - b[0] != 160 for b in _boxes(got))


def test_a_row_that_disagrees_across_its_images_answers_the_flat_filter(tmp_path):
    # A ROW WHOSE IMAGES DISAGREE is answered on every route: the C++ route
    # measures the flat polygons image by image, and the deep body measures
    # the row once per frame class and projects only the images of the rows
    # whose verdicts differ -- either way the two upright images of the
    # 100 x 300 bar, not the two turned ones (it used to refuse off the C++
    # route, "upright and turned")
    path = str(tmp_path / "mixed.gds")
    _write(path, [(100, 300, [0, 1])])
    layer = davinci.Layout(path).read_layer(1, 0)
    assert layer.flatness_ratio <= 0.9
    got = _boxes(layer.with_bbox_width(0.1))
    assert got == _boxes(_flat_twin(layer).with_bbox_width(0.1))
    assert len(got) == 2 and all(b[2] - b[0] == 100 for b in got)
