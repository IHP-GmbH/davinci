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
"""Two-layer checks' deep NEGATIVE output against the flat twin.

The deep negative output of a two-layer check is held to the flat twin
of the same design: a partner that reaches only the merged box of one
placed copy engages that copy, and that copy alone.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci


def _edges_of(result):
    """A check result's edges as a sorted list: the first edge of each
    pair for an edge-pair layer (a negative answer's pseudo pair is
    ``(e, e reversed)``), every edge for an edge layer."""
    kind = result.lay_type.removesuffix("_ref")
    arr = result.edge_pair_array if kind == "edge_pair" else result.edge_array
    names = (("a_x1", "a_y1", "a_x2", "a_y2") if kind == "edge_pair"
             else ("x1", "y1", "x2", "y2"))
    cols = [np.asarray(getattr(arr, n)).astype(np.int64).tolist() for n in names]
    return sorted(zip(*cols))


NEGATIVE_FORMS = {
    "separation": lambda a, b, d: a.separation(b, d, davinci.negative),
    "enclosing": lambda a, b, d: a.enclosing(b, d, davinci.negative),
    "enclosed": lambda a, b, d: a.enclosed(b, d, davinci.negative),
    "overlap": lambda a, b, d: a.overlap(b, d, davinci.negative),
    "drc separation >=": lambda a, b, d: a.drc(davinci.separation(b) >= d),
    "drc enclosing >=": lambda a, b, d: a.drc(davinci.enclosing(b) >= d),
    "drc enclosed >=": lambda a, b, d: a.drc(davinci.enclosed(b) >= d),
    "drc overlap >=": lambda a, b, d: a.drc(davinci.overlap(b) >= d),
}


def _both_routes(deep, flat):
    """Layers 1/0 and 2/0 of a deep layout and of its flat twin."""
    dl, fl = davinci.Layout(deep), davinci.Layout(flat)
    return ((dl.read_layer(1, 0), dl.read_layer(2, 0)),
            (fl.read_layer(1, 0), fl.read_layer(2, 0)))


def _corner_write(deep, flat, far_partners):
    """Write the corner design, and its flattened twin.

    Parameters
    ----------
    deep, flat : str
        The two GDS paths.
    far_partners : int
        Also place a cell holding one partner box ``far_partners`` x
        ``far_partners`` times, far from every subject (0 = none).
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    l1, l2 = layout.layer(1, 0), layout.layer(2, 0)
    top = layout.create_cell("TOP")
    ell = layout.create_cell("L")
    ell.shapes(l1).insert(kdb.Box(0, 0, 100, 1000))
    ell.shapes(l1).insert(kdb.Box(0, 0, 1000, 100))
    for x in (0, 5000):
        top.insert(kdb.CellInstArray(ell.cell_index(), kdb.Trans(x, 0)))
    top.shapes(l2).insert(kdb.Box(1050, 1050, 1100, 1100))
    if far_partners:
        via = layout.create_cell("V")
        via.shapes(l2).insert(kdb.Box(0, 0, 50, 50))
        top.insert(kdb.CellInstArray(
            via.cell_index(), kdb.Trans(20000, 0), kdb.Vector(300, 0),
            kdb.Vector(0, 300), far_partners, far_partners))
    layout.write(deep)
    layout.flatten(top.cell_index(), -1, True)
    layout.write(flat)


@pytest.fixture(scope="module")
def corner_design(tmp_path_factory):
    """An L of two touching bars in a child cell placed twice, and one
    partner box in the top cell beside the L's box corner of the first
    copy: within the check distance of the L's BOX, but not of either
    bar's box nor of any L edge."""
    base = tmp_path_factory.mktemp("corner")
    deep, flat = str(base / "deep.gds"), str(base / "flat.gds")
    _corner_write(deep, flat, 0)
    return _both_routes(deep, flat)


class TestNegativeOverGappedFrames:
    """The deep negative output, run per resolution frame: the answer is
    the flat twin's."""

    @pytest.mark.parametrize("form", sorted(NEGATIVE_FORMS))
    def test_a_partner_in_another_frame_engages_the_merged_box(
            self, corner_design, form):
        """The partner reaches the merged L's box of the first copy
        only, so that copy reports its whole boundary and the second
        reports nothing -- as on the flat twin. The halo walk does not
        put the partner in the L's frame (no bar's own box reaches it),
        so a per-frame lonely test dropped both copies."""
        (da, db), (fa, fb) = corner_design
        assert da.flatness_ratio <= 0.9, "the L must route deep"
        want = _edges_of(NEGATIVE_FORMS[form](fa, fb, 0.1))
        got = _edges_of(NEGATIVE_FORMS[form](da, db, 0.1))
        assert got == want
        # the first copy's six L edges, the second copy's none
        assert len(want) == 6 and all(max(e) <= 1000 for e in want), want
