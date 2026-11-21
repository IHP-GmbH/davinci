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
"""A net constraint on a receiver whose rows OVERLAP.

WHY THIS IS ITS OWN CASE. The property fixture's layers are drawn as
separate wires, so the merge every distance check runs is a no-op on
them and the two index spaces the check carries -- the layer's ROWS,
which ``_net`` is aligned to, and the polygon ids ``_polygon_rings``
answers, which are in the MERGED space -- happen to be the same one.
They stop being the same the moment a receiver has rows that touch or
overlap, and that receiver is not exotic: it is every ``nets()`` taken
off a drawn layer, which is what a deck writes.

WHAT WENT WRONG. ``_edge_nets`` read the row-aligned column with the
merged id, so every edge after the first collapsed row was given
another polygon's net. Nothing raised -- both are plain int64 and
neither is out of range -- so the check simply answered about the
wrong nets. Found on the GF180 ldpmos unit testcase, MDP.10b: 140
mvpsd rows collapse to 137 and ``props_eq`` answered 0 where KLayout
0.30.9 answers 2.

THE CASE, and its answer from KLayout 0.30.9 (``plain`` 1, ``eq`` 1,
``ne`` 0). Rows 0 and 1 overlap, so the merge collapses them and shifts
every later polygon's id down by one. Rows 2 and 3 are 5 um apart and
strapped together on another layer, so they are ONE net and their
spacing is a same-net violation. Under the defect their ids picked up
rows 1 and 2 instead -- different nets -- and the pair moved from
``props_eq`` to ``props_ne``.
"""

import davinci
import pytest

SPACING_UM = 6


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """The overlapping-row case, written once and opened."""
    gdstk = pytest.importorskip("gdstk")
    path = tmp_path_factory.mktemp("rowspace") / "shift.gds"
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    for box in ((0, 0, 10, 10), (5, 0, 15, 10),      # overlap: rows 0, 1
                (100, 0, 110, 10), (115, 0, 125, 10),  # the strapped pair
                (300, 0, 310, 10)):                    # alone, its own net
        cell.add(gdstk.rectangle(box[:2], box[2:], layer=1, datatype=0))
    cell.add(gdstk.rectangle((109, 4), (116, 6), layer=2, datatype=0))
    lib.write_gds(str(path))

    layout = davinci.Layout(str(path))
    subject = layout.read_layer(1, 0)
    strap = layout.read_layer(2, 0)
    conn = layout.connectivity()
    conn.connect(subject, strap)
    conn.extract()
    return subject, conn.nets(subject)


def test_the_rows_really_do_collapse(case):
    """Without this the case would pin nothing."""
    _subject, nets = case
    assert nets.size == 5
    assert nets.merged().size == 4


def test_the_same_net_pair_is_reported_as_same_net(case):
    """KLayout 0.30.9: plain 1, props_eq 1, props_ne 0."""
    subject, nets = case
    assert subject.space(SPACING_UM).size == 1
    assert nets.space(SPACING_UM, prop_constraint=davinci.props_eq).size == 1
    assert nets.space(SPACING_UM, prop_constraint=davinci.props_ne).size == 0


def test_merging_the_receiver_first_changes_nothing(case):
    """The fix's own contract: the check merges anyway, so a caller who
    merges first must get the same answer."""
    _subject, nets = case
    merged = nets.merged()
    for constraint in (davinci.props_eq, davinci.props_ne):
        assert (nets.space(SPACING_UM, prop_constraint=constraint).size
                == merged.space(SPACING_UM, prop_constraint=constraint).size)
