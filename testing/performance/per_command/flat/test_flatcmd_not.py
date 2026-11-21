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
"""``not`` -- the flat command matrix: the cost.

VAR 17 of group 4. The difference merges its LEFT operand only -- the
winding identity `w_A - w_B >= 1` needs `w_A` in `{0, 1}` and does not
care how many times B covers a point -- so its budget is two unions'
worth against the intersection's three.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_not.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _builder_batch as bb
import _edgeselect_batch as eb
from davinci.layout import Layout

# MEASURED on this file's own subject 2026-09-02, not scaled from the
# corpus: 4.626 s over 120 000 rows. The budget is that per-row figure
# times ROWS, times the holder's margin, plus its floor -- wide on
# purpose, because this bound exists to catch a REGRESSION and the
# optimization phase re-derives it from a settled number.
NOT_NS = 38553.0

CHECK = bb.BuilderCheck("not", ("17/0",), per_row_ns=NOT_NS,
                        memory_budget_gb=3.50)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject on disk, removed when the module is done.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    str
        Path to the written GDS.
    """
    import os

    root = str(tmp_path_factory.mktemp("not_flatcmd"))
    path = bb.write_case(os.path.join(root, "not_perf.gds"))
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture(scope="module")
def big_pair(big):
    """The perf subject's two polygon layers, read once for the module.

    Parameters
    ----------
    big : str
        The written GDS.

    Returns
    -------
    tuple
        ``(a, b)``.
    """
    layout = Layout(big)
    return (layout.read_layer(bb.LAYER, bb.DATATYPE),
            layout.read_layer(bb.OTHER, bb.DATATYPE))


class TestAtScale:
    """The cost, on a subject built to make the command work."""

    def test_difference_within_budget(self, big_pair):
        a, b = big_pair
        got = CHECK.assert_cost(lambda: a - b, "not(L)")
        # A DIFFERENCE CAN RAISE THE ROW COUNT, which is the thing to
        # pin rather than assume away: the other layer's pair crosses
        # each of this one's and cuts it into THREE, so 60 000 merged
        # shapes come back as 180 000. An earlier `<= a.size` here was
        # a guess, and a wrong one.
        assert got.size == 3 * bb.PAIRS


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 6 EXTENDED THIS COMMAND TO AN EDGE RECEIVER: the coincident parts
# of two edge layers, by one sorted event scan with a winding per
# operand. The oracle half is `testing/unit/test_flatoracle_not.py`;
# what is bounded here is the scan over group 5's at-scale edge subject,
# 160 000 edge rows on each side.
#
# MEASURED 2026-09-04 on that subject, on a machine five agents shared:
# 5.082 s over 160 000 rows, 160 000 rows out -- every edge of the subject, none of them on the other layer's. The budget is that per-row figure
# times the holder's margin, plus its floor -- wide on purpose, because
# this bound exists to catch a REGRESSION and the optimization phase
# re-derives it from a settled number. Memory was below 0.1 GiB.

EDGE_NOT_NS = 31765.0

EDGE_BOOL_CHECK = eb.EdgeSelectCheck("not", (), EDGE_NOT_NS, 1.0)


@pytest.fixture(scope="module")
def edge_subject(tmp_path_factory):
    """The at-scale edge subject, written once for this module.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The session's temporary directory factory.

    Returns
    -------
    str
        Path to the written GDS.
    """
    root = tmp_path_factory.mktemp("g6edge")
    return eb.write_case(str(root / "edges.gds"))


class TestTheEdgeReceiver:
    """What the edge receiver costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        layout = Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        oe = layout.read_layer(eb.OTHER, eb.DATATYPE).to_edges()
        got = EDGE_BOOL_CHECK.assert_cost(
            lambda: se - oe, "not(L) edges at scale")
        assert got.lay_type == "edge"
        assert got.size == eb.EDGE_ROWS


# --------------------------------------------------- the EDGE receiver
#
# GROUP 14 GAVE THIS COMMAND AN EDGE RECEIVER WITH A POLYGON ARGUMENT,
# which the reference reads as CLIPPING and not as the polygon boolean.
# P5 2026-09-04, one thread, on eb.write_case's own 160 000 edges:
# 83.811 s. Single-threaded for the reason the sibling clip files give.

CLIP_CHECK = eb.EdgeSelectCheck("not", ('layer_33_0',), 523817.1, 0.5)


class TestTheEdgeClip:
    """What clipping to a region costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        layout = Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        reg = layout.read_layer(eb.OTHER, eb.DATATYPE)
        got = CLIP_CHECK.assert_cost(lambda: se - reg,
                                     "not on edges at scale")
        assert got.lay_type == "edge"
