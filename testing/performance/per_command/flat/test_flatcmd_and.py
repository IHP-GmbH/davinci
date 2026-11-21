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
"""``and`` -- the flat command matrix: the cost.

VAR 9 of group 4. The cost half is the expensive one in this group: the
intersection merges BOTH operands and then makes a third winding pass
with a frame per interaction group, so its budget is three unions'
worth and is written down as such rather than guessed from the
difference.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_and.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _builder_batch as bb
import _edgeselect_batch as eb
from davinci.layout import Layout

# MEASURED on this file's own subject 2026-09-02, not scaled from the
# corpus: 8.324 s over 120 000 rows, +2.358 GiB. The budget is that per-row figure
# times ROWS, times the holder's margin, plus its floor -- wide on
# purpose, because this bound exists to catch a REGRESSION and the
# optimization phase re-derives it from a settled number.
AND_NS = 69365.0

CHECK = bb.BuilderCheck("and", ("9/0",), per_row_ns=AND_NS,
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

    root = str(tmp_path_factory.mktemp("and_flatcmd"))
    path = bb.write_case(os.path.join(root, "and_perf.gds"))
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

    def test_intersection_within_budget(self, big_pair):
        a, b = big_pair
        got = CHECK.assert_cost(lambda: a & b, "and(L)")
        # Every pair of the subject overlaps its partner and the other
        # layer's, so the answer is non-empty and bounded by both.
        assert 0 < got.size <= a.size + b.size


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 6 EXTENDED THIS COMMAND TO AN EDGE RECEIVER: the coincident parts
# of two edge layers, by one sorted event scan with a winding per
# operand. The oracle half is `testing/unit/test_flatoracle_and.py`;
# what is bounded here is the scan over group 5's at-scale edge subject,
# 160 000 edge rows on each side.
#
# MEASURED 2026-09-04 on that subject, on a machine five agents shared:
# 4.602 s over 160 000 rows, 0 rows out -- no pair of the subject shares a line with the other layer's, so the answer is empty and the cost is the scan alone. The budget is that per-row figure
# times the holder's margin, plus its floor -- wide on purpose, because
# this bound exists to catch a REGRESSION and the optimization phase
# re-derives it from a settled number. Memory was below 0.1 GiB.

EDGE_AND_NS = 28765.0

EDGE_BOOL_CHECK = eb.EdgeSelectCheck("and", (), EDGE_AND_NS, 1.0)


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
            lambda: se & oe, "and(L) edges at scale")
        assert got.lay_type == "edge"
        assert got.size == 0


# --------------------------------------------------- the EDGE receiver
#
# GROUP 14 GAVE THIS COMMAND AN EDGE RECEIVER WITH A POLYGON ARGUMENT,
# which the reference reads as CLIPPING and not as the polygon boolean.
# P5 2026-09-04, one thread, on eb.write_case's own 160 000 edges:
# 104.452 s. Single-threaded for the reason the sibling clip files give.

CLIP_CHECK = eb.EdgeSelectCheck("and", ('layer_32_0', 'layer_35_0'), 652823.9, 0.5)


class TestTheEdgeClip:
    """What clipping to a region costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        layout = Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        reg = layout.read_layer(eb.OTHER, eb.DATATYPE)
        got = CLIP_CHECK.assert_cost(lambda: se & reg,
                                     "and on edges at scale")
        assert got.lay_type == "edge"
