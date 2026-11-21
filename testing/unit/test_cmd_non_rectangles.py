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
"""``non_rectangles`` -- a SHAPE test, and measured not to be an area one.

THE PUBLISHED FORMULATION IS WRONG AND THIS FILE IS WHERE THAT IS
PINNED. ``w * h * 2 == |a2|`` -- the area equals its bounding box -- was
the design chapter's predicate, and ``COLLINEAR`` below refutes it: a
rectangle written with one extra COLLINEAR vertex has an area of exactly
60 000 000 dbu**2, exactly its bounding box, and the reference calls it
a NON-rectangle. Four points and one of two corner patterns is the whole
predicate.

A DEGENERATE FOUR-POINT ROW IS A RECTANGLE on the reference -- a
zero-height one reads ``is_box=true`` with area 0 -- and davinci's
reader DROPS such a ring while decoding, so it is a row there and no row
here. The fixture records that difference by name rather than papering
over it: ``TestTheDroppedRow`` asserts the count on both sides and which
bbox accounts for the gap.

A FOUR-POINT SHAPE THAT IS NOT AXIS-PARALLEL IS A NON-RECTANGLE.
``DIAMOND`` has four vertices and no axis-parallel side, and the corner
patterns reject it -- so the predicate is not a vertex count either.

BOTH CONTAINERS AGREE. The case was measured in GDS and in OASIS and
the membership was identical; the collinear vertex survives both
decoders, which is the one thing that could have moved the answer.

IT IS A METHOD, NOT A PROPERTY. Ruby cannot tell a no-argument call from
an attribute and Python can; a property could carry this one and could
not carry ``with_holes``'s counted arm, and two spellings for two
sibling filters is worse than one character in a deck port.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_areas as row_area
from _klgeom import row_is_box
from davinci.layout import Layout

CMD = "non_rectangles"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)
FORMATS = ["oas", "gds"]

# ``g6_rect``: the five rows, by what each is for.
COLLINEAR = "0,0,10000,6000"
PLAIN = "100000,0,110000,6000"
EL = "200000,0,212000,12000"
DIAMOND = "300000,0,316000,16000"
DEGENERATE = "400000,0,410000,0"

# ``rowfilters``: the one non-rectangle among eight boxes.
RF_EL = "40000,0,46000,6000"


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory."""
    return cs.replay(ORACLE, str(tmp_path_factory.mktemp(CMD)))


@pytest.fixture(scope="module")
def guards(tmp_path_factory):
    """A file carrying a polygon, a label and an undrawn layer."""
    return cs.guard_layout(str(tmp_path_factory.mktemp(CMD + "_g")))


def _boxes(stem, replays, fmt="oas"):
    """This command's answer on one case, as sorted bbox keys."""
    case = cs.case_of(ORACLE, stem, fmt)
    return cs.boxes(cs.run(CMD, case, {"args": []}, replays))


def _subject(stem, replays, fmt="oas"):
    """One case's receiver, freshly opened."""
    # the rows AS DRAWN: the oracle is the reference's raw mode
    return cs.operands(replays, cs.case_of(ORACLE, stem, fmt), raw=True)[0]


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_non_rectangles_row(self):
        assert ORACLE["vars"] == [6]

    def test_it_was_measured_in_both_containers(self):
        got = {c["fmt"] for c in ORACLE["cases"] if c["stem"] == "g6_rect"}
        assert got == {"oas", "gds"}

    def test_every_answer_cites_the_line_it_came_from(self):
        assert all(a["log"] > 0 and a["label"] for _, a in ANSWERS)

    def test_every_case_carries_its_own_geometry(self):
        assert all(len(r["pts"]) >= 3 for c in ORACLE["cases"]
                   for r in c["rings"])

    @pytest.mark.parametrize("case", ORACLE["cases"],
                             ids=[cs.key_of(c) for c in ORACLE["cases"]])
    def test_the_replay_reads_the_rows_that_were_written(self, case,
                                                         replays):
        layout = Layout(replays[cs.key_of(case)])
        keys = sorted({(r["layer"], r["datatype"]) for r in case["rings"]})
        for lay, dat in keys:
            want = case["live"].get(f"{lay}/{dat}", 0)
            assert int(layout.read_layer(lay, dat).size) == want

    @pytest.mark.parametrize("pair", ANSWERS, ids=cs.ids(ANSWERS))
    def test_it_selects_what_klayout_selected(self, pair, replays):
        case, answer = pair
        got = cs.run(CMD, case, answer, replays)
        assert cs.boxes(got) == answer["bboxes"]


class TestItIsNotAnAreaTest:
    """(2) VAR 6 -- the collinear rectangle refutes the area formula."""

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_collinear_row_is_a_non_rectangle(self, fmt, replays):
        assert COLLINEAR in _boxes("g6_rect", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_two_rows_share_that_area_and_only_one_is_selected(self, fmt,
                                                               replays):
        subject = _subject("g6_rect", replays, fmt)
        areas = [int(v) for v in row_area(subject)]
        assert areas.count(60000000) == 2
        answer = _boxes("g6_rect", replays, fmt)
        assert COLLINEAR in answer and PLAIN not in answer

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_it_really_carries_five_vertices(self, fmt, replays):
        subject = _subject("g6_rect", replays, fmt)
        sizes = sorted(int(v) for v in subject.row_vertices()[2])
        assert sizes.count(5) == 1

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_plain_four_point_rectangle_is_not_selected(self, fmt,
                                                            replays):
        assert PLAIN not in _boxes("g6_rect", replays, fmt)


class TestItIsNotAVertexCount:
    """(3) Four points are not enough -- the corners have to be right."""

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_a_four_point_diamond_is_a_non_rectangle(self, fmt, replays):
        assert DIAMOND in _boxes("g6_rect", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_a_six_point_l_is_one_too(self, fmt, replays):
        assert EL in _boxes("g6_rect", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_it_answers_three_rows(self, fmt, replays):
        assert len(_boxes("g6_rect", replays, fmt)) == 3

    def test_both_containers_answer_the_same(self, replays):
        assert _boxes("g6_rect", replays, "oas") == \
            _boxes("g6_rect", replays, "gds")

    def test_a_field_of_boxes_answers_only_its_l(self, replays):
        assert _boxes("rowfilters", replays) == [RF_EL]

    def test_the_predicate_and_the_command_count_the_same(self, replays):
        subject = _subject("g6_rect", replays)
        want = int((~row_is_box(subject)).sum())
        assert want == len(_boxes("g6_rect", replays)) == 3


class TestTheDroppedRow:
    """(4) The degenerate row: a rectangle there, no row at all here.

    THE REFERENCE READS IT AS A BOX -- four points, zero height, area 0,
    ``is_box=true`` -- and davinci's reader discards an exact-zero-area
    ring while decoding, measured in BOTH containers. So the two anchors
    differ by exactly this one bbox, and the difference is recorded here
    rather than absorbed into a count.
    """

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_fixture_names_the_dropped_bbox(self, fmt):
        assert cs.case_of(ORACLE, "g6_rect", fmt)["dead"] == [DEGENERATE]

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_reference_saw_five_rows(self, fmt):
        assert len(cs.case_of(ORACLE, "g6_rect", fmt)["anchor"]) == 5

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_reader_gives_back_four(self, fmt, replays):
        assert int(_subject("g6_rect", replays, fmt).size) == 4

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_and_they_are_the_anchor_less_the_dropped_one(self, fmt,
                                                          replays):
        case = cs.case_of(ORACLE, "g6_rect", fmt)
        assert cs.boxes(_subject("g6_rect", replays, fmt)) == \
            cs.expected_anchor(case)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_dropped_row_is_absent_from_the_answer(self, fmt, replays):
        assert DEGENERATE not in _boxes("g6_rect", replays, fmt)


class TestTheGuards:
    """(5) It takes nothing; it refuses a wrong kind and a stray layer.

    THE PREDICATE AND THE COMMAND PART COMPANY ON A CONSTRUCTED LAYER.
    Nothing here is in microns, so the shape test runs on arrays with no
    layout behind them at all -- but the command hands back a reference,
    and a reference resolves through the layout's store, so a layer that
    never registered cannot be named. The refusal is the REGISTRY one,
    not the ``no layout`` one its micron-taking siblings raise, and the
    two messages are what tell the two failures apart.
    """

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).non_rectangles()

    def test_it_takes_no_argument(self, replays):
        with pytest.raises(TypeError):
            _subject("g6_rect", replays).non_rectangles(1)

    def test_it_is_a_method_and_not_a_property(self, replays):
        got = _subject("g6_rect", replays).non_rectangles
        assert callable(got)

    def test_the_predicate_itself_needs_no_layout(self):
        made = cs.made([cs.BOX, [(0, 0), (0, 10), (5, 10), (5, 5), (2, 5),
                                 (2, 0)]])
        assert [bool(v) for v in row_is_box(made)] == [True, False]

    def test_but_the_command_cannot_be_reached_from_one(self):
        with pytest.raises(NotImplementedError, match="registry"):
            cs.made([cs.BOX]).non_rectangles()


class TestAnEmptyReceiver:
    """(6) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case, raw=True)
        assert int(subject.size) == 0 and argument is None
        got = subject.non_rectangles()
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("g6_rect", replays).non_rectangles()
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("g6_rect", replays)
        got = subject.non_rectangles()
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("g6_rect", replays)
        got = subject.non_rectangles()
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        # ON THE MERGED RECEIVER: a selection is clean again, so a raw
        # view's five-vertex box would be compressed on the second hop;
        # on a plain read the second hop reads the same merged rows.
        subject = cs.operands(replays, cs.case_of(ORACLE, "g6_rect", "oas"),
                              raw=False)[0]
        got = subject.non_rectangles().non_rectangles()
        assert cs.boxes(got) == cs.boxes(subject.non_rectangles())


class TestTheMergedSemanticsReceiver:
    """On a plain read the predicate sees the MERGED polygons."""

    def test_the_collinear_row_is_a_rectangle_merged(self, replays):
        # The merge drops the straight-through vertex, as the
        # reference's does (measured at 0.30.9): four corners, a box.
        clean = cs.operands(replays, cs.case_of(ORACLE, "g6_rect", "oas"),
                            raw=False)[0]
        assert "0,0,10000,6000" not in cs.boxes(clean.non_rectangles())
        assert "0,0,10000,6000" in cs.boxes(clean.rectangles())
