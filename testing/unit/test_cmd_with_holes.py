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
"""``with_holes`` -- the merged polygons whose outline encloses holes.

NEITHER FORMAT HAS A HOLE RECORD. A ring with a hole arrives as ONE
outline with a CUT stitched from the outer boundary to the inner. The
reference's DRC layer MERGES before it counts, and a merged keyhole is
a polygon with a hole -- so ``input(l, d).with_holes`` on the eleven-
point one-hole donut selects it, ``with_holes(1)`` selects it alone,
``(1, nil)`` and ``(1..nil)`` select it with the eighteen-point
two-hole donut, in OASIS and GDS and in both windings. Sixteen
measured answers -- four flavours by four spellings -- are replayed
below (``data/with_holes/probe_merged_0_30_9.log``).

THE EARLIER PIN AT ZERO WAS A RAW MEASUREMENT: ``poly.holes`` on the
file polygon, and ``raw.with_holes``, read zero -- which is what a
``raw()`` receiver still answers here. The deck's spelling is the
merged one (GF180 MDP.17c, ``dnwell.with_holes().not_covering(ncomp)``:
128 merged dnwell polygons on ldpmos.gds, 9 with holes, 119 without,
the KLayout reference fires exactly one).

THE COUNT IS THE CUT COUNT. A hole hangs on exactly one cut, walked
out and back, so a ring's holes are its doubled undirected edges --
``with_holes(2)`` is a count, not a flag.
"""

import numpy as np
import pytest

import _cmdselects as cs
from _klgeom import row_hole_counts as row_hole_count
from davinci.layout import Layout

CMD = "with_holes"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)
FLAVOURS = ["oas", "oas_ccw", "gds", "gds_ccw"]

# ``g24_holes``: the two cut-line donuts, the box filling the first
# one's hole, a plain box and a bowtie.
DONUT = "0,0,20000,20000"
FILLER = "9000,9000,11000,11000"
PLAIN = "100000,0,120000,20000"
TWO_HOLE = "200000,0,220000,20000"
BOWTIE = "300000,0,316000,16000"


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory."""
    return cs.replay(ORACLE, str(tmp_path_factory.mktemp(CMD)))


@pytest.fixture(scope="module")
def guards(tmp_path_factory):
    """A file carrying a polygon, a label and an undrawn layer."""
    return cs.guard_layout(str(tmp_path_factory.mktemp(CMD + "_g")))


def _subject(stem, replays, fmt="oas"):
    """One case's receiver, freshly opened."""
    return cs.operands(replays, cs.case_of(ORACLE, stem, fmt))[0]


def _boxes(stem, args, replays, fmt="oas"):
    """This command's answer on one case, as sorted bbox keys."""
    case = cs.case_of(ORACLE, stem, fmt)
    return cs.boxes(cs.run(CMD, case, {"args": args}, replays))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_with_holes_row(self):
        assert ORACLE["vars"] == [24]

    def test_it_was_measured_in_four_flavours(self):
        got = {c["fmt"] for c in ORACLE["cases"] if c["stem"] == "g24_holes"}
        assert got == set(FLAVOURS)

    def test_each_flavour_carries_all_four_spellings(self):
        for fmt in FLAVOURS:
            case = cs.case_of(ORACLE, "g24_holes", fmt)
            assert len(case["answers"]) == 4

    def test_every_measured_answer_selects_the_donuts(self):
        for _, a in ANSWERS:
            want = [DONUT] if a["args"] == [1] else sorted([DONUT, TWO_HOLE])
            assert a["bboxes"] == want, a["label"]
            assert a["n"] == len(want)

    def test_every_answer_cites_the_line_it_came_from(self):
        assert all(a["log"] > 0 and a["label"] for _, a in ANSWERS)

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


class TestTheDonutsAreThere:
    """(2) The rows the answer would have held, if a file had holes."""

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_case_carries_five_rows(self, fmt, replays):
        assert int(_subject("g24_holes", replays, fmt).size) == 5

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_including_both_donuts(self, fmt, replays):
        seen = cs.boxes(_subject("g24_holes", replays, fmt))
        assert DONUT in seen and TWO_HOLE in seen

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_and_the_box_that_fills_the_first_one_s_hole(self, fmt,
                                                         replays):
        assert FILLER in cs.boxes(_subject("g24_holes", replays, fmt))

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_one_hole_donut_is_a_single_ring_of_eleven(self, fmt,
                                                           replays):
        sizes = [int(v) for v in
                 _subject("g24_holes", replays, fmt).row_vertices()[2]]
        assert 11 in sizes

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_two_hole_donut_is_a_single_ring_of_eighteen(self, fmt,
                                                             replays):
        sizes = [int(v) for v in
                 _subject("g24_holes", replays, fmt).row_vertices()[2]]
        assert 18 in sizes

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_plain_box_and_the_bowtie_are_there_too(self, fmt,
                                                        replays):
        seen = cs.boxes(_subject("g24_holes", replays, fmt))
        assert PLAIN in seen and BOWTIE in seen


class TestTheScalarIsTheCutCount:
    """(3) The stored hole count, on the rows that decide it."""

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_donuts_count_their_cuts(self, fmt, replays):
        subject = _subject("g24_holes", replays, fmt)
        by_box = dict(zip(cs.boxes(subject.select(
            np.arange(int(subject.size)))), []))
        del by_box
        counts = {}
        for i in range(int(subject.size)):           # loop-ok: test
            v = subject.vertices_of(i)
            key = (f"{int(v[:, 0].min())},{int(v[:, 1].min())},"
                   f"{int(v[:, 0].max())},{int(v[:, 1].max())}")
            counts[key] = int(row_hole_count(subject)[i])
        assert counts[DONUT] == 1 and counts[TWO_HOLE] == 2
        assert counts[PLAIN] == 0 and counts[FILLER] == 0
        assert counts[BOWTIE] == 0

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_counted_arm_reads_the_count(self, fmt, replays):
        subject = _subject("g24_holes", replays, fmt)
        assert int(subject.with_holes(1).size) == 1
        assert int(subject.with_holes(2).size) == 1
        assert int(subject.with_holes(1, None).size) == 2

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_a_raw_receiver_keeps_the_raw_answer(self, fmt, replays):
        """``raw.with_holes`` is empty on file outlines in the
        reference too (measured beside the merged forms)."""
        subject = _subject("g24_holes", replays, fmt)
        assert int(subject.raw().with_holes().size) == 0
        assert int(subject.raw().without_holes().size) == 5

    def test_a_constructed_donut_counts_one(self):
        made = cs.made([[(0, 0), (0, 8), (8, 8), (12, 8), (12, 12),
                         (8, 12), (8, 8), (0, 8), (0, 20), (20, 20),
                         (20, 0)]])
        assert [int(v) for v in row_hole_count(made)] == [1]

    def test_the_window_is_over_a_count_and_converts_nothing(self):
        made = cs.made([cs.BOX])
        with pytest.raises(NotImplementedError, match="no layout"):
            made.with_area(0, None)
        with pytest.raises(NotImplementedError, match="registry") as counted:
            made.with_holes(0)
        assert "no layout" not in str(counted.value)


class TestTheFourSpellings:
    """(4) One window under four names, on the reference and here.

    THE FOUR NAMES ARE THE FOUR THAT WERE MEASURED -- bare, ``(1)``,
    ``(1,nil)`` and ``(1..nil)`` -- in all four flavours; the exact
    form picks the one-hole donut alone and the other three both
    donuts (``data/with_holes/probe_merged_0_30_9.log``).

    THE TWO-BOUND UPPER BOUND IS EXCLUSIVE, AND THAT IS INHERITED
    RATHER THAN MEASURED HERE. The reference was never asked a
    two-bound ``with_holes``, so ``(0, 0)`` selecting nothing is the
    sealed per-row window's rule -- one bound is the EXACT form with
    the top made inclusive, two bounds are half-open
    (``rowfilter.window_bounds:218-221``,
    ``rowfilter.select_window:138-139``) -- and not an agreement with
    anything. It is worth pinning because the COUNTED RELATION window
    reads the other way and was measured doing it: ``interacting(o,2,2)``
    keeps five rows (log:188), which a half-open ``[2, 2)`` could not.
    A count in this family and a count in that one are two windows.
    """

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_bare_form_is_at_least_one(self, fmt, replays):
        assert _boxes("g24_holes", [], replays, fmt) == \
            _boxes("g24_holes", [1, None], replays, fmt)

    @pytest.mark.parametrize("fmt", FLAVOURS)
    def test_the_exact_form_picks_the_one_hole_donut(self, fmt, replays):
        assert _boxes("g24_holes", [1], replays, fmt) == [DONUT]

    def test_the_bare_and_exact_forms_are_not_the_same_window(self, replays):
        subject = _subject("g24_holes", replays)
        assert int(subject.with_holes().size) == 2
        assert int(subject.with_holes(0).size) == 3

    def test_a_two_bound_window_stops_short_of_its_upper_bound(self,
                                                               replays):
        subject = _subject("g24_holes", replays)
        assert int(subject.with_holes(0, 0).size) == 0
        assert int(subject.with_holes(0, 1).size) == 3


class TestTheGuards:
    """(5) What it refuses -- a kind, an arity, and a stray receiver.

    IT CONVERTS NOTHING AND STILL CANNOT BE REACHED FROM A CONSTRUCTED
    LAYER. Holes are a count, so no rule value is ever converted and the
    ``no layout`` refusal its micron-taking siblings raise never fires
    here; what fires instead is the REGISTRY refusal, because the answer
    is a reference and a reference resolves through the layout's store.
    ``TestTheScalarIsZero`` pins the two messages side by side.
    """

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).with_holes()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("g24_holes", replays).with_holes(1, 2, 3)

    def test_a_constructed_layer_cannot_be_referenced(self):
        with pytest.raises(NotImplementedError, match="registry"):
            cs.made([cs.BOX]).with_holes()

    def test_it_is_a_method_and_not_a_property(self, replays):
        assert callable(_subject("g24_holes", replays).with_holes)


class TestAnEmptyReceiver:
    """(6) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.with_holes()
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back, even when it is empty."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("g24_holes", replays).with_holes()
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_keeps_the_receiver_s_layer(self, replays):
        subject = _subject("g24_holes", replays)
        got = subject.with_holes()
        assert (got.layer, got.datatype) == (subject.layer, subject.datatype)

    def test_it_owns_no_geometry(self, replays):
        """A reference over the MERGED rows (the merged-semantics
        receiver), copying nothing: its columns are its base's."""
        subject = _subject("g24_holes", replays)
        got = subject.with_holes(0)
        base = got._refbase()  # noqa: SLF001
        assert base is not None and got.x is base.x and got.y is base.y
