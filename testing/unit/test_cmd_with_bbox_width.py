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
"""``with_bbox_width`` -- the X EXTENT, not the smaller side.

THE NAME IS THE TRAP. ``width`` is the horizontal extent of the bounding
box and nothing else: ``R6A`` is 2 500 wide and 5 000 tall and passes
``with_bbox_width(nil, 3)``, which it could not if the metric were the
LARGER side. That is the measured half of the reading.

THE OTHER HALF IS UNMEASURED ON THIS FILE, AND SAYS SO. On the
reference's own window every row whose width is under 3 000 also has its
smaller side under 3 000, so ``width`` and ``min`` coincide there and
that window cannot separate them. Two things do separate them and both
are used below: the reference's ``without_*`` pair on the SAME eight
rows -- seven for ``without_bbox_width(3)`` against six for
``without_bbox_min(3)``, and ``R2`` is the row in one and not the other
-- and, stated as a davinci-side consequence rather than an agreement, a
threshold of 4 where the two answers differ by that same row.

THE MAXIMUM IS EXCLUSIVE. ``R1`` is exactly 3 000 wide and the measured
answer DROPS it, which is ``with_area``'s R-E1 confirmed on this metric:
the minimum is inclusive and the maximum is not.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_extents as row_extent
from davinci.layout import Layout

CMD = "with_bbox_width"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

R0 = "0,0,4000,4000"
R1 = "10000,0,13000,5000"
R2 = "20000,0,25000,3000"
R3 = "30000,0,32000,2000"
R4 = "40000,0,46000,6000"
R5 = "50000,0,51000,1000"
R6A = "60000,0,62500,5000"
R6B = "70000,0,72501,5000"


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


def _boxes(args, replays, name=CMD):
    """One filter's answer on ``rowfilters``, as sorted bbox keys."""
    subject = _subject("rowfilters", replays)
    return cs.boxes(getattr(subject, name)(*args))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_with_bbox_width_row(self):
        assert ORACLE["vars"] == [23]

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


class TestTheMetricIsTheXExtent:
    """(2) VAR 23 -- what the scalar is, and what it is not."""

    def test_the_scalar_is_the_x_extent(self, replays):
        got = sorted(int(v) for v in row_extent(_subject("rowfilters",
                                                         replays), "width"))
        assert got == [1000, 2000, 2500, 2501, 3000, 4000, 5000, 6000]

    def test_a_narrow_tall_row_passes_the_window(self, replays):
        assert R6A in _boxes([None, 3.0], replays)

    def test_which_the_larger_side_could_not_have_done(self, replays):
        got = [int(v) for v in row_extent(_subject("rowfilters", replays),
                                          "max")]
        assert 5000 in got

    def test_a_wide_flat_row_is_dropped(self, replays):
        assert R2 not in _boxes([None, 3.0], replays)

    def test_it_answers_four_of_the_eight_rows(self, replays):
        assert _boxes([None, 3.0], replays) == sorted([R3, R5, R6A, R6B])


class TestWidthIsNotTheSmallerSide:
    """(3) The two metrics, separated on the rows that can do it.

    THE MEASURED WINDOW CANNOT TELL THEM APART and this class says so
    before it does anything else: at a bound of 3 the two answers are
    the same four rows. The reference separates them at the SAME value
    through the complement -- seven rows against six -- and the direct
    separation at a bound of 4 is a davinci-side consequence, named as
    one.
    """

    def test_the_measured_window_cannot_separate_them(self, replays):
        assert _boxes([None, 3.0], replays) == \
            _boxes([None, 3.0], replays, "with_bbox_min")

    def test_the_measured_complements_do(self, replays):
        wide = _boxes([3.0], replays, "without_bbox_width")
        small = _boxes([3.0], replays, "without_bbox_min")
        assert len(wide) == 7 and len(small) == 6

    def test_and_the_row_between_them_is_the_wide_flat_one(self, replays):
        wide = set(_boxes([3.0], replays, "without_bbox_width"))
        small = set(_boxes([3.0], replays, "without_bbox_min"))
        assert wide - small == {R2}

    def test_a_bound_of_four_separates_them_directly(self, replays):
        assert _boxes([None, 4.0], replays) != \
            _boxes([None, 4.0], replays, "with_bbox_min")

    def test_by_that_same_row(self, replays):
        by_min = set(_boxes([None, 4.0], replays, "with_bbox_min"))
        by_width = set(_boxes([None, 4.0], replays))
        assert by_min - by_width == {R2}


class TestTheBoundsAreHalfOpen:
    """(4) Minimum inclusive, maximum exclusive -- R-E1 on this metric."""

    def test_the_row_exactly_on_the_upper_bound_is_dropped(self, replays):
        assert R1 not in _boxes([None, 3.0], replays)

    def test_its_width_really_is_the_bound(self, replays):
        got = [int(v) for v in row_extent(_subject("rowfilters", replays),
                                          "width")]
        assert got.count(3000) == 1

    def test_raising_the_bound_by_one_dbu_admits_it(self, replays):
        assert R1 in _boxes([None, 3.001], replays)

    def test_the_lower_bound_is_inclusive(self, replays):
        assert R1 in _boxes([3.0, None], replays)

    def test_the_exact_form_selects_that_row_alone(self, replays):
        assert _boxes([3.0], replays) == [R1]

    def test_and_the_open_ended_form_selects_four(self, replays):
        assert _boxes([3.0, None], replays) == sorted([R0, R1, R2, R4])


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).with_bbox_width(None, 3.0)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).with_bbox_width()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).with_bbox_width(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).with_bbox_width(None, 3.0)


class TestAnEmptyReceiver:
    """(6) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.with_bbox_width(None, 3.0)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).with_bbox_width(None, 3.0)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_width(None, 3.0)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_width(None, 3.0)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_width(None, 3.0).with_bbox_width(2.0, None)
        assert cs.boxes(got) == sorted([R3, R6A, R6B])

    def test_a_selection_of_nothing_merges_and_flattens_to_nothing(
            self, replays):
        """The merge of an empty selection is an empty owner with no
        per-row cell column; its flat projection is empty, not a crash
        reading that column."""
        got = _subject("rowfilters", replays).with_bbox_width(100.0, 200.0)
        assert int(got.size) == 0
        flat = got.merged().flatten()
        assert flat.lay_type == "polygon" and int(flat.size) == 0
