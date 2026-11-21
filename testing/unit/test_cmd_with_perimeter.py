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
"""``with_perimeter`` -- the ROUND of the exact total, and no other rule.

TWO VARIANT ROWS AND ONE CALL. ``with_perimeter(L, nil)`` is the
two-argument form with a deck variable in the scalar slot and
``with_perimeter(N, nil)`` is the same call with the number written out;
a rule held in a Ruby local renders identically, which is the sealed
``with_area`` ruling reused rather than re-derived. The range spelling
was probed once against its twin and returned the same rows.

THE ARITHMETIC IS THIS FILE'S REASON TO EXIST. The reference prints
45 255 for a 45-degree diamond whose exact perimeter is 45 254.83 and
49 955 for a twelve-sided ring at 49 955.41. Those two numbers kill
every candidate but one:

* the FLOOR of the total gives 45 254 and is wrong on the diamond;
* the CEILING gives 49 956 and is wrong on the twelve-gon;
* PER-EDGE rounding gives 45 256, since each of the diamond's four
  edges is 11 313.7 long -- and summing per-edge integer roots instead
  gives 45 252, further still.

Only the round of the EXACT TOTAL survives, and it is what
``TestTheRounding`` asserts on both rows and on the arithmetic that
kills the alternatives.

NO FLOAT IS FORMED ANYWHERE. The total is bracketed by two integers at a
16-bit scale and the rounding is decided from the bracket, which
terminates because a sum of square roots of positive integers is either
an integer -- where the bracket is a point -- or irrational, and so can
never sit exactly on a half.

A MANHATTAN OUTLINE IS EXACT AND COSTS NOTHING. A perfect square has an
exact integer root, so the accumulated slack counts SLOPED edges only:
the box and the 3-4-5 triangle below answer exactly.

ONE ROW OF THIS CASE IS NOT HERE. The zero-area sliver is a row on the
reference, with a perimeter of 8 000, and davinci's reader drops it
while decoding; the fixture names its bbox and the anchor is compared
after the subtraction.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_perimeters as row_perimeter
from davinci.checks import length_threshold
from davinci.layout import Layout

CMD = "with_perimeter"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``g25_perim``: a Manhattan box, a 3-4-5 triangle, a 45-degree diamond,
# a twelve-gon, and the sliver the reader drops.
BOX35 = "0,0,3000,5000"
TRIANGLE = "100000,0,103000,4000"
DIAMOND = "200000,0,216000,16000"
GON12 = "300000,0,316000,16000"
SLIVER = "402000,2000,402000,6000"

# The two measured perimeters, and the exact values behind them.
DIAMOND_DBU = 45255
GON12_DBU = 49955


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


def _boxes(args, replays):
    """This command's answer on ``g25_perim``, as sorted bbox keys."""
    return cs.boxes(_subject("g25_perim", replays).with_perimeter(*args))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_both_with_perimeter_rows(self):
        assert ORACLE["vars"] == [25, 26]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {25, 26}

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


class TestTheRounding:
    """(2) Round-of-total, and the three readings it kills."""

    def test_the_four_live_rows_measure_what_the_reference_printed(self,
                                                                   replays):
        got = sorted(int(v) for v in
                     row_perimeter(_subject("g25_perim", replays)))
        assert got == [12000, 16000, DIAMOND_DBU, GON12_DBU]

    def test_the_diamond_rounded_up(self):
        assert DIAMOND_DBU == 45255

    def test_a_floor_of_the_total_would_have_said_otherwise(self):
        assert DIAMOND_DBU - 1 == 45254

    def test_the_twelve_gon_rounded_down(self):
        assert GON12_DBU == 49955

    def test_a_ceiling_of_the_total_would_have_said_otherwise(self):
        assert GON12_DBU + 1 == 49956

    def test_the_diamond_s_edge_is_between_two_integers(self):
        assert 11313 ** 2 <= 8000 ** 2 + 8000 ** 2 < 11314 ** 2

    def test_summing_per_edge_floors_misses(self):
        assert 4 * 11313 != DIAMOND_DBU

    def test_and_rounding_each_edge_first_misses_too(self):
        assert 4 * 11314 != DIAMOND_DBU

    def test_a_manhattan_box_is_exact(self, replays):
        got = [int(v) for v in row_perimeter(_subject("g25_perim", replays))]
        assert 16000 in got

    def test_a_single_sloped_edge_is_exact_too(self, replays):
        got = [int(v) for v in row_perimeter(_subject("g25_perim", replays))]
        assert 12000 in got

    def test_a_constructed_square_is_exact(self):
        got = row_perimeter(cs.made([cs.BOX]))
        assert [int(v) for v in got] == [16000]


class TestTheWindow:
    """(3) VAR 26 -- the bounds, on the reference's own five thresholds."""

    def test_the_lowest_threshold_keeps_three(self, replays):
        assert _boxes([16.0, None], replays) == \
            sorted([BOX35, DIAMOND, GON12])

    def test_the_triangle_is_below_it(self, replays):
        assert TRIANGLE not in _boxes([16.0, None], replays)

    def test_the_box_is_exactly_on_it_and_is_kept(self, replays):
        assert BOX35 in _boxes([16.0, None], replays)

    def test_a_bound_just_under_the_diamond_keeps_it(self, replays):
        assert DIAMOND in _boxes([45.253, None], replays)

    def test_a_bound_exactly_on_the_diamond_keeps_it_too(self, replays):
        assert DIAMOND in _boxes([45.255, None], replays)

    def test_a_bound_one_dbu_above_it_does_not(self, replays):
        assert DIAMOND not in _boxes([45.256, None], replays)

    def test_the_twelve_gon_is_bracketed(self, replays):
        assert _boxes([49.954, None], replays) == [GON12]
        assert _boxes([49.96, None], replays) == []

    def test_the_thresholds_convert_exactly(self):
        assert length_threshold(45.255, 1000) == 45255
        assert length_threshold(49.954, 1000) == 49954


class TestTheTwoSpellings:
    """(4) VAR 25 is VAR 26 with the number held in a deck variable."""

    def test_the_range_spelling_was_measured_equal(self):
        labels = {a["label"]: a["bboxes"] for _, a in ANSWERS}
        assert labels["B-QG25 p_45253 range"] == labels["B-QG25 p_45253"]

    def test_a_deck_variable_is_the_same_call(self, replays):
        rule = 45.253
        assert _boxes([rule, None], replays) == \
            _boxes([45.253, None], replays)

    def test_the_exact_form_is_not_the_open_ended_one(self, replays):
        assert _boxes([45.255], replays) != _boxes([45.255, None], replays)

    def test_the_exact_form_selects_the_diamond_alone(self, replays):
        assert _boxes([45.255], replays) == [DIAMOND]


class TestTheDroppedRow:
    """(5) The zero-area sliver: a row there, no row here."""

    def test_the_fixture_names_the_dropped_bbox(self):
        assert cs.case_of(ORACLE, "g25_perim")["dead"] == [SLIVER]

    def test_the_reference_saw_five_rows(self):
        assert len(cs.case_of(ORACLE, "g25_perim")["anchor"]) == 5

    def test_the_reader_gives_back_four(self, replays):
        assert int(_subject("g25_perim", replays).size) == 4

    def test_and_they_are_the_anchor_less_the_dropped_one(self, replays):
        case = cs.case_of(ORACLE, "g25_perim")
        assert cs.boxes(_subject("g25_perim", replays)) == \
            cs.expected_anchor(case)


class TestTheGuards:
    """(6) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).with_perimeter(16.0, None)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("g25_perim", replays).with_perimeter()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("g25_perim", replays).with_perimeter(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).with_perimeter(16.0, None)


class TestAnEmptyReceiver:
    """(7) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.with_perimeter(16.0, None)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_the_scalar_is_empty_too(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, _ = cs.operands(replays, case)
        assert row_perimeter(subject).size == 0


class TestTheReferenceContract:
    """(8) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("g25_perim", replays).with_perimeter(16.0, None)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("g25_perim", replays)
        got = subject.with_perimeter(16.0, None)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("g25_perim", replays)
        got = subject.with_perimeter(16.0, None)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("g25_perim", replays)
        got = subject.with_perimeter(16.0, None).with_perimeter(None, 49.0)
        assert cs.boxes(got) == sorted([BOX35, DIAMOND])


class TestTheHoledRows:
    """A hole's cut line is NOT boundary -- the ruling of 2026-09-05.

    The suite above holds no holed fixture, which is exactly how a
    perimeter that counted the keyhole cut twice survived on `main`:
    the store spells a hole as a cut stitched from the outer ring to
    the inner, and the measure read the ring as stored. These rows pin
    the boundary reading -- the merged reference's, and arithmetic's
    -- on every spelling of a cut this package reads or writes.
    """

    @staticmethod
    def _opened(tmp_path, name, build):
        """One layout through a writer, back as davinci layers.

        Parameters
        ----------
        tmp_path : pathlib.Path
            The test's temporary directory.
        name : str
            File stem.
        build : callable
            Receives ``(top cell, layout)`` and inserts shapes.

        Returns
        -------
        davinci.layout.Layout
            The opened layout.
        """
        import klayout.db as kdb

        import davinci

        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        build(top, layout)
        path = str(tmp_path / f"{name}.gds")
        layout.write(path)
        return davinci.Layout(path)

    def test_a_generated_donut_measures_its_boundary(self, tmp_path):
        """5x5 with a 3x3 hole: 20 + 12 = 32 um, not 34."""
        import klayout.db as kdb

        opened = self._opened(tmp_path, "gen", lambda top, ly: (
            top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 5000, 5000)),
            top.shapes(ly.layer(2, 0)).insert(kdb.Box(1000, 1000,
                                                      4000, 4000))))
        donut = opened.read_layer(1, 0) - opened.read_layer(2, 0)
        want = kdb.Region(kdb.Box(0, 0, 5000, 5000)) \
            - kdb.Region(kdb.Box(1000, 1000, 4000, 4000))
        assert want.perimeter() == 32000
        assert int(row_perimeter(donut).sum()) == 32000
        assert donut.with_perimeter(32.0).size == 1
        assert donut.with_perimeter(34.0).size == 0

    def test_a_file_read_keyhole_measures_the_same(self, tmp_path):
        """The reference's WRITER fuses the return cut with a hole
        edge -- a partial overlap no exact-pair rule sees -- and the
        winding scan cancels exactly the doubled part."""
        import klayout.db as kdb

        def build(top, ly):
            poly = kdb.Polygon([kdb.Point(0, 0), kdb.Point(5000, 0),
                                kdb.Point(5000, 5000),
                                kdb.Point(0, 5000)])
            poly.insert_hole([kdb.Point(1000, 1000),
                              kdb.Point(4000, 1000),
                              kdb.Point(4000, 4000),
                              kdb.Point(1000, 4000)])
            top.shapes(ly.layer(1, 0)).insert(poly)

        layer = self._opened(tmp_path, "file", build).read_layer(1, 0)
        assert int(row_perimeter(layer).sum()) == 32000
        assert layer.with_perimeter(32.0).size == 1

    def test_two_chained_holes(self, tmp_path):
        """The union's multi-hole cut chain cancels hole by hole."""
        import klayout.db as kdb

        opened = self._opened(tmp_path, "two", lambda top, ly: (
            top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 9000, 5000)),
            top.shapes(ly.layer(2, 0)).insert(kdb.Box(1000, 1000,
                                                      3000, 4000)),
            top.shapes(ly.layer(2, 0)).insert(kdb.Box(5000, 1000,
                                                      8000, 3000))))
        two = opened.read_layer(1, 0) - opened.read_layer(2, 0)
        want = kdb.Region(kdb.Box(0, 0, 9000, 5000)) \
            - (kdb.Region(kdb.Box(1000, 1000, 3000, 4000))
               + kdb.Region(kdb.Box(5000, 1000, 8000, 3000)))
        assert int(row_perimeter(two).sum()) == want.perimeter() == 48000

    def test_a_sloped_hole(self, tmp_path):
        """A diamond hole: the cancelled cut plus exact sloped edges."""
        import klayout.db as kdb

        diamond = [kdb.Point(5000, 2000), kdb.Point(8000, 5000),
                   kdb.Point(5000, 8000), kdb.Point(2000, 5000)]
        opened = self._opened(tmp_path, "slope", lambda top, ly: (
            top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0,
                                                      10000, 10000)),
            top.shapes(ly.layer(2, 0)).insert(kdb.Polygon(diamond))))
        holed = opened.read_layer(1, 0) - opened.read_layer(2, 0)
        want = kdb.Region(kdb.Box(0, 0, 10000, 10000)) \
            - kdb.Region(kdb.Polygon(diamond))
        assert int(row_perimeter(holed).sum()) == want.perimeter() \
            == 56971

    def test_two_abutting_rows_stay_independent(self, tmp_path):
        """Cancellation is PER RING: a raw measurement still counts
        both walls of two separate rows that share a segment."""
        import klayout.db as kdb

        opened = self._opened(tmp_path, "abut", lambda top, ly: (
            top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000)),
            top.shapes(ly.layer(1, 0)).insert(kdb.Box(1000, 0,
                                                      2000, 1000))))
        layer = opened.read_layer(1, 0)
        raw = kdb.Region(kdb.Box(0, 0, 1000, 1000))
        raw.insert(kdb.Box(1000, 0, 2000, 1000))
        raw.merged_semantics = False
        assert int(row_perimeter(layer).sum()) == raw.perimeter() == 8000
