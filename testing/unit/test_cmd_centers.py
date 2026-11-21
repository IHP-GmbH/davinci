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
"""``centers`` -- a LENGTH first, then a FRACTION.

THE SIGNATURE IS THE TRAP AND IT IS PINNED HERE. The reference's own
declaration is ``centers(unsigned int length, double fraction)``, and
its DRC wrapper passes ``length`` through ``_make_value`` -- so the
first argument is a DIMENSION in microns and the second is a pure
ratio. Reading ``centers(0, 0.95)`` as two fractions would answer a
different question on every deck site that uses it, and both PDKs use
that exact spelling.

THE PART IS THE LONGER OF THE TWO READINGS: ``max(|e| * fraction,
length)``, centred on the edge's midpoint. With a zero length -- every
deck call -- the fraction decides, and the whole computation is exact
rational arithmetic: the midpoint is exact on a half-integer and the
offset is ``d * fraction / 2``.

EVERY EDGE ANSWERS. ``centers(0, 0)`` is the midpoint as a DEGENERATE
edge and ``centers(0, 1.0)`` is the edge itself; the reference emits
both rather than dropping them, so the row count never changes.

THE DIRECTION SURVIVES. A reversed edge answers a reversed part, which
is why the fixture compares ``(x1, y1, x2, y2)`` and not a normalised
pair.
"""

import pytest

import _cmdedges as ce

ORACLE = ce.load("centers")

# The five `centers` subjects, by the x of their column: an even box, an
# odd one, a hypotenuse of irrational length, four diagonals and a
# three-dbu edge. All at y = 400 000.
EVEN, ODD, HYPOTENUSE, DIAGONALS, TINY = 0, 100000, 200000, 300000, 400000


@pytest.fixture(scope="module")
def layers(tmp_path_factory):
    """The committed case's five source layers."""
    root = str(tmp_path_factory.mktemp("g14_centers"))
    return ce.receivers(ORACLE, ce.opened(ORACLE, root, "gds"))


def tile(layer, x):
    """One answer restricted to one column, as a sorted edge list."""
    return sorted(e for e in ce.edges_of(layer)
                  if round((e[0] + e[2]) / 200000) * 100000 == x)


class TestTheFraction:
    """(1) The second argument is a fraction of the edge's own length."""

    def test_the_middle_95_per_cent_of_a_1000_dbu_edge(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.95), EVEN)
        assert [25, 401000, 975, 401000] in got

    def test_the_middle_99_per_cent_leaves_5_dbu_at_each_end(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.99), EVEN)
        assert [5, 401000, 995, 401000] in got

    def test_a_half_is_a_quarter_in_from_each_end(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.5), EVEN)
        assert [250, 401000, 750, 401000] in got

    def test_one_is_the_edge_itself(self, layers):
        assert (sorted(ce.edges_of(layers["fe_raw"].centers(0, 1.0)))
                == sorted(ce.edges_of(layers["fe_raw"])))


class TestTheEndpoints:
    """(2) What the rounding does at the ends of the range."""

    def test_a_zero_fraction_is_the_midpoint_twice(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.0), EVEN)
        assert all(e[0] == e[2] and e[1] == e[3] for e in got)

    def test_no_row_is_lost_at_a_zero_fraction(self, layers):
        got = layers["fe_raw"].centers(0, 0.0)
        assert int(got.size) == int(layers["fe_raw"].size)

    def test_an_odd_length_rounds_half_away_from_zero(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.0), ODD)
        assert [100500, 400000, 100500, 400000] in got

    def test_a_reversed_edge_answers_a_reversed_part(self, layers):
        got = tile(layers["fe_raw"].centers(0, 0.5), EVEN)
        assert [750, 400000, 250, 400000] in got


class TestTheLength:
    """(3) The first argument is a dimension, in microns."""

    def test_a_tenth_of_a_micron_is_a_hundred_dbu(self, layers):
        got = tile(layers["fe_raw"].centers(0.1), EVEN)
        assert [450, 401000, 550, 401000] in got

    def test_the_longer_reading_wins(self, layers):
        by_length = tile(layers["fe_raw"].centers(0.1, 0.05), EVEN)
        assert [450, 401000, 550, 401000] in by_length

    def test_and_the_fraction_wins_when_it_is_longer(self, layers):
        both = tile(layers["fe_raw"].centers(0.1, 0.95), EVEN)
        assert [25, 401000, 975, 401000] in both

    def test_a_sloped_edge_takes_the_length_branch_too(self, layers):
        got = tile(layers["fe_raw"].centers(0.007, 0.0), HYPOTENUSE)
        assert got and all(e[0] != e[2] or e[1] != e[3] for e in got)


class TestTheAnswerShape:
    """(4) What the command returns."""

    def test_one_row_out_per_row_in(self, layers):
        got = layers["fe_raw"].centers(0, 0.95)
        assert int(got.size) == int(layers["fe_raw"].size)

    def test_the_answer_owns_its_coordinates(self, layers):
        assert not layers["fe_raw"].centers(0, 0.95).is_ref

    def test_a_polygon_receiver_is_refused(self, layers):
        with pytest.raises(TypeError):
            layers["r"].centers(0, 0.95)

    def test_a_length_beyond_int64_is_refused(self, layers):
        with pytest.raises(OverflowError):
            layers["fe_raw"].centers(1e12)
