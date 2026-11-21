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
"""``with_density`` -- the tiled density scan, against its committed oracle.

FOUR THINGS DECIDE THE ANSWER and none of them is guessable, so each has
a variant that would come out differently if it were decided the other
way, and each is asserted against what the CORPUS predicts as well as
against the stored reference:

* WHERE THE GRID STARTS -- centred on the total box when no
  ``tile_origin`` is given, and when one IS given it names the grid
  CELL's corner, not the window's;
* WHAT THE WINDOW IS -- the grid steps by ``tile_step`` and the measured
  window is that cell grown to ``tile_size``, so a smaller step means
  OVERLAPPING windows;
* WHAT A PARTIAL WINDOW DIVIDES BY -- the whole window under
  ``padding_zero``, the boundary area inside it under
  ``padding_ignore``;
* WHETHER THE RANGE INCLUDES ITS ENDS -- it does, at both, and the
  corpus is built so that 25 % and 56.25 % are exact ties to land on.

And the one nobody would guess: a 1x1 grid emits NO WINDOW AT ALL, while
a row and a column are still grids -- which is what the IHP deck's own
BACKUP SCANS rest on.

The refusals and the two option spellings are ``test_cmd_density.py``.
"""

import pytest

import _cmddensity as cx

ORACLE = cx.load()

#: The corpus's three bands, as the density each window over one reads.
BANDS = {"sparse": 0.25, "dense": 0.5625, "empty": 0.0}


@pytest.fixture(scope="module", params=cx.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("g11d" + request.param)
    return cx.receivers(ORACLE, cx.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", cx.answers(ORACLE),
                         ids=lambda r: f"VAR{r['var']}")
def test_matches_the_reference(case, record):
    got = cx.rings_of(cx.call(record, case))
    assert got == record["rings"], (
        f"VAR {record['var']} {record['reference']}: "
        f"{len(got)} windows against {record['count']}")


def test_the_fixture_names_its_reference_version():
    assert ORACLE["klayout"] == "0.30.9"
    assert ORACLE["command"] == "with_density"


def test_every_variant_cites_both_engines_calls():
    for record in cx.answers(ORACLE):                  # loop-ok: args
        assert "density(" in record["reference"]
        assert "density(" in record["davinci"]


def _answer(var):
    return next(r for r in cx.answers(ORACLE) if r["var"] == var)


# ------------------------------------------------ what the corpus predicts

def test_an_explicit_grid_is_exactly_the_grid_asked_for():
    """`tile_origin(0,0)` + `tile_count(5,5)` is 25 windows on the fill's
    own 4 um pitch, so every window sees ONE band."""
    rings = _answer(7)["rings"]
    assert len(rings) == 25
    corners = {(min(p[0] for p in r), min(p[1] for p in r)) for r in rings}
    assert corners == {(i * 4000, j * 4000)            # loop-ok: args
                       for i in range(5) for j in range(5)}
    for ring in rings:                                 # loop-ok: args
        xs = {p[0] for p in ring}
        ys = {p[1] for p in ring}
        assert max(xs) - min(xs) == 4000
        assert max(ys) - min(ys) == 4000


def test_the_range_includes_both_of_its_ends():
    """25 % is EXACTLY the sparse band's density, and 56.25 % the dense
    band's, so a closed end takes them and an open one would not."""
    exactly = {tuple(map(tuple, r)) for r in _answer(4)["rings"]}
    upper = {tuple(map(tuple, r)) for r in _answer(5)["rings"]}
    lower = {tuple(map(tuple, r)) for r in _answer(6)["rings"]}
    everything = {tuple(map(tuple, r)) for r in _answer(7)["rings"]}
    assert len(exactly) == 10, "the two sparse columns, five windows each"
    assert exactly <= upper, "[0, 0.25] must contain the 0.25 windows"
    assert exactly <= lower, "[0.25, 1] must contain them too"
    assert upper | lower == everything
    assert upper & lower == exactly


def test_a_bound_is_read_as_a_decimal_and_not_as_a_float():
    """0.5625 is 9/16, the dense band's density exactly.

    A comparison that went through a float quotient would need the
    reference's own 1e-10 slack to land on it; an exact rational does
    not.
    """
    assert _answer(8)["count"] == 10, "the two dense columns"


def test_the_complement_is_over_the_same_windows():
    """`without_density` is the grid minus `with_density`, not the plane
    minus it: a window the scan never made is in neither."""
    kept = {tuple(map(tuple, r)) for r in _answer(6)["rings"]}
    dropped = {tuple(map(tuple, r)) for r in _answer(16)["rings"]}
    everything = {tuple(map(tuple, r)) for r in _answer(7)["rings"]}
    assert not kept & dropped
    assert kept | dropped == everything


def test_a_smaller_step_makes_the_windows_overlap():
    """The grid pitch is `tile_step`; the window stays `tile_size`.

    And `tile_origin` names the GRID CELL's corner, not the window's:
    the window is that cell grown by `(size - step) / 2` on each side,
    so an origin of 0 puts the first WINDOW at -1 um. Getting that
    backwards would shift every window of every scan by half a border.
    """
    rings = _answer(11)["rings"]
    assert len(rings) == 81, "9 x 9 cells on an explicit grid"
    for ring in rings:                                 # loop-ok: args
        xs = {p[0] for p in ring}
        assert max(xs) - min(xs) == 4000, "the window is still tile_size"
    lows = sorted({min(p[0] for p in r) for r in rings})
    assert lows == [-1000 + i * 2000 for i in range(9)], (
        "the grid steps by 2 um from a window half a border left of the "
        "origin")


def test_a_row_or_a_column_is_still_a_grid():
    """`has_tiles` is `nx > 1 || ny > 1`, so only 1x1 is not a grid.

    The IHP deck's backup scans are exactly a row and a column -- they
    exist to cover what the 1x1 base scan drops -- so the rule has to be
    exactly 1x1 and not "either axis is one".
    """
    assert _answer(17)["count"] == 5, "5 x 1 is five windows"
    assert _answer(18)["count"] == 5, "1 x 5 is five windows"


def test_a_one_by_one_grid_emits_nothing():
    """`has_tiles` is false there and the density script never runs.

    The IHP deck's own comment says so -- *"KLayout emits no window for
    the explicit 1x1 base scan"* -- and its backup scans exist to cover
    it. A 40 um window over a 20 um chip is exactly that case.
    """
    assert _answer(15)["count"] == 0


def test_padding_decides_what_a_partial_window_divides_by():
    """The same grid, the same windows, two different divisors.

    Under `padding_zero` a window hanging off the layout divides by its
    own whole area and reads as LOW density; under `padding_ignore` it
    divides by the boundary area inside it, so a window with more fill
    per unit of CHIP is no longer low.

    THE BOUND HAS TO BE CHOSEN TO SEPARATE THEM. At 0.1 both modes
    answer the empty right column and nothing else, which says nothing;
    at 0.2 a window half off the chip over the sparse band reads 0.125
    of its own area and 0.25 of the chip inside it, so it is in one
    answer and not the other.
    """
    same_zero = {tuple(map(tuple, r)) for r in _answer(13)["rings"]}
    same_ignore = {tuple(map(tuple, r)) for r in _answer(14)["rings"]}
    assert same_zero == same_ignore, (
        "at 0.1 the two modes agree, and a test that expected otherwise "
        "would be asserting the corpus and not the rule")
    zero = {tuple(map(tuple, r)) for r in _answer(19)["rings"]}
    ignore = {tuple(map(tuple, r)) for r in _answer(20)["rings"]}
    assert zero and ignore
    assert zero != ignore, "at 0.2 the two modes must part company"
    assert ignore < zero, (
        "dividing by the chip inside the window can only RAISE a partial "
        "window's density, so ignore selects a subset of zero here")


def test_the_grid_is_centred_when_no_origin_is_given():
    """Not started at the total box's corner.

    The corpus's material spans 0..15 um in x, so a corner-started 4 um
    grid would put a window edge on 0; the centred one does not.
    """
    lows = {min(p[0] for p in r) for r in _answer(1)["rings"]}
    assert lows, "the scan made windows"
    assert all(v % 4000 != 0 for v in lows), (
        "a centred grid does not land on the fill's own pitch here")
