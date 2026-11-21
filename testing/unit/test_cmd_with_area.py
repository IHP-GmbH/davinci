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
"""``with_area`` -- every spelling of it, and the pieces underneath.

FIVE SIGNATURES, ONE COMMAND. ``with_area(min, nil)``,
``with_area(nil, max)``, ``with_area(min, max)``, ``with_area(v)`` and
the deck-variable form that is just ``(min, nil)`` with a name in front:
one implementation covers them and each is asserted separately here.
The deck-variable form is not a sixth code path -- a rule held in a Ruby
local renders as the same two-argument call -- and
``test_a_deck_variable_is_the_min_only_form`` is where that is said.

THE NUMBERS ARE THE ORACLE'S, NOT A DERIVATION. Three of these tests
would pass under a reading that was measured WRONG and is worth naming,
because each was expensive to establish:

* the window is HALF-OPEN. A polygon exactly on the minimum is KEPT and
  one exactly on the maximum is NOT, so ``exact_min`` and ``exact_max``
  below are the two that discriminate.
* a row's area is the FLOORED HALF of the doubled shoelace, against a
  SINGLE threshold. The triangle exists for this: its doubled area is
  ODD, so an implementation that doubled the threshold instead would
  select nothing where ``test_the_exact_form_admits_an_odd_double``
  selects it.
* the micron conversion rounds HALF AWAY FROM ZERO. Python's ``round``
  is half-to-even and gives the threshold below, which selects one
  polygon too many -- ``test_it_is_not_half_to_even`` is that fork.

AND THE ORACLE ITSELF IS COMMITTED. ``TestTheStoredOracle`` replays ten
sealed KLayout 0.30.9 measurements out of
``data/with_area/klayout_0_30_9.json`` -- the geometry that was measured
and the marker count that came back, counted from the stored reports.
Those runs are one-time and their reports live in a scratch directory;
the fixture is what survives, and it turns each ruling above into a
permanent regression rather than a claim in a document.

NO LAYOUT IS COMMITTED AND NONE IS READ FROM THE CORPUS. Every subject
here -- the five hand-sized polygons and the ten replayed cases alike --
is written into the run's temporary directory from vertex lists, a few
hundred bytes at a time.
"""

import json
import os

import numpy as np
import pytest

import _klgeom
import davinci.report as report_module
# area_threshold / window_bounds are the interface's own argument
# conversion (the native with_area reads them).
from davinci._hostforms import area_threshold, window_bounds
from davinci.layer import Layer
from davinci.layout import Layout

# Rectangles as (width, height) in dbu, then the triangle. The library
# default is 1000 dbu per micron, so an area in dbu**2 is its value in
# um**2 times 1e6.
RECTS = ((100, 200), (100, 100), (300, 400), (50, 50))
TRIANGLE = [(0, 0), (1001, 0), (0, 1001)]

# What the five rows measure, sorted. The triangle's DOUBLED area is
# 1001*1001 = 1_002_001, which is odd: its true area ends in a half and
# the reported one floors to 501_000.
AREAS = [2500, 10000, 20000, 120000, 501000]
TRIANGLE_AREA2 = 1002001

# A ring with three distinct, non-adjacent-duplicate vertices and an
# exact area of ZERO. No file can deliver one -- the reader drops an
# exact-zero-area ring while decoding, measured in BOTH containers --
# so the only way to put one in front of the kernel is to build it.
FLAT_RING = [(0, 0), (1000, 0), (2000, 0), (3000, 0)]

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "with_area")


def _load_oracle():
    """The committed KLayout 0.30.9 answers.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "cases": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the ten runs
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(DATA, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
STEMS = [c["stem"] for c in ORACLE["cases"]]
# The cases with subject geometry. The empty one has no areas to read,
# so it is filtered out at COLLECTION rather than skipped in the body.
RING_STEMS = [c["stem"] for c in ORACLE["cases"] if c["rings"]]


def _rect(width, height, dx):
    """One axis-aligned rectangle, shifted clear of its neighbours.

    Parameters
    ----------
    width, height : int
        Side lengths in database units.
    dx : int
        Offset along x, so no two fixtures touch.

    Returns
    -------
    list of tuple
        Four vertices, counter-clockwise, first point not repeated.
    """
    return [(dx, 0), (dx + width, 0), (dx + width, height), (dx, height)]


def _areas(layer):
    """The areas a layer reports, as a sorted list of Python ints.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of int
        Sorted, because NOTHING fixes the reader's row order and a
        positional comparison would assert something untrue.
    """
    return sorted(_klgeom.row_areas(layer))


def _made(rings):
    """A polygon layer built from vertex lists, owning its arrays.

    Parameters
    ----------
    rings : list of list of tuple
        One vertex list per row, first point not repeated.

    Returns
    -------
    davinci.layer.Layer
        A ``polygon`` layer with NO layout behind it.
    """
    pts = [p for ring in rings for p in ring]
    x = np.array([p[0] for p in pts], dtype=np.int32)
    y = np.array([p[1] for p in pts], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.uint32)
    return Layer.from_vertices(1, 0, x, y, sizes)


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    """Five polygons of known area on 1/0, plus a label on 7/0.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    str
        Path to the written GDS.

    Notes
    -----
    THE LABEL IS PART OF THE FIXTURE. A text layer is the cheapest
    layer that HAS a layout and is not polygons, which is the only way
    to reach the command's kind refusal -- a constructed edge layer
    would be refused earlier, for having no layout at all.
    """
    import _gdsgen
    import _layoutgen

    root = str(tmp_path_factory.mktemp("with_area"))
    body = b"".join(_gdsgen.boundary(1, 0, _rect(w, h, 2000 * i))
                    for i, (w, h) in enumerate(RECTS))
    body += _gdsgen.boundary(1, 0, [(x + 12000, y) for x, y in TRIANGLE])
    body += _gdsgen.text(7, 0, 0, 0, "LBL")
    return _layoutgen.write(
        os.path.join(root, "areas.gds"),
        _gdsgen.library(_gdsgen.structure("AREAS", body)))


@pytest.fixture
def polys(design):
    """The fixture's polygon layer, freshly opened.

    Parameters
    ----------
    design : str
        The written GDS.

    Returns
    -------
    davinci.layer.Layer
        Layer 1/0, five rows.

    Notes
    -----
    FUNCTION scoped like ``opened``: a Layout is mutable state, so a
    shared one would make these tests order-dependent.
    """
    return Layout(design).read_layer(1, 0)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt as a GDS in the run's directory.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Case stem to the path of its written layout.

    Notes
    -----
    ALWAYS GDS, WHATEVER THE CASE WAS WRITTEN AS. Two of the committed
    cases were OASIS, and the pair that exists to ask whether the
    container matters -- the same donuts wound both ways, one file per
    format -- came back with the identical answer from the oracle. So
    the container is not what these replays are testing, and one writer
    keeps them comparable.
    """
    import _gdsgen
    import _layoutgen

    root = str(tmp_path_factory.mktemp("wa_oracle"))
    out = {}
    for case in ORACLE["cases"]:
        body = b"".join(
            _gdsgen.boundary(case["layer"], case["datatype"], ring["pts"])
            for ring in case["rings"])
        if case.get("decoy"):
            body += _gdsgen.boundary(case["decoy"]["layer"],
                                     case["decoy"]["datatype"],
                                     case["decoy"]["pts"])
        out[case["stem"]] = _layoutgen.write(
            os.path.join(root, case["stem"] + ".gds"),
            _gdsgen.library(_gdsgen.structure(case["top"], body)))
    return out


def _case(stem):
    """One committed case by stem.

    Parameters
    ----------
    stem : str
        The case id.

    Returns
    -------
    dict
        Its record.
    """
    return next(c for c in ORACLE["cases"] if c["stem"] == stem)


class TestAreaThreshold:
    """Square microns to an integer threshold in dbu**2."""

    def test_a_decimal_value_is_exact(self):
        assert area_threshold(0.0484, 1000) == 48400

    def test_a_six_place_deck_literal_is_exact(self):
        assert area_threshold(15000.001, 1000) == 15000001000

    def test_an_integer_value_converts(self):
        assert area_threshold(2, 1000) == 2000000

    def test_zero_converts_to_zero(self):
        assert area_threshold(0, 1000) == 0

    def test_a_half_rounds_away_from_zero(self):
        assert area_threshold(0.0000005, 1000) == 1

    def test_it_is_not_half_to_even(self):
        assert area_threshold(0.0000025, 1000) == 3

    def test_it_does_not_truncate(self):
        assert area_threshold(0.0000009, 1000) == 1

    def test_the_width_comes_from_the_run(self):
        assert area_threshold(0.0484, 2000) == 193600


class TestWindowBounds:
    """One argument or two, and what each spells."""

    def test_one_argument_is_the_exact_form(self):
        assert window_bounds((0.5,)) == (0.5, 0.5, True)

    def test_two_arguments_are_a_half_open_window(self):
        assert window_bounds((1, 2)) == (1, 2, False)

    def test_an_open_bound_passes_through_as_none(self):
        assert window_bounds((None, 2)) == (None, 2, False)

    def test_no_argument_refuses(self):
        with pytest.raises(TypeError, match="one bound"):
            window_bounds(())

    def test_three_arguments_refuse(self):
        with pytest.raises(TypeError, match="got 3"):
            window_bounds((1, 2, 3))


class TestTheWindowOnTheCommand:
    """The window's own rules, asked of the command on the five rows.

    The areas are ``AREAS``; every bound below sits exactly on one of
    them, so each test discriminates the end it names.
    """

    def test_the_lower_bound_is_inclusive(self, polys):
        assert _areas(polys.with_area(0.01, None)) == [10000, 20000, 120000,
                                                       501000]

    def test_the_upper_bound_is_exclusive(self, polys):
        assert _areas(polys.with_area(None, 0.01)) == [2500]

    def test_the_exact_form_keeps_the_equal_row(self, polys):
        assert _areas(polys.with_area(0.01)) == [10000]

    def test_both_open_is_the_identity(self, polys):
        assert sorted(polys.with_area(None, None).index_ref.tolist()) == [
            0, 1, 2, 3, 4]

    def test_zero_is_a_bound_and_keeps_every_row(self, polys):
        assert polys.with_area(0, None).size == 5

    def test_lo_above_hi_is_empty_and_does_not_raise(self, polys):
        assert polys.with_area(0.02, 0.01).size == 0

    def test_an_empty_receiver_gives_an_empty_answer(self, polys):
        empty = polys.with_area(0.03)
        assert empty.size == 0
        assert empty.with_area(0.001, 0.002).size == 0

    def test_the_rows_are_ascending_int64(self, polys):
        got = np.asarray(polys.with_area(None, None).index_ref)
        assert got.dtype == np.int64
        assert got.tolist() == sorted(got.tolist())


class TestRowArea:
    """One integer per row, and where the halving happens."""

    def test_it_measures_every_row(self, polys):
        assert _areas(polys) == AREAS

    def test_the_doubled_area_can_be_odd(self, polys):
        assert TRIANGLE_AREA2 in _klgeom.row_area2(polys)

    def test_the_area_is_the_floored_half(self, polys):
        doubled = sorted(_klgeom.row_area2(polys))
        assert _areas(polys) == [v >> 1 for v in doubled]


class TestWithAreaSignatures:
    """The five rows of the variant matrix, one test each."""

    def test_min_only(self, polys):
        assert _areas(polys.with_area(0.02, None)) == [20000, 120000, 501000]

    def test_max_only(self, polys):
        assert _areas(polys.with_area(None, 0.02)) == [2500, 10000]

    def test_both_bounds(self, polys):
        assert _areas(polys.with_area(0.01, 0.12)) == [10000, 20000]

    def test_the_exact_form(self, polys):
        assert _areas(polys.with_area(0.02)) == [20000]

    def test_a_deck_variable_is_the_min_only_form(self, polys):
        rule = 0.02
        assert _areas(polys.with_area(rule, None)) == _areas(
            polys.with_area(0.02, None))


class TestWithAreaBoundaries:
    """Where the rulings bite: the two ends, the odd double, the nils."""

    def test_a_polygon_exactly_on_the_minimum_is_kept(self, polys):
        assert 20000 in _areas(polys.with_area(0.02, None))

    def test_a_polygon_exactly_on_the_maximum_is_dropped(self, polys):
        assert 20000 not in _areas(polys.with_area(None, 0.02))

    def test_the_exact_form_admits_an_odd_double(self, polys):
        assert _areas(polys.with_area(0.501)) == [501000]

    def test_both_bounds_open_selects_everything(self, polys):
        assert _areas(polys.with_area(None, None)) == AREAS

    def test_a_zero_minimum_is_a_live_bound(self, polys):
        assert _areas(polys.with_area(0, None)) == AREAS

    def test_a_minimum_above_the_maximum_is_empty(self, polys):
        assert polys.with_area(0.12, 0.01).size == 0

    def test_an_inverted_window_does_not_raise(self, polys):
        assert polys.with_area(0.12, 0.01).is_ref


class TestWithAreaResult:
    """What comes back: a reference, and one hop to the owner."""

    def test_it_is_a_polygon_reference(self, polys):
        assert polys.with_area(0.02, None).lay_type == "polygon_ref"

    def test_it_keeps_the_layer_number(self, polys):
        got = polys.with_area(0.02, None)
        assert (got.layer, got.datatype) == (1, 0)

    def test_its_size_is_the_row_count(self, polys):
        assert polys.with_area(0.02, None).size == 3

    def test_index_ref_names_the_owner_rows(self, polys):
        got = polys.with_area(0.02, None)
        assert got.index_ref.tolist() == sorted(got.index_ref.tolist())
        assert len(got.index_ref) == 3

    def test_a_filter_of_a_filter_composes(self, polys):
        got = polys.with_area(0.01, None).with_area(None, 0.12)
        assert _areas(got) == [10000, 20000]
        assert got.lay_type == "polygon_ref"

    def test_an_empty_layer_gives_an_empty_reference(self, design):
        empty = Layout(design).read_layer(99, 0)
        got = empty.with_area(0.01, None)
        assert got.size == 0 and got.is_ref

    def test_a_text_layer_refuses(self, design):
        labels = Layout(design).read_labels(7, 0)
        with pytest.raises(TypeError):
            labels.with_area(0.01, None)

    def test_a_layer_with_no_layout_refuses(self):
        x = np.array([0, 100, 100, 0], dtype=np.int32)
        y = np.array([0, 0, 100, 100], dtype=np.int32)
        made = Layer.from_vertices(1, 0, x, y,
                                   np.array([4], dtype=np.uint32))
        with pytest.raises(NotImplementedError, match="no layout"):
            made.with_area(0.01, None)


class TestAZeroAreaRow:
    """The one branch no file can reach, pinned where it lives.

    A ring of exact area zero is dropped while DECODING -- measured in
    both containers, on a flat ring, a diagonal one and a spike -- so
    ``with_area`` can never meet one through a read. It can meet one
    through a constructed layer, and a constructed layer has no layout
    to convert a micron rule against, so the command refuses before the
    kernel runs. What is left, and what is asserted here, is that the
    measurement is total over the row, and that the command refuses.
    """

    def test_the_measurement_is_zero_and_does_not_raise(self):
        assert _klgeom.row_area2(_made([FLAT_RING])).tolist() == [0]

    def test_the_floored_half_of_zero_is_zero(self):
        assert _areas(_made([FLAT_RING])) == [0]

    def test_it_measures_beside_a_real_row(self):
        made = _made([FLAT_RING, _rect(100, 200, 9000)])
        assert _areas(made) == [0, 20000]

    def test_the_command_itself_never_gets_there(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            _made([FLAT_RING]).with_area(0, None)


class TestTheExactArmPairs:
    """``with_area(N)`` and ``with_area(N, N)`` are NOT the same select.

    The exact form is a DEGENERATE WINDOW and not a second code path:
    ONE bound spells ``lo == hi`` with the upper end made INCLUSIVE.
    TWO bounds never are. The same number written twice is therefore
    ``T <= A < T``, which no row can satisfy -- the half-open upper
    bound the oracle measured on files, at the one point where it
    empties the select. Reading the shared implementation as a shared
    ANSWER is the mistake this class exists to stop.

    The exact form's threshold stays single while the measurement is
    halved and floored, which is why one value of ``N`` admits a
    doubled area of both ``2N`` and ``2N + 1`` -- measured on a real
    file by the oracle, and asserted here on both parities at once.
    That also fixes what ``with_area(N)`` DOES equal as a window: the
    half-open one ending at the NEXT dbu**2, never at ``N`` itself.
    """

    def test_an_even_double_is_admitted(self, polys):
        assert _areas(polys.with_area(0.02)) == [20000]

    def test_an_odd_double_is_admitted(self, polys):
        assert _areas(polys.with_area(0.501)) == [501000]

    def test_the_degenerate_window_is_empty_on_an_even_double(self, polys):
        assert polys.with_area(0.02).size == 1
        assert polys.with_area(0.02, 0.02).size == 0

    def test_the_degenerate_window_is_empty_on_an_odd_double(self, polys):
        assert polys.with_area(0.501).size == 1
        assert polys.with_area(0.501, 0.501).size == 0

    def test_the_exact_form_is_the_window_to_the_next_dbu2(self, polys):
        got = polys.with_area(0.02).index_ref.tolist()
        assert got == polys.with_area(0.02, 0.020001).index_ref.tolist()
        assert len(got) == 1

    def test_that_pairing_holds_on_an_odd_double_too(self, polys):
        got = polys.with_area(0.501).index_ref.tolist()
        assert got == polys.with_area(0.501, 0.501001).index_ref.tolist()
        assert len(got) == 1

    def test_the_admitted_doubles_are_2t_and_2t_plus_one(self, polys):
        picked = _klgeom.row_area2(polys.with_area(0.501)).tolist()
        assert picked == [2 * 501000 + 1]

    def test_a_value_no_row_has_selects_nothing(self, polys):
        assert polys.with_area(0.03).size == 0
        assert polys.with_area(0.03, 0.03).size == 0


class TestTheReferenceContracts:
    """What every later command of this group inherits from here.

    ``with_area`` is the first full select of the polygon group, so the
    reference machinery is proven through it: the answer NAMES rows of
    the ultimate owning array and copies no coordinate, whatever depth
    of filtering produced it. ``test_layer_forget`` owns the same
    promises for the select primitive; these assert them for the
    COMMAND, because the command is what a deck calls.
    """

    def test_the_columns_are_the_owners_own_objects(self, polys):
        got = polys.with_area(0.02, None)
        merged = polys.merged()            # the columns every command reads
        assert got.x is merged.x
        assert got.y is merged.y
        assert got.offsets is merged.offsets

    def test_the_size_is_the_length_of_the_index(self, polys):
        got = polys.with_area(0.02, None)
        assert got.size == len(got.index_ref)

    def test_a_chained_filter_indexes_the_BASE(self, polys):
        base = _klgeom.row_areas(polys).tolist()
        got = polys.with_area(0.01, None).with_area(None, 0.12)
        assert sorted(base[i] for i in got.index_ref.tolist()) == [10000,
                                                                   20000]

    def test_a_chained_filter_is_a_subset_of_its_input(self, polys):
        first = polys.with_area(0.01, None)
        got = first.with_area(None, 0.12)
        assert set(got.index_ref.tolist()) <= set(first.index_ref.tolist())

    def test_it_reads_after_its_intermediate_is_forgotten(self, polys):
        first = polys.with_area(0.01, None)
        got = first.with_area(None, 0.12)
        first.forget()
        assert _areas(got) == [10000, 20000]

    def test_forgetting_the_reference_releases_nothing(self, polys):
        assert polys.with_area(0.02, None).forget() is False

    def test_the_owner_survives_forgetting_the_reference(self, polys):
        got = polys.with_area(0.02, None)
        got.forget()
        assert _areas(polys) == AREAS

    def test_forgetting_the_owner_itself_is_a_no_op(self, polys):
        """``None`` and nothing dropped -- the owner is still readable."""
        assert polys.forget() is None
        assert _areas(polys) == AREAS


class TestTheReportPath:
    """A polygon reference reaches the report DB unmaterialised.

    The writer takes the reference's index as its ``rows`` and reads
    the coordinates out of the OWNER, so a filtered layer is written
    without ever building a layer of its own. This is the end-to-end
    shape every comparison against KLayout uses.
    """

    def test_it_writes_one_item_per_selected_row(self, design, tmp_path):
        layout = Layout(design)
        rep = report_module.report(str(tmp_path / "a.lyrdb"), layout,
                                   "with_area")
        assert rep.add_output(layout.read_layer(1, 0)
                              .with_area(0.02, None)) == 3

    def test_the_saved_file_carries_them(self, design, tmp_path):
        out = str(tmp_path / "b.lyrdb")
        layout = Layout(design)
        rep = report_module.report(out, layout, "with_area")
        rep.add_output(layout.read_layer(1, 0).with_area(0.02, None))
        rep.save()
        with open(out, encoding="utf-8") as fh:
            text = fh.read()
        assert "<report-database>" in text
        assert text.count("<item>") == 3

    def test_rows_compose_through_the_reference(self, design, tmp_path):
        layout = Layout(design)
        rep = report_module.report(str(tmp_path / "c.lyrdb"), layout,
                                   "with_area")
        got = layout.read_layer(1, 0).with_area(0.02, None)
        assert rep.add_output(got, rows=np.array([0], dtype=np.int64)) == 1

    def test_an_empty_selection_writes_nothing(self, design, tmp_path):
        out = str(tmp_path / "d.lyrdb")
        layout = Layout(design)
        rep = report_module.report(out, layout, "with_area")
        assert rep.add_output(layout.read_layer(1, 0)
                              .with_area(0.12, 0.01)) == 0
        rep.save()
        assert os.path.getsize(out) > 0

    def test_a_forgotten_reference_is_refused(self, design, tmp_path):
        layout = Layout(design)
        rep = report_module.report(str(tmp_path / "e.lyrdb"), layout,
                                   "with_area")
        got = layout.read_layer(1, 0).with_area(0.02, None)
        got.forget()
        with pytest.raises(RuntimeError, match="forgotten"):
            rep.add_output(got)


class TestTheStoredOracle:
    """Ten sealed KLayout 0.30.9 answers, replayed.

    Each case is the geometry a one-time reference run measured and the
    marker count that run produced, counted out of the stored report.
    The runs are not repeatable within this campaign and their reports
    live outside any repository, so this fixture is the only durable
    form the measurement has. A disagreement here is a change in what
    ``with_area`` MEANS, not a flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000

    def test_every_case_carries_one_or_two_bounds(self):
        assert STEMS
        assert all(1 <= len(c["bounds"]) <= 2 for c in ORACLE["cases"])

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_is_written_at_the_measured_dbu(self, stem,
                                                       replays):
        assert int(Layout(replays[stem]).dbu) == ORACLE["dbu"]

    @pytest.mark.parametrize("stem", RING_STEMS)
    def test_the_replay_reads_the_areas_that_were_measured(self, stem,
                                                           replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        assert _areas(layout.read_layer(case["layer"],
                                        case["datatype"])) == case["areas"]

    def test_exactly_one_case_carries_no_geometry(self):
        """The collection filter is itself pinned.

        The areas above are parametrised over the cases that HAVE
        geometry rather than skipping the one that does not -- a case
        generated only to skip is noise in every summary it reaches.
        This is what stops that filter from silently emptying.
        """
        assert len(RING_STEMS) == len(STEMS) - 1

    @pytest.mark.parametrize("stem", STEMS)
    def test_it_selects_what_klayout_selected(self, stem, replays):
        case = _case(stem)
        layer = Layout(replays[stem]).read_layer(case["layer"],
                                                 case["datatype"])
        got = layer.with_area(*case["bounds"])
        assert got.size == case["klayout_violations"]
