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
"""``in_`` -- ring identity, and the ten readings it turns on.

ONE SIGNATURE, ONE KERNEL. ``a.in_(b)`` keeps the rows of ``a`` whose
ring is one of ``b``'s VALUES. There is no count, no window and no
second arity; the negated reading is its own command, ``not_in``.

THE NUMBERS ARE THE ORACLE'S, NOT A DERIVATION. Ten readings would each
pass some plausible implementation, and the one-time KLayout 0.30.9
bundle behind them cannot be repeated, so each has a test that FAILS
under the alternative:

* OVERLAP IS NOT MEMBERSHIP. Neither operand is merged and nothing is
  spatial: two overlapping receiver rows survive as two, and a receiver
  row that overlaps an argument row WITHOUT equalling it is dropped.
  ``test_a_row_that_overlaps_without_equalling_is_dropped`` is where a
  merged or interaction-based reading dies.
* THE CANON IS ROTATED, NOT STORED. A ring rolled to a different start
  vertex is the SAME value, direction preserved and with no reflect
  half. ``test_a_rolled_ring_is_the_same_value`` moves from three rows
  to one under a stored key, and
  ``test_a_rectangle_record_is_a_polygon_record`` is why it is
  load-bearing rather than academic -- our reader gives the two OASIS
  spellings of one box different start vertices.
* AND THERE IS NO REDUCED STAGE. A collinear midpoint survives both
  readers and makes a DIFFERENT value, so the vertex count stays the
  coarse key's first field:
  ``test_a_collinear_midpoint_is_a_different_value`` returns four rows
  under a reducing reading and two here.
* MULTIPLICITY FOLLOWS THE SUBJECT. Three receiver copies of a value the
  argument holds once are three rows out; one receiver copy of a value
  the argument holds twice is one. ``TestMultiplicityFollowsTheSubject``
  separates the two directions, which together exclude every pair-join
  emitting a row per matching pair.
* IDENTITY OF THE OPERANDS IS NEVER CONSULTED. The same object, a full
  reference over its rows, and an equal-valued INDEPENDENT layer are one
  answer -- ``test_the_object_the_copy_and_an_equal_layer_agree`` -- so
  no ``is``, no registry id and no whole-layer hash may short-circuit.
  The copy is spelled ``subject.select(arange)`` because a second read
  of a live layer RAISES (``src/core/hierarchy/layer_reader.cpp:230``, pinned
  by ``test_layout.py::test_reading_twice_REFUSES``).
* THE BOX IS A FILTER AND NEVER THE ANSWER. Two receiver rows whose bbox
  appears IDENTICALLY on the argument side were dropped:
  ``test_a_row_whose_box_is_present_is_still_dropped`` returns five
  rows under a bbox-only key and three here.
* AN EMPTY OPERAND PRINTS, NEVER RAISES, in all three arrangements --
  ``TestAnEmptyOperand``.
* THE DONUT IS RING IDENTITY, NOT REGION IDENTITY. The same annulus cut
  on the other side of its hole is a different value:
  ``test_the_donut_cut_on_the_other_side_is_out``. A region reading
  would need the merge machinery, and the reference does not want it.
* THERE IS NO COORDINATE GUARD. The reference answered at ``2**30 + 5``
  without raising, so ``in_`` builds its operand WITHOUT
  ``require_coord_bound``: ``test_it_answers_past_the_coordinate_bound``
  is the test a guard would fail.
* DBU IS A DECOY. Both operands are read at whatever width the run
  gives them and no rule value is converted, so the ``dbu = 1`` twin
  selects the same rows -- ``test_the_dbu_one_twin_selects_the_same_rows``.

AND THE ORACLE ITSELF IS COMMITTED. ``TestTheStoredOracle`` replays
every sealed cell out of ``data/in/``, each check carrying the log line
it was transcribed from. NO LAYOUT IS COMMITTED: every subject is
written into the run's temporary directory from the committed vertex
lists, in the container it was MEASURED in -- and where both containers
were measured (``c1``, ``c3``) both twins are committed, because the
finding is that the two readers AGREED.

WHAT IS NOT ASSERTED. Row ORDER. It was measured to be preserved on
every case and in both containers, and it is INFORMATION ONLY: nothing
in the format fixes it, so every comparison here is over sorted boxes.
"""

import json
import os

import numpy as np
import pytest

from davinci._hostforms import COORD_BOUND
from davinci.layout import Layout
import _cmdedges as ce

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "in")

# The committed guards name their species by name, because JSON has no
# way to carry a class.
EXCEPTIONS = {"TypeError": TypeError, "ValueError": ValueError,
              "OverflowError": OverflowError}


def _load_oracle():
    """The committed KLayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "log", "cases": [...], "guards": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the run
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(DATA, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
STEMS = [c["stem"] for c in ORACLE["cases"]]
REPLAYS = [(c["stem"], i) for c in ORACLE["cases"]
           for i, k in enumerate(c["checks"]) if k["asserted"]]
REPLAY_IDS = [f"{stem}:{i}" for stem, i in REPLAYS]
MAGNITUDE = [c["stem"] for c in ORACLE["cases"]
             if c["group"] == "magnitude"]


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


def _widest(stem):
    """The largest ``|coordinate|`` a case's committed rings carry.

    Parameters
    ----------
    stem : str
        The case id.

    Returns
    -------
    int
        ``max(|x|, |y|)`` over every vertex, which is the same vertex
        list both containers are written from.
    """
    return max(max(abs(v) for v in point)
               for ring in _case(stem)["rings"] for point in ring["pts"])


# WHERE THE TWO CONTAINERS PART -- AND WHERE THEY STOP PARTING. The
# width belongs to the RUN, never to the container. OASIS EVALUATES it
# at load, from the probed extent times a safety factor of two against
# 2**29 (`src/core/hierarchy/layout_database_probe.cpp:389`, the only caller
# of `select_coord_width`); GDS is born int32 and PROMOTES only when a
# coordinate does not fit (`src/core/common/coord_width.hpp:162-171`).
# So the widths differ exactly while every coordinate stays inside
# +-COORD_BOUND: past it the GDS side promotes too and BOTH read int64.
WITHIN_BOUND = [s for s in MAGNITUDE if _widest(s) <= COORD_BOUND]
PAST_BOUND = [s for s in MAGNITUDE if _widest(s) > COORD_BOUND]


def _element(ring, fmt):
    """One shape, in the container's own record.

    Parameters
    ----------
    ring : dict
        A committed ring record.
    fmt : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    bytes
        The record. C6's axis is the OASIS ``RECTANGLE``, which states
        a corner and a size and lets the READER invent the ring; GDS has
        no such spelling, so its twin is a boundary either way.
    """
    import _gdsgen
    import _oasisgen

    pts = [tuple(p) for p in ring["pts"]]
    lay, dat = ring["layer"], ring["datatype"]
    if fmt == "gds":
        return _gdsgen.boundary(lay, dat, pts)
    if ring["record"] == "rect":
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return _oasisgen.rectangle(lay, dat, min(xs), min(ys),
                                   max(xs) - min(xs), max(ys) - min(ys))
    return _oasisgen.polygon(lay, dat, pts, kind=4)


def _write(case, root, fmt=None):
    """One case as a layout, in the container it was MEASURED in.

    Parameters
    ----------
    case : dict
        A committed case record.
    root : str
        The run's temporary directory.
    fmt : str, optional
        Override the container -- only the magnitude twins use it, to
        put the same rings through the other reader.

    Returns
    -------
    str
        The path written.
    """
    import _gdsgen
    import _layoutgen
    import _oasisgen

    fmt = fmt or case["fmt"]
    body = b"".join(_element(r, fmt) for r in case["rings"])
    if fmt == "gds":
        blob = _gdsgen.library(_gdsgen.structure(case["top"], body),
                               user_per_db=1.0 / case["dbu"],
                               metres_per_db=1e-6 / case["dbu"])
    else:
        head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
                + _oasisgen.record(_oasisgen.XYABSOLUTE))
        blob = _oasisgen.assemble(head + body, unit=case["dbu"])
    return _layoutgen.write(
        os.path.join(root, f"{case['stem']}.{fmt}"), blob)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Case stem to the path of its written layout.
    """
    root = str(tmp_path_factory.mktemp("in_oracle"))
    return {c["stem"]: _write(c, root) for c in ORACLE["cases"]}


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    """The magnitude cases put through the OTHER container's reader.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Case stem to the path of its GDS twin.

    Notes
    -----
    THE SAME VERTEX LISTS, so a difference between the two can only be
    the reader's. It is the coordinate WIDTH that differs -- measured --
    and that is what makes the command's dtype-agnosticism testable at
    all.
    """
    root = str(tmp_path_factory.mktemp("in_twins"))
    return {s: _write(_case(s), root, fmt="gds") for s in MAGNITUDE}


def _layers(path, check):
    """The receiver and the argument one committed check names.

    Parameters
    ----------
    path : str
        The written layout.
    check : dict
        A committed check record.

    Returns
    -------
    tuple of davinci.layer.Layer
        Receiver and argument. For ``"self"`` they are the SAME object;
        for ``"copy"`` the argument is a FULL REFERENCE over every row
        of the receiver -- a different object naming the same stored
        rows, because a second read of a live layer RAISES.
    """
    layout = Layout(path)
    subject = layout.read_layer(*check["subject"]).raw()
    if check["mode"] == "self":
        return subject, subject
    if check["mode"] == "copy":
        return subject, subject.select(np.arange(int(subject.size))).raw()
    return subject, layout.read_layer(*check["arg"]).raw()


def _bboxes(layer):
    """Every row's bbox, numerically sorted.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of list
        ``[x0, y0, x1, y1]`` per row, sorted -- row order was measured
        to be preserved but nothing FIXES it, so a positional compare
        would assert something untrue.
    """
    out = []
    for i in range(int(layer.size)):
        v = layer.vertices_of(i)
        out.append([int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())])
    return sorted(out)


def _select(replays, stem, index):
    """Run one committed check and hand back what it asked and got.

    Parameters
    ----------
    replays : dict
        From the ``replays`` fixture.
    stem : str
        The case.
    index : int
        Which of its checks.

    Returns
    -------
    tuple
        ``(check, reference)``.
    """
    check = _case(stem)["checks"][index]
    subject, arg = _layers(replays[stem], check)
    return check, subject.in_(arg)


def _width(layer):
    """The coordinate width a layer was read at.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer that owns coordinates.

    Returns
    -------
    str
        ``"int32"`` or ``"int64"``.
    """
    return np.asarray(layer.x).dtype.name


class TestTheStoredOracle:
    """Every sealed KLayout 0.30.9 cell, replayed from committed data.

    Each check is the geometry a one-time reference run measured and the
    row set that run produced, read out of the stored log. The run is
    not repeatable within this campaign and its output lives outside any
    repository, so this fixture is the only durable form the measurement
    has. A disagreement here is a change in what ``in_`` MEANS, not a
    flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000
        assert ORACLE["log"] == "in_probe.drc.0.30.9.log"

    def test_it_covers_all_nine_groups(self):
        groups = {c["group"] for c in ORACLE["cases"]}
        assert groups == {"relation", "canon", "reduction", "multiplicity",
                          "identity", "empty", "holes", "magnitude", "dbu"}
        assert ORACLE["guards"]

    def test_every_check_cites_the_line_it_came_from(self):
        for case in ORACLE["cases"]:
            assert all(k["source"].startswith(ORACLE["log"] + ":")
                       for k in case["checks"])

    def test_every_case_carries_its_own_geometry(self):
        assert all(c["rings"] for c in ORACLE["cases"])
        assert all(p for r in _case("base_relation")["rings"]
                   for p in r["pts"])

    def test_both_twins_of_the_measured_pairs_are_committed(self):
        pairs = {(c["case"], c["fmt"]) for c in ORACLE["cases"]}
        assert {("c1_rotation", "oas"), ("c1_rotation", "gds")} <= pairs
        assert {("c3_collinear", "oas"), ("c3_collinear", "gds")} <= pairs

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_reads_the_rows_that_were_written(self, stem, replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        assert int(layout.dbu) == case["dbu"]
        written = len([r for r in case["rings"]
                       if [r["layer"], r["datatype"]]
                       == case["checks"][0]["subject"]])
        assert int(layout.read_layer(*case["checks"][0]["subject"]).size) \
            == written

    @pytest.mark.parametrize("stem", [c["stem"] for c in ORACLE["cases"]
                                      if c["empty"]])
    def test_a_declared_empty_layer_reads_as_empty(self, stem, replays):
        layout = Layout(replays[stem])
        for pair in _case(stem)["empty"]:
            assert int(layout.read_layer(*pair).size) == 0

    @pytest.mark.parametrize("stem,index", REPLAYS, ids=REPLAY_IDS)
    def test_it_selects_what_klayout_selected(self, stem, index, replays):
        check, got = _select(replays, stem, index)
        assert int(got.size) == check["n"]
        assert _bboxes(got) == check["bboxes"]


class TestOverlapIsNotMembership:
    """(S4.1) Neither operand is merged and nothing is spatial."""

    def test_two_overlapping_subject_rows_both_survive(self, replays):
        check, got = _select(replays, "e13_overlap", 0)
        assert int(got.size) == check["n"] == 5
        assert [0, 0, 6000, 6000] in _bboxes(got)
        assert [3000, 0, 9000, 6000] in _bboxes(got)

    def test_a_row_that_overlaps_without_equalling_is_dropped(self, replays):
        _, got = _select(replays, "e13_overlap", 0)
        assert [103000, 0, 109000, 6000] not in _bboxes(got)

    def test_no_merged_box_is_ever_emitted(self, replays):
        _, got = _select(replays, "e13_overlap", 0)
        assert [0, 0, 9000, 6000] not in _bboxes(got)


class TestTheCanonIsRotated:
    """(S4.2, S4.3) A rolled ring is the same value, in both readers."""

    def test_a_rolled_ring_is_the_same_value(self, replays):
        check, got = _select(replays, "c1_rotation_oas", 0)
        assert int(got.size) == check["n"] == 3
        assert _bboxes(got) == check["bboxes"]

    def test_the_gds_twin_answers_identically(self, replays):
        check, got = _select(replays, "c1_rotation_gds", 0)
        assert _bboxes(got) == check["bboxes"]
        assert check["bboxes"] == _case("c1_rotation_oas")["checks"][0][
            "bboxes"]

    def test_a_taller_box_is_not_collapsed_by_the_canon(self, replays):
        _, got = _select(replays, "c1_rotation_oas", 0)
        assert [300000, 0, 304000, 5000] not in _bboxes(got)

    def test_a_rectangle_record_is_a_polygon_record(self, replays):
        check, got = _select(replays, "c6_recordkind", 0)
        assert int(got.size) == check["n"] == 3
        assert _bboxes(got) == check["bboxes"]

    def test_the_two_oasis_spellings_reach_us_rolled_apart(self, replays):
        layout = Layout(replays["c6_recordkind"])
        rect = layout.read_layer(30, 0).vertices_of(0).tolist()
        poly = layout.read_layer(30, 1).vertices_of(0).tolist()
        assert rect != poly
        assert sorted(rect) == sorted(poly)


class TestThereIsNoReducedStage:
    """(S4.4) A collinear midpoint survives, and makes a new value."""

    def test_a_collinear_midpoint_is_a_different_value(self, replays):
        check, got = _select(replays, "c3_collinear_oas", 0)
        assert int(got.size) == check["n"] == 2
        assert _bboxes(got) == check["bboxes"]

    def test_the_gds_twin_answers_identically(self, replays):
        check, got = _select(replays, "c3_collinear_gds", 0)
        assert _bboxes(got) == check["bboxes"]

    def test_the_five_vertex_spelling_survived_the_reader(self, replays):
        layer = Layout(replays["c3_collinear_oas"]).read_layer(30, 1)
        assert 5 in [len(layer.vertices_of(i))
                     for i in range(int(layer.size))]


class TestMultiplicityFollowsTheSubject:
    """(S4.5) Nothing collapses on either side."""

    def test_three_subject_copies_of_one_value_are_three_rows(self, replays):
        check, got = _select(replays, "e10_dupout", 0)
        assert int(got.size) == check["n"] == 6
        assert _bboxes(got).count([200000, 0, 204000, 4000]) == 3

    def test_a_doubled_argument_keeps_the_subject_once(self, replays):
        _, got = _select(replays, "base_relation", 0)
        assert _bboxes(got).count([300000, 0, 304000, 4000]) == 1

    def test_the_self_form_keeps_every_row(self, replays):
        check, got = _select(replays, "e15_self", 0)
        assert int(got.size) == check["n"] == 8
        assert _bboxes(got) == check["bboxes"]

    def test_the_copy_of_the_same_keeps_every_row(self, replays):
        check, got = _select(replays, "e15_self", 1)
        assert int(got.size) == check["n"] == 8


class TestNoIdentityShortCircuit:
    """(S4.6) Values decide; which object holds them does not."""

    def test_the_object_the_copy_and_an_equal_layer_agree(self, replays):
        boxes = [_bboxes(_select(replays, "e19_sameobj", i)[1])
                 for i in range(3)]
        assert boxes[0] == boxes[1] == boxes[2]
        assert boxes[0] == _case("e19_sameobj")["checks"][0]["bboxes"]

    def test_a_proper_subset_argument_still_narrows(self, replays):
        check, got = _select(replays, "e19_sameobj", 3)
        assert int(got.size) == check["n"] == 1
        assert _bboxes(got) == [[0, 0, 4000, 4000]]

    def test_the_copy_is_a_reference_over_the_same_rows(self, replays):
        check = _case("e19_sameobj")["checks"][1]
        subject, arg = _layers(replays["e19_sameobj"], check)
        assert arg.lay_type == "polygon_ref"
        assert arg is not subject
        assert arg.index_ref.tolist() == list(range(int(subject.size)))


class TestTheBoxIsNotTheKey:
    """(S4.7) The coarse box filters; the full ring answers."""

    def test_the_measured_set_is_three_rows(self, replays):
        check, got = _select(replays, "base_relation", 0)
        assert int(got.size) == check["n"] == 3
        assert _bboxes(got) == check["bboxes"]

    def test_a_row_whose_box_is_present_is_still_dropped(self, replays):
        _, got = _select(replays, "base_relation", 0)
        kept = _bboxes(got)
        arg = Layout(replays["base_relation"]).read_layer(30, 1)
        assert [400000, 0, 404000, 4000] in _bboxes(arg)
        assert [400000, 0, 404000, 4000] not in kept
        assert [500000, 0, 506000, 6000] not in kept


class TestAnEmptyOperand:
    """(S4.8) Empty in, empty out, in all three arrangements."""

    @pytest.mark.parametrize("stem", ["e14_empty_subject", "e14_empty_arg",
                                      "e14_empty_both"])
    def test_it_answers_zero_and_does_not_raise(self, stem, replays):
        check, got = _select(replays, stem, 0)
        assert int(got.size) == check["n"] == 0
        assert got.lay_type == "polygon_ref"


class TestTheDonutSpelling:
    """(S4.9) Ring identity, not region identity."""

    def test_the_donut_cut_on_the_other_side_is_out(self, replays):
        check, got = _select(replays, "c5_holespell", 0)
        assert int(got.size) == check["n"] == 2
        assert [0, 0, 20000, 20000] not in _bboxes(got)

    def test_the_identical_spelling_and_the_reversed_one_are_in(self,
                                                                replays):
        _, got = _select(replays, "c5_holespell", 0)
        assert _bboxes(got) == [[100000, 0, 120000, 20000],
                                [300000, 0, 320000, 20000]]

    def test_a_taller_hole_is_out_despite_an_identical_box(self, replays):
        _, got = _select(replays, "c5_holespell", 0)
        assert [200000, 0, 220000, 20000] not in _bboxes(got)


class TestMagnitude:
    """(S4.10) No coordinate guard, and both widths answer alike.

    AND THE WIDTH IS THE RUN'S, NOT THE CONTAINER'S. Inside
    ``COORD_BOUND`` the same rings read int64 out of OASIS and int32
    out of GDS -- the difference that makes the command's
    dtype-agnosticism testable at all. At ``2**30 + 5`` the GDS side
    PROMOTES rather than staying narrow, so both containers read int64
    and there is no difference left to assert. That is why the width
    test is parametrized over ``WITHIN_BOUND`` and not over
    ``MAGNITUDE``: the whole list would assert of the beyond pair a
    difference the reader does not have.
    """

    @pytest.mark.parametrize("stem", MAGNITUDE)
    def test_it_answers_past_the_coordinate_bound(self, stem, replays):
        case = _case(stem)
        check, got = _select(replays, stem, 0)
        assert int(got.size) == check["n"]
        assert _bboxes(got) == check["bboxes"]
        assert case["group"] == "magnitude"

    def test_the_beyond_case_really_exceeds_the_bound(self, replays):
        layer = Layout(replays["e16_beyond_eq"]).read_layer(30, 0)
        assert max(_bboxes(layer)[0]) > COORD_BOUND
        assert max(_bboxes(layer)[0]) == (1 << 30) + 5

    def test_the_split_is_four_within_the_bound_and_two_past_it(self):
        assert len(WITHIN_BOUND) == 4
        assert len(PAST_BOUND) == 2

    @pytest.mark.parametrize("stem", WITHIN_BOUND)
    def test_the_two_containers_read_it_at_different_widths(self, stem,
                                                            replays, twins):
        assert _width(Layout(replays[stem]).read_layer(30, 0)) == "int64"
        assert _width(Layout(twins[stem]).read_layer(30, 0)) == "int32"

    @pytest.mark.parametrize("stem", PAST_BOUND)
    def test_past_the_bound_both_containers_widen(self, stem, replays,
                                                  twins):
        assert _width(Layout(replays[stem]).read_layer(30, 0)) == "int64"
        assert _width(Layout(twins[stem]).read_layer(30, 0)) == "int64"

    @pytest.mark.parametrize("stem", MAGNITUDE)
    def test_the_answer_does_not_depend_on_the_width(self, stem, replays,
                                                     twins):
        check = _case(stem)["checks"][0]
        layout = Layout(twins[stem])
        got = layout.read_layer(30, 0).in_(layout.read_layer(30, 1))
        assert int(got.size) == check["n"]
        assert _bboxes(got) == check["bboxes"]


class TestDbuIsADecoy:
    """(S4.11) No rule value, no conversion, no dbu."""

    def test_the_twin_is_written_at_one_db_unit_per_micron(self, replays):
        assert int(Layout(replays["e17_dbu1"]).dbu) == 1

    def test_the_dbu_one_twin_selects_the_same_rows(self, replays):
        check, got = _select(replays, "e17_dbu1", 0)
        assert int(got.size) == check["n"] == 3
        assert _bboxes(got) == _case("base_relation")["checks"][0]["bboxes"]

    def test_the_log_prints_those_boxes_rescaled(self, replays):
        check, got = _select(replays, "e17_dbu1", 0)
        assert check["scale"] == 1000
        assert [[v * check["scale"] for v in b] for b in _bboxes(got)] == \
            [[0, 0, 4000000, 4000000],
             [300000000, 0, 304000000, 4000000],
             [700000000, 0, 704000000, 4000000]]


class TestTheCommand:
    """``Layer.in_``: what it returns, what it accepts, what it refuses."""

    def test_it_is_a_polygon_reference_over_its_receiver(self, replays):
        _, got = _select(replays, "base_relation", 0)
        assert got.lay_type == "polygon_ref"
        assert (got.layer, got.datatype) == (30, 0)
        assert got.index_ref.tolist() == sorted(got.index_ref.tolist())

    def test_the_columns_are_the_owners_own_objects(self, replays):
        layout = Layout(replays["base_relation"])
        subject = layout.read_layer(30, 0)
        arg = layout.read_layer(30, 1)
        got = subject.in_(arg)
        merged = subject.merged()          # the columns every command reads
        assert got.x is merged.x
        assert got.y is merged.y
        raw = subject.raw()                 # and a raw view names its own
        assert raw.in_(arg).x is raw.x

    @pytest.mark.parametrize("subject_ref", [False, True])
    @pytest.mark.parametrize("arg_ref", [False, True])
    def test_every_input_kind_combination_agrees(self, subject_ref, arg_ref,
                                                 replays):
        layout = Layout(replays["base_relation"])
        sub = layout.read_layer(30, 0).raw()
        arg = layout.read_layer(30, 1).raw()
        if subject_ref:
            sub = sub.select(np.arange(int(sub.size))).raw()
        if arg_ref:
            arg = arg.select(np.arange(int(arg.size))).raw()
        got = sub.in_(arg)
        assert got.lay_type == "polygon_ref"
        assert _bboxes(got) == _case("base_relation")["checks"][0]["bboxes"]

    def test_it_chains_onto_its_own_result(self, replays):
        layout = Layout(replays["base_relation"])
        sub = layout.read_layer(30, 0)
        arg = layout.read_layer(30, 1)
        once = sub.in_(arg)
        twice = once.in_(arg)
        assert twice.lay_type == "polygon_ref"
        assert _bboxes(twice) == _bboxes(once)

    @pytest.mark.parametrize("guard", ORACLE["guards"],
                             ids=[g["what"] for g in ORACLE["guards"]])
    def test_the_guard_raises(self, guard, replays):
        subject = Layout(replays["base_relation"]).read_layer(30, 0)
        with pytest.raises(EXCEPTIONS[guard["raises"]],
                           match=guard["match"]):
            subject.in_(3)

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('in')


@pytest.fixture(params=ce.CONTAINERS)
def edge_case(request, tmp_path):
    """The group 5 case in one container, with its five receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedges.receivers`.
    """
    return ce.receivers(EDGE_ORACLE,
                        ce.opened(EDGE_ORACLE, str(tmp_path), request.param))


@pytest.mark.parametrize("record", ce.answers(EDGE_ORACLE),
                         ids=lambda r: r["category"])
def test_the_edge_receiver_matches_the_reference(edge_case, record):
    assert ce.edges_of(ce.call(record, edge_case)) == record["edges"]


class TestTheEdgeIdentityIsOrdered:
    """An edge is not its own reversal, measured on the reference."""

    def test_a_reversed_edge_is_a_different_value(self, edge_case):
        se, ee = edge_case["se"], edge_case["ee"]
        assert se.in_(ee).size == 0
        assert ee.in_(se).size == 0

    def test_a_region_argument_is_refused(self, edge_case):
        with pytest.raises(TypeError):
            edge_case["ee"].in_(edge_case["r"])

    def test_the_two_halves_partition_the_merged_receiver(self, edge_case):
        ee, ie = edge_case["ee"], edge_case["ie"]
        assert ee.in_(ie).size + ee.not_in(ie).size == ee.in_(ee).size
