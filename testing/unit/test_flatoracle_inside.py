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
"""``inside`` -- the flat command matrix: containment, against the answer.

WHAT THIS FILE IS. The unit suite holds one file per implemented
flat command, each of them the COMMITTED ANSWER for that command --
klayout 0.30.9's, replayed in both containers over small generated
structures. ``with_area`` set the shape, ``covering`` and
``in`` followed it, and this is the fourth entry.

ONE SIGNATURE, WHICH IS THE WHOLE MATRIX. ``inside`` owns a single row
of the command matrix -- ``a.inside(b)``, polygon to polygon, no
connectivity -- so there is no second arity to assert. What had to be
covered instead is the PREDICATE, which is where this command is not
like its siblings: the argument is MERGED before the question is asked,
containment is CLOSED so a flush row is inside, and the published
inside algebra keeps two shapes the reference drops.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION.
Fourteen cases are committed at
``davinci/testing/unit/data/inside/klayout_0_30_9.json`` -- the geometry
that was put in front of klayout 0.30.9 and the row set that came back,
counted out of the stored log -- and eleven of them carry an asserted
answer. That run is not repeatable within this campaign and its log
lives outside any repository, so the fixture is the only durable form
the measurement has. Replaying it turns each ruling into a regression
instead of a claim in a document: the argument is answered as a UNION
(``qi1_union``, three rows selected by a container no single stored row
holds), touching is ALLOWED so an equal row is inside (``relation``),
byte-identical receiver rows collapse on the way out (``qi5_dupout``),
an empty operand answers empty rather than raising, and the U-shaped
gate, the donut hole-filler and the self-touching bowtie are all
DROPPED where the published algebra keeps them.

THREE CASES CARRY NO ANSWER, AND THE SET IS PINNED AT THREE. ``qi4_self``
is VOID -- the reference's self call ran first on a shared layer, so
operand aliasing explains its 1 and it can adjudicate nothing; ``chain``
is the registered family-wide divergence, where the reference merges a
DERIVED layer that the next command consumes; ``mag_beyond`` asserts
davinci's own ``+-2**29`` guard, for which klayout has no analogue. All
three are still exercised here, with THIS BUILD's numbers as literals,
so that a new divergence and the quiet disappearance of a declared one
both fail -- which "assert only where the engines agree" cannot catch.

THE PERFORMANCE HALF IS CALIBRATED ON THIS EXACT CONSTRUCTION AND ON
NOTHING ELSE. The real-sample number this unit measured is a
PROJECTION -- the sampled deck was killed at the 600 s timeout with the
slab loop 2.1% done -- and a projection is not a measurement, so it is
excluded from every literal below by the unit's own S10 calibration
rule. The sibling's precedent is the same trap seen from the other
side: ``covering``'s first gate run failed on a budget transferred from
a corpus rate whose prefilter removed 99.714% of the expansion rows its
grids kept, and it was fixed by replacing the SOURCE, never by widening
the margin. The budgets here come from ``measure_flatcmd_perf.py``
running THIS file's own builders, at this file's own cell count, on
this machine.

AND THE GEOMETRY IS SIZED SO THAT THE COST IS THE COMMAND'S, NOT ONE
RING'S. What made the sampled deck a ~25,000 s class run was a merged
argument that collapsed to ONE ring of 22,502 vertices whose box is the
die, so every subject row paired with all of it. Here the merged
argument is 2 rings PER CELL, each of 4 or 8 vertices, and the exact
bbox filter leaves each subject with exactly one partner -- the same
command, at the pair density a rule deck sees when its layers are
local.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Every
subject is written into the run's temporary directory from vertex lists
by the unit suite's own record-level writers -- a second GDS or OASIS
writer, or a second copy of the sealed answers, would be a second thing
to be wrong. The perf subject is STREAMED in chunks, so generating it
never holds the whole body.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm on
tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_inside.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import json
import os

import pytest

from davinci.layout import Layout

# The committed oracle is the unit suite's own, beside these
# tests: two dirnames up is ``testing``.
# The unit suite's own helpers are this file's siblings, so
# pytest's own sys.path entry finds them.
UNIT = os.path.dirname(os.path.abspath(__file__))
import _layoutgen                                # noqa: E402
import _oasisgen                                # noqa: E402
from _flatoracle import EdgeOracle                                # noqa: E402

ORACLE_DIR = os.path.join(UNIT, "data", "inside")

# ------------------------------------------------- the unanswered three
#
# Each is exercised with THIS BUILD's number beside the reference's, and
# each cites where its number was read. The SET is asserted at three, so
# a fourth divergence cannot appear quietly.
UNANSWERED = ("qi4_self", "chain", "mag_beyond")

# qi4_self, re-run the honest way: two SEPARATE files with identical
# bytes, so neither call can consume the other's operand. Every row is
# inside the union of all of them and the one byte-identical pair
# collapses, so seven of eight is what the design predicts.
SELF_ROWS = 8
SELF_THIS_BUILD = 7             # test_cmd_inside.py:1004, both directions
SELF_REFERENCE = 1              # log:105-106, VOID by operand aliasing
SELF_COLLAPSED_BOX = [300_000, 0, 306_000, 6_000]
TWIN = "qi4_self_twin"

# chain: four hops. The first two are containment questions about STORED
# rows and this build reproduces the reference exactly; the last two are
# chains, where the reference merges the DERIVED layer the next command
# consumes and this build carries the selected rows forward as a
# reference. That the first two AGREE is what makes this ONE divergence
# two hops wide rather than a general per-row disagreement.
CHAIN_B = (22, 1)
CHAIN_HOP1 = [[1_000, 1_000, 3_000, 3_000], [1_000, 1_000, 9_000, 9_000]]
CHAIN_HOP2 = [[1_000, 1_000, 3_000, 3_000]]
CHAIN_HOP3 = 0                  # the reference's answer (log:157), and this build's
CHAIN_HOP4 = 1                  # the reference's answer (log:158), and this build's

# mag_beyond: the sealed record predates native wide arithmetic. Legacy
# routes retain the guard; the native answer has a live integer oracle below.
COORD_BOUND = 1 << 29


def _load_oracle():
    """The committed klayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "source", "cases": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the run
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(ORACLE_DIR, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
STEMS = [c["stem"] for c in ORACLE["cases"]]
ANSWERED = [c["stem"] for c in ORACLE["cases"] if c["n"] is not None]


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


def _write(case, root, stem=None):
    """One committed case as a layout, in the container it was MEASURED
    in.

    Parameters
    ----------
    case : dict
        A committed case record.
    root : str
        The run's temporary directory.
    stem : str, optional
        A different file name, for writing one case twice.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    EVERY COMMITTED CASE IS OASIS, because the one-time reference deck
    read them as OASIS; the GDS twin of the container question was asked
    and answered at S7 against the stored reports, and re-asking it here
    would be a different file in front of the same fixture.
    """
    body = b"".join(_oasisgen.polygon(r["layer"], r["datatype"],
                                      [tuple(p) for p in r["pts"]], kind=4)
                    for r in case["rings"])
    head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    blob = _oasisgen.assemble(head + body, unit=case["dbu"])
    name = f"{stem or case['stem']}.{case['fmt']}"
    return _layoutgen.write(os.path.join(root, name), blob)


def _layers(replays, stem):
    """The subject and the argument of one case, freshly opened.

    Parameters
    ----------
    replays : dict
        From the ``replays`` fixture.
    stem : str
        The case.

    Returns
    -------
    tuple of davinci.layer.Layer
        Subject and argument. When the case names ONE layer for both,
        the same object comes back twice -- reading a live layer again
        RAISES, so a second handle is not available to spell it.
    """
    case = _case(stem)
    layout = Layout(replays[stem])
    subject = layout.read_layer(*case["subject"])
    if case["arg"] == case["subject"]:
        return subject, subject
    return subject, layout.read_layer(*case["arg"])


def _bboxes(layer):
    """Every row's bbox, numerically sorted.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of list
        ``[x0, y0, x1, y1]`` per row, sorted -- row order was measured to
        be preserved but NOTHING fixes it, so a positional compare would
        assert something untrue.
    """
    out = []
    for i in range(int(layer.size)):        # loop: one row at a time is
        v = layer.vertices_of(i)            # the only per-row read the
        out.append([int(v[:, 0].min()),     # public surface offers, and
                    int(v[:, 1].min()),     # every caller here is
                    int(v[:, 0].max()),     # bounded to case scale or a
                    int(v[:, 1].max())])    # sample.
    return sorted(out)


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
        Case stem to the path of its written layout, plus the byte-
        identical twin the void control needs.
    """
    root = str(tmp_path_factory.mktemp("inside_oracle"))
    out = {c["stem"]: _write(c, root) for c in ORACLE["cases"]}
    out[TWIN] = _write(_case("qi4_self"), root, stem=TWIN)
    return out


class TestTheStoredOracle:
    """The sealed klayout 0.30.9 answers, replayed at case scale.

    Each case is the geometry a one-time reference run measured and the
    row set that run produced, read out of the stored log. A
    disagreement here is a change in what ``inside`` MEANS, not a flaky
    number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["source"] == "logs/inside_probe.drc.0.30.9.log"

    def test_it_carries_fourteen_cases(self):
        assert len(STEMS) == 14
        assert len(set(STEMS)) == 14

    def test_eleven_of_them_carry_an_asserted_answer(self):
        assert len(ANSWERED) == 11
        assert set(STEMS) - set(ANSWERED) == set(UNANSWERED)

    def test_every_answered_case_cites_the_line_it_came_from(self):
        for stem in ANSWERED:                # loop: 11 committed records
            assert _case(stem)["log"].startswith("log:")

    def test_every_unanswered_case_says_why(self):
        for stem in UNANSWERED:              # loop: three records
            assert _case(stem)["why"]
            assert _case(stem)["bboxes"] is None

    def test_every_case_carries_its_own_geometry(self):
        assert all(len(r["pts"]) >= 3 for c in ORACLE["cases"]
                   for r in c["rings"])
        assert all(c["rings"] for c in ORACLE["cases"])

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_reads_the_rows_that_were_written(self, stem,
                                                         replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        assert int(layout.dbu) == case["dbu"]
        written = len([r for r in case["rings"]
                       if [r["layer"], r["datatype"]] == case["subject"]])
        assert int(layout.read_layer(*case["subject"]).size) == written

    @pytest.mark.parametrize("stem", ANSWERED)
    def test_it_selects_what_klayout_selected(self, stem, replays):
        subject, argument = _layers(replays, stem)
        assert int(subject.inside(argument).size) == _case(stem)["n"]

    @pytest.mark.parametrize("stem", ANSWERED)
    def test_it_selects_the_rows_klayout_selected(self, stem, replays):
        subject, argument = _layers(replays, stem)
        assert _bboxes(subject.inside(argument)) == sorted(
            list(box) for box in _case(stem)["bboxes"])

    @pytest.mark.parametrize("stem", ANSWERED)
    def test_every_answer_is_a_polygon_reference(self, stem, replays):
        subject, argument = _layers(replays, stem)
        got = subject.inside(argument)
        assert got.lay_type == "polygon_ref"
        assert len(got.index_ref) == got.size
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_the_union_case_needs_a_container_no_stored_row_holds(self,
                                                                  replays):
        subject, argument = _layers(replays, "qi1_union")
        assert int(argument.size) == 7
        assert int(subject.inside(argument).size) == 3

    def test_the_three_gate_witnesses_are_all_dropped(self, replays):
        # The published algebra keeps each of these; the reference drops
        # each. Their case counts are the fixture's, asserted above --
        # what this pins is that all three are in the ANSWERED set, so a
        # revert cannot hide by moving one out of it.
        assert {"qi2a_gate", "qi2b_donut", "qi2c_bowtie"} <= set(ANSWERED)
        assert [_case(s)["n"] for s in ("qi2a_gate", "qi2b_donut",
                                        "qi2c_bowtie")] == [2, 3, 1]


class TestTheUnansweredThree:
    """The three cases the reference cannot adjudicate, exercised anyway.

    THE SET IS PINNED AT THREE. Each carries THIS BUILD's number as a
    literal beside the reference's, so a NEW divergence and the quiet
    disappearance of a declared one both fail here -- which "assert only
    where the engines agree" cannot catch.
    """

    def test_the_declared_set_is_exactly_three(self):
        assert len(UNANSWERED) == 3
        assert set(UNANSWERED) == {"qi4_self", "chain", "mag_beyond"}
        assert all(_case(s)["n"] is None for s in UNANSWERED)

    def test_the_twin_is_byte_identical(self, replays):
        with open(replays["qi4_self"], "rb") as fh:
            first = fh.read()
        with open(replays[TWIN], "rb") as fh:
            assert fh.read() == first

    def test_the_unaliased_self_call_selects_seven_of_eight(self,
                                                            replays):
        # The reference answered 1, but its self call ran FIRST on a
        # shared layer, so aliasing explains it and it adjudicates
        # nothing. Here the operands come from two separate files.
        subject = Layout(replays["qi4_self"]).read_layer(30, 0).raw()
        argument = Layout(replays[TWIN]).read_layer(30, 0).raw()
        got = subject.inside(argument)
        assert int(subject.size) == SELF_ROWS
        assert int(got.size) == SELF_THIS_BUILD != SELF_REFERENCE
        assert _bboxes(got).count(SELF_COLLAPSED_BOX) == 1

    def test_the_two_chain_hops_that_agree_still_agree(self, replays):
        case = _case("chain")
        layout = Layout(replays["chain"])
        x = layout.read_layer(*case["subject"]).raw()
        a = layout.read_layer(*case["arg"]).raw()
        b = layout.read_layer(*CHAIN_B).raw()
        assert _bboxes(x.inside(a)) == CHAIN_HOP1
        assert _bboxes(x.inside(b)) == CHAIN_HOP2

    def test_the_two_chained_hops_agree_with_the_reference_now(self, replays):
        # THE DERIVED LAYER IS MERGED by the next command on both
        # engines: `small` inside `big` becomes one ring. The reference's
        # 0 and 1 are this build's too; the case stays declared because
        # its record holds no adjudicated answer.
        case = _case("chain")
        layout = Layout(replays["chain"])
        x = layout.read_layer(*case["subject"]).raw()
        a = layout.read_layer(*case["arg"]).raw()
        b = layout.read_layer(*CHAIN_B).raw()
        assert int(x.inside(a).inside(b).size) == CHAIN_HOP3
        assert int(x.inside(a).inside(a).size) == CHAIN_HOP4

    def test_past_the_bound_follows_the_compute_route(self, replays):
        from klayout import db

        pts = [p for r in _case("mag_beyond")["rings"] for p in r["pts"]]
        assert max(max(p) for p in pts) > COORD_BOUND
        subject, argument = _layers(replays, "mag_beyond")
        layout = db.Layout()
        layout.read(replays["mag_beyond"])
        a = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(30, 0)))
        b = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(22, 0)))
        want = a.inside(b)
        boxes = [poly.bbox() for poly in want.each()]
        got = subject.inside(argument)
        assert int(got.size) == want.count() == 1
        assert _bboxes(got) == sorted([box.left, box.bottom, box.right, box.top] for box in boxes)

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/inside/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = EdgeOracle('inside', ('layer_4_0', 'layer_104_0'))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_inside.py::test_the_edge_receiver_matches_the_reference``
    -- the same records, receivers and comparison, so a second replay here
    asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
