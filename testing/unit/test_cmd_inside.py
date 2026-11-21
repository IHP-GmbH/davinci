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
"""``inside`` -- one signature, and the containment relation underneath.

ONE SIGNATURE AND NO COUNTED FORM. A row is inside its container or it
is not, so there is no ``N`` to window and nothing branches on a
spelling. What has to be pinned instead is the SEMANTIC, and every
reading below was measured before it was written.

IT IS NOT THE DUAL OF ``covering`` WITH THE OPERANDS SWAPPED. Closed
containment ALLOWS a touch -- a row flush with the argument's outline,
or equal to it, is inside -- where ``covering`` excludes touch-only.
The two answer differently on the same pair, and this suite asserts
only the ``inside`` half of that; the other half is the sealed
sibling's.

THE ARGUMENT MERGES ON CONSUMPTION and the receiver does not. Two
abutting argument rows are ONE container, so a subject spanning the
join is selected though no single stored row holds it --
``TestTheArgumentMerges`` shows both halves, the stored rows failing
one at a time and the command answering yes. The merge taken is the
FLAT one.

THE GATE REPAIR IS TWO CLAUSES, AND EACH HAS A WITNESS THE OTHER
MISSES. The published algebra -- no vertex outside, no proper crossing
-- keeps three shapes the reference DROPS:

* a bar laid across the mouth of a U, whose every vertex is on the
  outline and whose edge midpoints are outside. The MIDPOINT clause
  takes it; the abutting clause cannot see it.
* a box filling a donut's hole, whose every edge lies ALONG the
  container's boundary, so every midpoint is on it. The ABUTTING
  clause takes it; the midpoint clause cannot see it.
* a diamond crossing the pinch of a self-touching ring at 45 degrees,
  which has no collinear overlap at all. The midpoint clause takes it;
  the abutting clause is vacuous there.

So neither clause alone is the repair, and ``& overlapping`` is not one
either -- the diamond inscribed in a box has every vertex ON the
outline and the reference KEEPS it.

WHAT IS NOT MEASURED, AND SAYS SO. The area guard on the abutting
clause has no oracle: a zero-area ring carries both windings at once,
so it abuts every edge it lies on, and davinci's reader DROPS such a
ring while decoding -- the witness cannot come from a file, and the
KLayout run that could have answered it died with the case.
``TestTheZeroAreaRow`` states the gap in its own docstring rather than
hiding it behind an expectation.

WHAT IS RECORDED, NOT ASSERTED AS AGREEMENT. Two families print their
counts. ``TestTheVoidControl`` re-runs the reference's self-comparison
the honest way -- two freshly opened files, equal geometry, never one
object -- because the measured control aliased its operands and cannot
adjudicate anything. ``TestTheChainedReceiver`` pins this build's
answer on a chain whose last two hops are a family-wide divergence: the
reference also merges a DERIVED layer when the next command consumes
it, which reaches every command whose result feeds another and is
therefore recorded here rather than decided here.

ONE ENGINE REPAIR CAME OUT OF THIS FILE. The first real run of it was
not a red assertion but a KILL -- 61 tests green, then the memory cap,
at ``TestAnEmptyOperand``'s row with no vertices. Such a row carries the
sentinel box ``bboxes_of`` documents, the box is inverted, and the
candidate tier read it as a negative cell span per axis whose product
is a colossal positive count. The relation kernel of the time (release
1.2.0's Python one, since removed) then dropped those rows before the tier and mapped the pair columns back; the
drop is exact, since an inverted box overlaps nothing.

AND THE ORACLE ITSELF IS COMMITTED. ``data/inside/klayout_0_30_9.json``
carries fourteen cases' vertex lists and the answer each was measured
against, every one citing the log line it came from. Each case is
rebuilt in the run's temporary directory from those lists -- no dataset
layout is read and no scratch directory is consulted -- and the rings
are the ones that re-encode BYTE FOR BYTE to the files the reference
was run over. One case, ``qi2c_bowtie``, was registered as possibly
lost in the reader and measured to survive bit-identical instead;
nothing else in the fixture is at risk of a decode difference.
"""

import json
import os

import numpy as np
import pytest

from davinci._hostforms import COORD_BOUND
from davinci.layout import Layout
import _cmdedges as ce

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "inside")

# The second argument of the chain case, which the fixture's single
# ``arg`` field cannot carry (log:154).
CHAIN_B = (22, 1)

# The twin of ``qi4_self``: the same bytes at a second path, so the
# self-comparison can be re-run on two objects that were never one.
TWIN = "qi4_self_twin"

# Three distinct, non-adjacent-duplicate vertices of EXACTLY zero area,
# lying ALONG a container's left edge. No file can deliver one to
# davinci -- the reader drops it while decoding -- so the abutting
# clause's area guard can only be asked in memory.
FLAT_ON_EDGE = [(0, 2), (0, 4), (0, 6)]


def _load_oracle():
    """The committed KLayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "source", "cases": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the runs
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(DATA, "klayout_0_30_9.json"),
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


def _ring(stem, tag):
    """One committed ring's vertex list, by the tag it was written under.

    Parameters
    ----------
    stem : str
        The case id.
    tag : str
        The generator's own name for that ring.

    Returns
    -------
    list of tuple
        Its vertices, first point not repeated.

    Notes
    -----
    THE IN-MEMORY WITNESSES REUSE THE MEASURED GEOMETRY rather than a
    retyped copy of it: a shape argued about in the record and a shape
    asserted here have to be the same shape, and the tag is what keeps
    them one.
    """
    rings = _case(stem)["rings"]
    return [tuple(p) for p in next(r for r in rings if r["tag"] == tag)["pts"]]


def _write(case, root, stem=None):
    """One case as a layout, in the container it was MEASURED in.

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
    """
    import _layoutgen
    import _oasisgen

    body = b"".join(_oasisgen.polygon(r["layer"], r["datatype"],
                                      [tuple(p) for p in r["pts"]], kind=4)
                    for r in case["rings"])
    head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    blob = _oasisgen.assemble(head + body, unit=case["dbu"])
    name = f"{stem or case['stem']}.{case['fmt']}"
    return _layoutgen.write(os.path.join(root, name), blob)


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
        Case stem to the path of its written layout, plus the twin.
    """
    root = str(tmp_path_factory.mktemp("inside_oracle"))
    out = {c["stem"]: _write(c, root) for c in ORACLE["cases"]}
    out[TWIN] = _write(_case("qi4_self"), root, stem=TWIN)
    return out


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


def _run(replays, stem):
    """One case's selection, from a freshly opened layout.

    Parameters
    ----------
    replays : dict
        From the ``replays`` fixture.
    stem : str
        The case.

    Returns
    -------
    davinci.layer.Layer
        The ``polygon_ref`` the command returns.
    """
    subject, argument = _layers(replays, stem)
    return subject.inside(argument)


def _bboxes(layer):
    """Every row's bbox, numerically sorted.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of list
        ``[x0, y0, x1, y1]`` per row, sorted -- NOTHING fixes the
        reader's row order and a positional compare would assert
        something untrue.
    """
    out = []
    for i in range(int(layer.size)):
        v = layer.vertices_of(i)
        out.append([int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())])
    return sorted(out)


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_carries_fourteen_cases(self):
        assert len(STEMS) == 14 and len(set(STEMS)) == 14

    def test_eleven_of_them_carry_an_asserted_answer(self):
        assert len(ANSWERED) == 11

    def test_every_case_cites_the_line_it_came_from(self):
        assert all(_case(s)["log"].startswith("log:") for s in ANSWERED)

    def test_every_unanswered_case_says_why(self):
        rest = [s for s in STEMS if s not in ANSWERED]
        assert rest and all(len(_case(s)["why"]) > 30 for s in rest)

    def test_every_case_carries_its_own_geometry(self):
        assert all(len(r["pts"]) >= 3 for c in ORACLE["cases"]
                   for r in c["rings"])

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_reads_the_rows_that_were_written(self, stem,
                                                         replays):
        layout = Layout(replays[stem])
        want = {}
        for ring in _case(stem)["rings"]:
            key = (ring["layer"], ring["datatype"])
            want[key] = want.get(key, 0) + 1
        for key, count in want.items():
            assert int(layout.read_layer(*key).size) == count

    @pytest.mark.parametrize("stem", ANSWERED)
    def test_it_selects_what_klayout_selected(self, stem, replays):
        case = _case(stem)
        got = _run(replays, stem)
        assert int(got.size) == case["n"]
        assert _bboxes(got) == case["bboxes"]


class TestTheGateRepair:
    """(2) The repaired gate, as the command answers it against the reference."""

    def test_the_bar_is_absent_from_the_measured_answer(self, replays):
        assert [4000, 8000, 12000, 12000] not in _bboxes(
            _run(replays, "qi2a_gate"))


class TestTheArgumentMerges:
    """(3) Two abutting argument rows are ONE container."""

    def test_the_two_argument_rows_abut_on_one_line(self):
        left = _ring("qi1_union", "T0.a0")
        right = _ring("qi1_union", "T0.a1")
        assert max(p[0] for p in left) == min(p[0] for p in right)

    def test_the_command_selects_the_span_anyway(self, replays):
        assert [2000, 5000, 18000, 15000] in _bboxes(
            _run(replays, "qi1_union"))

    def test_an_overlapping_pair_holds_its_subject_too(self, replays):
        assert [202000, 5000, 218000, 15000] in _bboxes(
            _run(replays, "qi1_union"))

    def test_the_disjoint_control_is_dropped(self, replays):
        assert [302000, 5000, 318000, 15000] not in _bboxes(
            _run(replays, "qi1_union"))


class TestTouchingIsAllowed:
    """(4) Closed containment: flush is in, a point contact is not."""

    def test_equal_boxes_are_inside(self, replays):
        assert [0, 0, 4000, 4000] in _bboxes(_run(replays, "relation"))

    def test_a_point_contact_is_not_inside(self, replays):
        assert [4000, 4000, 8000, 8000] not in _bboxes(
            _run(replays, "qi3_kiss"))

    def test_a_fully_shared_edge_with_the_subject_outside_is_not(self,
                                                                 replays):
        assert [304000, 0, 308000, 4000] not in _bboxes(
            _run(replays, "qi3_kiss"))

    def test_an_interior_kiss_at_a_reentrant_corner_is_inside(self, replays):
        assert [202000, 2000, 208000, 8000] in _bboxes(
            _run(replays, "qi3_kiss"))


class TestTheOutputCollapse:
    """(5) Byte-identical receiver rows collapse in the command's answer."""

    def test_the_subject_holds_seven_rows_over_four_tiles(self, replays):
        subject, _ = _layers(replays, "qi5_dupout")
        assert int(subject.size) == 7

    def test_the_command_answers_one_row_per_tile(self, replays):
        got = _run(replays, "qi5_dupout")
        assert int(got.size) == 4
        assert _bboxes(got) == _case("qi5_dupout")["bboxes"]


class TestAnEmptyOperand:
    """(6) Zero rows on either side.

    THE GENERATOR'S ``empty_layers`` IS NOT THE CLAIM. It names 22/0 for
    ``empty_subject`` while 22/0 carries that case's one live argument
    row, so which SIDE is empty is derivable from the rows and from
    nothing else. Each test below reads both operands and says which of
    them the reader found rows on, so a zero cannot be mistaken for a
    file that simply has nothing in it.
    """

    def test_an_empty_subject_selects_nothing(self, replays):
        subject, argument = _layers(replays, "empty_subject")
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_selects_nothing(self, replays):
        subject, argument = _layers(replays, "empty_arg")
        assert int(subject.size) == 1 and int(argument.size) == 0
        got = subject.inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_both_operands_empty_selects_nothing(self, replays):
        subject, argument = _layers(replays, "empty_both")
        assert int(subject.size) == 0 and int(argument.size) == 0
        got = subject.inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back: a reference, and what it may be asked."""

    @staticmethod
    def _pair(replays):
        """The relation case's subject and its selection.

        Parameters
        ----------
        replays : dict
            From the ``replays`` fixture.

        Returns
        -------
        tuple of davinci.layer.Layer
            The subject and the ``polygon_ref`` over it.
        """
        subject, argument = _layers(replays, "relation")
        return subject, subject.inside(argument)

    def test_the_result_is_a_polygon_reference(self, replays):
        _, got = self._pair(replays)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_subject(self, replays):
        subject, got = self._pair(replays)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject, got = self._pair(replays)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_vertices_of_slices_the_owners_stream(self, replays):
        subject, got = self._pair(replays)
        base = subject if subject.is_raw() else subject.merged()
        for i, row in enumerate(got.index_ref.tolist()):
            assert np.array_equal(got.vertices_of(i), base.vertices_of(row))

    def test_a_select_of_a_select_is_one_hop(self, replays):
        _, got = self._pair(replays)
        again = got.select(np.array([0, 1], dtype=np.int64))
        assert again.index_ref.tolist() == got.index_ref.tolist()[:2]

    def test_forget_drops_the_reference(self, replays):
        _, got = self._pair(replays)
        assert got.forget() is False
        with pytest.raises(RuntimeError):
            got.size

    def test_forget_on_the_array_holding_subject_is_a_no_op(self, replays):
        subject, _ = self._pair(replays)
        assert subject.forget() is None
        assert subject.valid is True

    def test_forgetting_the_reference_leaves_its_owner_alive(self, replays):
        subject, got = self._pair(replays)
        got.forget()
        assert int(subject.size) == 6


class TestAReferenceArgument:
    """(8) A ``polygon_ref`` on the argument side, materialised first.

    A reference's rows live in somebody else's array, so merging it in
    place would merge the OWNER. The copy is taken first and it carries
    the LAYOUT the rows came from -- which is not decoration: the merge
    consults the design before it touches geometry, and a copy that had
    dropped its layout could not have been merged at all.
    """

    @staticmethod
    def _rows_named(layer, box):
        """The reference over the rows whose bbox is ``box``.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The layer to select from.
        box : list of int
            ``[x0, y0, x1, y1]`` -- the VALUE, because nothing fixes the
            reader's row order.

        Returns
        -------
        davinci.layer.Layer
            A ``polygon_ref`` over the matching rows.
        """
        keep = []
        for i in range(int(layer.size)):
            v = layer.vertices_of(i)
            if [int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())] == box:
                keep.append(i)
        return layer.select(np.array(keep, dtype=np.int64))

    def test_a_full_reference_argument_answers_like_its_rows(self, replays):
        subject, argument = _layers(replays, "relation")
        whole = argument.select(np.arange(int(argument.size), dtype=np.int64))
        assert _bboxes(subject.inside(whole)) == _case("relation")["bboxes"]

    def test_a_subset_reference_narrows_the_answer(self, replays):
        subject, argument = _layers(replays, "qi1_union")
        half = self._rows_named(argument, [0, 0, 10000, 20000])
        assert int(half.size) == 1
        assert [2000, 5000, 18000, 15000] not in _bboxes(subject.inside(half))

    def test_a_reference_receiver_is_accepted_too(self, replays):
        subject, argument = _layers(replays, "relation")
        once = subject.inside(argument)
        assert _bboxes(once.inside(argument)) == _case("relation")["bboxes"]


class TestTheCoordinateBound:
    """(9) The legacy window's bound, and the native arithmetic past it."""

    def test_the_bound_is_two_to_the_twenty_nine(self):
        assert COORD_BOUND == 1 << 29

    def test_the_corner_case_reaches_the_bound_exactly(self):
        pts = [p for r in _case("mag_scaled_corner")["rings"] for p in r["pts"]]
        assert max(max(p) for p in pts) == COORD_BOUND

    def test_and_the_command_answers_there(self, replays):
        got = _run(replays, "mag_scaled_corner")
        assert int(got.size) == 1
        assert _bboxes(got) == _case("mag_scaled_corner")["bboxes"]

    def test_the_beyond_case_really_exceeds_the_bound(self):
        pts = [p for r in _case("mag_beyond")["rings"] for p in r["pts"]]
        assert max(max(p) for p in pts) > COORD_BOUND

    def test_past_the_bound_follows_the_compute_route(self, replays):
        from klayout import db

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


class TestTheZeroAreaRow:
    """(11) The area guard on the abutting clause -- NOT MEASURED.

    A ring of exact area zero carries both windings at once, so every
    edge it lies along is antiparallel to something and the abutting
    clause fires on it for being degenerate rather than for being
    outside. The guard suppresses that clause when the doubled area is
    zero. The clause-level pins of that CHOICE went with the predicate
    kernel they asked; what is left pins the witness itself.

    WHETHER THE REFERENCE KEEPS SUCH A ROW IS UNMEASURED, and cannot be
    measured from here: davinci's reader DROPS a zero-area ring while
    decoding, so no file can put one in front of the command, and the
    generated case that would have asked KLayout died in that reader
    before the one-time run. The guard shipped as the conservative half
    -- it changes none of the four witnesses that WERE measured -- and
    the gap is registered rather than papered over.
    """

    def test_the_ring_is_three_distinct_vertices(self):
        assert len(set(FLAT_ON_EDGE)) == 3


class TestTheVoidControl:
    """(14) The self-comparison, re-run the honest way. INFORMATION.

    The reference measured ``inside(self)`` at 1 of 8 and its equal-copy
    control at the same 1, but the self call ran FIRST on a shared
    layer, so operand aliasing explains both and neither can adjudicate
    anything. Here the two operands come from two separate files with
    identical bytes: never one object, no consumption possible.

    WHAT IS ASSERTED IS THIS BUILD'S ANSWER, not agreement with the
    reference. Seven of eight is what the design predicts -- every row
    is inside the union of all of them, and the one byte-identical pair
    collapses on the way out -- and it is pinned so a change to either
    half is loud.
    """

    def test_the_twin_is_byte_identical(self, replays):
        with open(replays["qi4_self"], "rb") as fh:
            first = fh.read()
        with open(replays[TWIN], "rb") as fh:
            assert fh.read() == first

    def test_the_two_layers_are_different_objects(self, replays):
        subject = Layout(replays["qi4_self"]).read_layer(30, 0).raw()
        argument = Layout(replays[TWIN]).read_layer(30, 0).raw()
        assert subject is not argument
        assert _bboxes(subject) == _bboxes(argument)

    def test_this_build_selects_seven_of_eight(self, replays):
        subject = Layout(replays["qi4_self"]).read_layer(30, 0).raw()
        argument = Layout(replays[TWIN]).read_layer(30, 0).raw()
        got = subject.inside(argument)
        print(f"unaliased self n={int(got.size)} of {int(subject.size)} "
              f"(the reference answered 1, {_case('qi4_self')['log']}, void)")
        assert int(subject.size) == 8 and int(got.size) == 7

    def test_the_duplicated_row_is_what_collapsed(self, replays):
        subject = Layout(replays["qi4_self"]).read_layer(30, 0).raw()
        argument = Layout(replays[TWIN]).read_layer(30, 0).raw()
        boxes = _bboxes(subject.inside(argument))
        assert boxes.count([300000, 0, 306000, 6000]) == 1


class TestTheChainedReceiver:
    """(15) A result fed to the next command, merged on the way.

    The reference answered 2, 1, 0 and 1 to the four hops below. The
    first two are containment questions about the rows AS DRAWN, and
    the last two are chains: the reference merges the DERIVED layer
    the next command consumes -- ``small`` inside ``big`` becomes one
    ring -- and so does this engine now that every command reads a
    layer through its merged polygons. All four agree.
    """

    @staticmethod
    def _three(replays):
        """The chain case's receiver and its two arguments.

        Parameters
        ----------
        replays : dict
            From the ``replays`` fixture.

        Returns
        -------
        tuple of davinci.layer.Layer
            ``X``, ``A`` and ``B``.
        """
        case = _case("chain")
        layout = Layout(replays["chain"])
        # THE ROWS AS DRAWN on every operand, as the reference measured
        # them; a derived layer is clean again, on both engines.
        return (layout.read_layer(*case["subject"]).raw(),
                layout.read_layer(*case["arg"]).raw(),
                layout.read_layer(*CHAIN_B).raw())

    def test_the_first_hop_agrees_with_the_reference(self, replays):
        x, a, _ = self._three(replays)
        assert _bboxes(x.inside(a)) == [[1000, 1000, 3000, 3000],
                                        [1000, 1000, 9000, 9000]]

    def test_the_direct_second_argument_agrees_too(self, replays):
        x, _, b = self._three(replays)
        assert _bboxes(x.inside(b)) == [[1000, 1000, 3000, 3000]]

    def test_the_chain_into_b_agrees_with_the_reference(self, replays):
        # THE DERIVED LAYER IS MERGED by the next command, as the
        # reference's is: `small` inside `big` becomes one ring, which
        # is not inside B. The reference answered 0 and so does this.
        x, a, b = self._three(replays)
        got = x.inside(a).inside(b)
        assert _bboxes(got) == []

    def test_the_chain_into_a_agrees_too(self, replays):
        x, a, _ = self._three(replays)
        got = x.inside(a).inside(a)
        assert int(got.size) == 1                    # the reference's 1

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('inside')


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


class TestTheEdgeContainment:
    """Closed containment, and the overlap with ``outside``."""

    def test_a_boundary_coincident_edge_is_inside(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert [40000, 0, 40000, 10000] in ce.edges_of(se.inside(r))

    def test_inside_and_outside_are_not_complements(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        both = ({tuple(e) for e in ce.edges_of(se.inside(r))}
                & {tuple(e) for e in ce.edges_of(se.outside(r))})
        assert len(both) == 3

    def test_not_inside_is_the_exact_complement(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert se.inside(r).size + se.not_inside(r).size == se.inside(se).size

    def test_an_edges_argument_is_a_union_test(self, edge_case):
        se, ee = edge_case["se"], edge_case["ee"]
        assert [360000, 10000, 370000, 10000] in ce.edges_of(se.inside(ee))

    def test_a_count_is_refused(self, edge_case):
        with pytest.raises(TypeError):
            edge_case["se"].inside(edge_case["r"], 1)
