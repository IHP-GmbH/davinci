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
"""``covering`` -- both signatures, and the relation underneath.

TWO SIGNATURES, ONE KERNEL. ``covering(L)`` and ``covering(L, N)`` are
the same select at ``n_min = 1`` and ``n_min = N``; the third arity that
KLayout also accepts, ``covering(L, N_min, N_max)``, is that window
closed at the top. Nothing branches on the spelling, and
``test_n_one_is_the_uncounted_form`` is where that is said.

THE NUMBERS ARE THE ORACLE'S, NOT A DERIVATION. Six readings would each
pass some plausible implementation and were expensive to measure, so
each has a test that FAILS under the alternative:

* ``coinc`` -- a COINCIDENT edge counts. Dropping the clause is wrong on
  29 of 630 pairs, and the identical-shape case rests on it ALONE, so
  ``test_it_keeps_coincident_edges_and_drops_touch_only`` moves by four
  rows without it. Touching only does NOT count, which is why this
  command is neither the dual of ``b.inside(a)`` nor anything derivable
  from ``not_interacting``.
* BOTH VERTEX DIRECTIONS. A row wholly inside another produces no edge
  intersection at all, so a one-directional test silently drops exactly
  the containment case the command exists for --
  ``test_a_row_wholly_inside_another_is_covered`` is the witness.
* THE ZERO-AREA GUARD is a semantic CHOICE, adjudicated against the
  oracle rather than derived: the published algebra keeps a degenerate
  intruder and the oracle returned nothing, so the guard is what
  reproduces it. ``TestAZeroAreaRow`` records it, because davinci's
  reader drops such a ring while decoding and KLayout's keeps it -- the
  one place the two readers disagree and the answer still agrees.
* TWO DEDUPLICATIONS, NEITHER OF THEM A MERGE. Byte-identical rows
  collapse on the INTRUDER side before counting and on the OUTPUT side
  after selecting. Nothing else collapses: two ABUTTING intruders still
  count as two and two OVERLAPPING subjects are both emitted.
  ``TestTheTwoDeduplications`` separates the two, and it took a second
  probe to do it -- subject-side dedup plus the identity rule would
  force a zero where a one was measured.
* THE COUNT WINDOW is ``cnt >= N``, not ``cnt == N`` and not ``N``
  ignored: ``covering(L, 2)`` selected TWO subjects where those readings
  predict one and three. Arity three is a CLOSED window.
* IDENTITY IS EXCLUDED BY ROW -- not by object and not by value. A
  second read of the same layer excludes the same pairs, while two
  geometrically identical rows in different arrays are ordinary
  partners.

AND THE ORACLE ITSELF IS COMMITTED. ``TestTheStoredOracle`` replays
every sealed KLayout 0.30.9 cell out of ``data/covering/``, each one
carrying the log line it came from. Those runs are one-time and their
reports live in a scratch directory; the fixture is what survives.

NO LAYOUT IS COMMITTED AND NONE IS READ FROM THE CORPUS. Every subject
is written into the run's temporary directory from the committed vertex
lists, in the container it was originally measured in -- the donut pair
exists precisely to ask whether the container matters, so collapsing
both onto one writer would throw the question away.

WHAT IS NOT ASSERTED. ``TestMagnitude`` PRINTS its two counts. Those
files are a known divergence: davinci answers per stored row and the
oracle returned zero on the whole file, matching neither a raw-row nor a
merged reading. What is asserted there is that no ``OverflowError``
escapes and that the ``2**29`` bound ACCEPTS its own edge.
"""

import json
import os

import numpy as np
import pytest

from davinci._hostforms import COORD_BOUND
from davinci._port_p3_cmds import count_bounds
from davinci.layer import Layer
from davinci.layout import Layout

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "covering")

# Three distinct, non-adjacent-duplicate vertices with an area of EXACTLY
# zero. No file can deliver one to davinci -- the reader drops it while
# decoding -- and KLayout's reader keeps it, so the oracle answered this
# shape and davinci can only be asked in memory.
FLAT_RING = [(2, 2), (2, 4), (2, 6)]

# The rows the un-counted form selected on the relation file, as
# positions rather than boxes.
RELATION_ROWS = [0, 1, 2, 3, 9, 11, 12]

# The committed guards name their species by name, because JSON has no
# way to carry a class.
EXCEPTIONS = {"TypeError": TypeError, "ValueError": ValueError,
              "OverflowError": OverflowError}


def _load_oracle():
    """The committed KLayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "cases": [...], "guards": [...]}``.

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
REPLAYS = [(c["stem"], i) for c in ORACLE["cases"]
           for i, k in enumerate(c["checks"]) if k["asserted"]]
REPLAY_IDS = [f"{stem}:{i}" for stem, i in REPLAYS]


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


def _write(case, root):
    """One case as a layout, in the container it was MEASURED in.

    Parameters
    ----------
    case : dict
        A committed case record.
    root : str
        The run's temporary directory.

    Returns
    -------
    str
        The path written.
    """
    import _gdsgen
    import _layoutgen
    import _oasisgen

    rings = [(r["layer"], r["datatype"], [tuple(p) for p in r["pts"]])
             for r in case["rings"]]
    if case["fmt"] == "gds":
        body = b"".join(_gdsgen.boundary(*r) for r in rings)
        blob = _gdsgen.library(_gdsgen.structure(case["top"], body),
                               user_per_db=1.0 / case["dbu"],
                               metres_per_db=1e-6 / case["dbu"])
    else:
        body = b"".join(_oasisgen.polygon(*r, kind=4) for r in rings)
        head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
                + _oasisgen.record(_oasisgen.XYABSOLUTE))
        blob = _oasisgen.assemble(head + body, unit=case["dbu"])
    return _layoutgen.write(
        os.path.join(root, f"{case['stem']}.{case['fmt']}"), blob)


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
    root = str(tmp_path_factory.mktemp("cov_oracle"))
    return {c["stem"]: _write(c, root) for c in ORACLE["cases"]}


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
        rows.

    Notes
    -----
    A SECOND READ CANNOT SPELL THE COPY. Reading a live layer again
    RAISES (``src/core/hierarchy/layer_reader.cpp:230``, pinned by
    ``test_layout.py::test_reading_twice_REFUSES``): two handles onto
    one buffer is the shape of a use-after-free, so the engine hands
    out only the first. The full reference is the spelling the measured
    contract names -- a layer and a reference into it name the same
    rows and exclude them (:meth:`davinci.layer.Layer._row_identity`)
    -- and it asks exactly what KLayout's copy cell asked: whether a
    DIFFERENT OBJECT over the same rows changes the answer.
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
    return check, subject.covering(arg, *check["counts"])


def _box(x0, y0, x1, y1):
    """One box as a CW-outer ring.

    Parameters
    ----------
    x0, y0, x1, y1 : int
        Lower-left and upper-right corner.

    Returns
    -------
    list of tuple
        The ring, first point not repeated. CW-outer is the winding the
        whole relation algebra depends on: the material lies to the
        RIGHT of an edge, which is what makes two collinear same-way
        edges share area and two antiparallel ones merely abut.
    """
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _made(rings):
    """A polygon layer built from vertex lists, owning its arrays.

    Parameters
    ----------
    rings : list of list of tuple
        One vertex list per row.

    Returns
    -------
    davinci.layer.Layer
        A ``polygon`` layer with NO layout behind it, so two of them
        never share a row identity.
    """
    pts = [p for ring in rings for p in ring]
    x = np.array([p[0] for p in pts], dtype=np.int32)
    y = np.array([p[1] for p in pts], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.uint32)
    return Layer.from_vertices(1, 0, x, y, sizes)


class TestTheRelation:
    """(1) The predicate itself, on thirteen isolated configurations."""

    def test_it_keeps_coincident_edges_and_drops_touch_only(self, replays):
        check, got = _select(replays, "cov_var1_relation", 0)
        assert int(got.size) == check["n"] == 7
        assert _bboxes(got) == check["bboxes"]

    def test_a_row_wholly_inside_another_is_covered(self, replays):
        _, got = _select(replays, "cov_var1_relation", 0)
        assert [100000, 0, 104000, 4000] in _bboxes(got)

    def test_the_dbu_twin_answers_identically(self, replays):
        check, got = _select(replays, "cov_var1_relation_dbu1", 0)
        assert _bboxes(got) == check["bboxes"]

    def test_it_is_a_polygon_reference_over_its_receiver(self, replays):
        _, got = _select(replays, "cov_var1_relation", 0)
        assert got.lay_type == "polygon_ref"
        assert (got.layer, got.datatype) == (21, 0)
        assert got.index_ref.tolist() == RELATION_ROWS


class TestTheDonut:
    """(2) Holes, the cut line, and whether the container matters."""

    def test_the_oasis_donut_covers_only_its_material(self, replays):
        check, got = _select(replays, "cov_var1_donut", 0)
        assert int(got.size) == check["n"] == 2
        assert _bboxes(got) == check["bboxes"]

    def test_the_gds_donut_answers_identically(self, replays):
        check, got = _select(replays, "cov_var1_donut_gds", 0)
        assert _bboxes(got) == check["bboxes"]
        assert check["bboxes"] == _case("cov_var1_donut")["checks"][0][
            "bboxes"]


class TestTheCountWindow:
    """(3) What ``N`` spells, measured across four subjects."""

    def test_the_uncounted_form(self, replays):
        check, got = _select(replays, "cov_var2_window", 0)
        assert _bboxes(got) == check["bboxes"]

    def test_n_one_is_the_uncounted_form(self, replays):
        _, plain = _select(replays, "cov_var2_window", 0)
        check, one = _select(replays, "cov_var2_window", 1)
        assert one.index_ref.tolist() == plain.index_ref.tolist()
        assert int(one.size) == check["n"] == 3

    def test_it_is_at_least_n_and_not_exactly_n(self, replays):
        check, got = _select(replays, "cov_var2_window", 2)
        assert int(got.size) == check["n"] == 2
        assert _bboxes(got) == check["bboxes"]

    def test_the_window_moves_with_n(self, replays):
        check, got = _select(replays, "cov_var2_window", 3)
        assert int(got.size) == check["n"] == 1
        assert _bboxes(got) == check["bboxes"]

    def test_arity_three_is_a_closed_window(self, replays):
        check, got = _select(replays, "cov_var2_window", 4)
        assert int(got.size) == check["n"] == 1
        assert _bboxes(got) == check["bboxes"]


class TestIdentity:
    """(4) A row is never its own partner, and the key is the ROW."""

    def test_a_row_is_never_its_own_partner(self, replays):
        check, got = _select(replays, "cov_var2_identity", 0)
        assert int(got.size) == check["n"] == 3
        assert _bboxes(got) == check["bboxes"]

    def test_the_exclusion_survives_a_count(self, replays):
        check, got = _select(replays, "cov_var2_identity", 1)
        assert int(got.size) == check["n"] == 2
        assert _bboxes(got) == check["bboxes"]

    def test_the_default_holds_on_the_self_form(self, replays):
        _, plain = _select(replays, "cov_var2_identity", 0)
        _, one = _select(replays, "cov_var2_identity", 2)
        assert one.index_ref.tolist() == plain.index_ref.tolist()

    def test_a_second_read_cannot_spell_the_copy(self, replays):
        """WHY the copy is a reference and not a re-read.

        The oracle's copy cell asks whether a DIFFERENT OBJECT over the
        same stored rows changes the answer. davinci will not hand out
        a second handle onto one buffer -- that is the shape of a
        use-after-free -- so the second object has to be a reference.
        Pinned here so the spelling above cannot quietly regress.
        """
        layout = Layout(replays["cov_var2_identity"])
        layout.read_layer(22, 0)
        with pytest.raises(RuntimeError, match="already been read"):
            layout.read_layer(22, 0)

    def test_it_is_not_object_keyed(self, replays):
        _, self_form = _select(replays, "cov_var2_identity", 0)
        check, copy_form = _select(replays, "cov_var2_identity", 3)
        assert copy_form.index_ref.tolist() == self_form.index_ref.tolist()
        assert _bboxes(copy_form) == check["bboxes"]

    def test_the_copy_agrees_under_a_count_too(self, replays):
        check, got = _select(replays, "cov_var2_identity", 4)
        assert _bboxes(got) == check["bboxes"]


class TestTheIntruderDedup:
    """(5) Ten incidences of one shape are ONE partner."""

    def test_both_subjects_cover_something(self, replays):
        check, got = _select(replays, "cov_var2_dedup", 0)
        assert _bboxes(got) == check["bboxes"]

    def test_one_comb_is_one_partner_not_ten_incidences(self, replays):
        check, got = _select(replays, "cov_var2_dedup", 1)
        assert int(got.size) == check["n"] == 1
        assert _bboxes(got) == check["bboxes"]

    def test_three_partners_empties_it(self, replays):
        check, got = _select(replays, "cov_var2_dedup", 2)
        assert int(got.size) == check["n"] == 0

    def test_and_it_stays_empty_above_that(self, replays):
        check, got = _select(replays, "cov_var2_dedup", 3)
        assert int(got.size) == check["n"] == 0


class TestTheTwoDeduplications:
    """(6) The corner where both collapses are visible at once.

    Two byte-identical rows on one layer. ``covering(L)`` gives ONE row
    because the OUTPUT collapses after selecting -- both twins passed --
    and ``covering(L, 2)`` gives NONE because the INTRUDER side collapses
    before counting, leaving each twin with a single partner. Neither is
    a merge: an abutting intruder pair still counts as two and two
    overlapping subjects are both emitted, which the relation and window
    cases above assert on other files.
    """

    def test_the_twins_are_two_stored_rows(self, replays):
        raw = _case("cov_var2_dup")["raw"][0]
        layer = Layout(replays["cov_var2_dup"]).read_layer(*raw["pair"])
        assert int(layer.size) == raw["n"] == 2
        assert _bboxes(layer) == raw["bboxes"]

    def test_the_output_collapse_emits_one(self, replays):
        check, got = _select(replays, "cov_var2_dup", 0)
        assert int(got.size) == check["n"] == 1
        assert _bboxes(got) == check["bboxes"]

    def test_the_intruder_collapse_makes_the_count_one(self, replays):
        check, got = _select(replays, "cov_var2_dup", 1)
        assert int(got.size) == check["n"] == 0

    def test_the_collapse_survives_a_second_read(self, replays):
        check, got = _select(replays, "cov_var2_dup", 2)
        assert int(got.size) == check["n"] == 0


class TestAnEmptyOperand:
    """(7) Emptiness answers zero and never raises."""

    def test_an_empty_argument_layer(self, replays):
        check, got = _select(replays, "cov_var1_empty", 0)
        assert int(got.size) == check["n"] == 0
        assert got.is_ref

    def test_an_empty_argument_under_a_count(self, replays):
        check, got = _select(replays, "cov_var2_empty", 0)
        assert int(got.size) == check["n"] == 0

    def test_both_operands_empty(self, replays):
        check, got = _select(replays, "cov_var2_empty", 1)
        assert int(got.size) == check["n"] == 0

    def test_the_uncounted_form_of_the_same_emptiness(self, replays):
        check, got = _select(replays, "cov_var2_empty", 2)
        assert int(got.size) == check["n"] == 0


class TestMagnitude:
    """(8) The bound's own edge, and a divergence recorded not asserted.

    KLayout returned zero on both of these files. That answer matches
    NEITHER a raw-row reading nor a merged one -- a later probe measured
    the same suppression pattern for huge extents at the origin and for
    tiny ones at a ``2**29`` offset, so neither magnitude is the trigger
    and strict nesting is. davinci answers per stored row, which is what
    every other case here asserts, so the counts are PRINTED and the
    divergence is argued in the unit's own record rather than settled by
    editing an expectation.
    """

    def test_the_scaled_file_reaches_the_bound_and_does_not_overflow(
            self, replays):
        check, got = _select(replays, "cov_var1_scaled", 0)
        boxes = _bboxes(got)
        print(f"scaled n={int(got.size)} boxes={boxes} "
              f"(KLayout answered {check['klayout_n']})")
        assert max(b[3] for b in boxes) == COORD_BOUND == 1 << 29
        assert boxes == check["bboxes"]

    def test_the_translated_file_does_not_overflow_either(self, replays):
        check, got = _select(replays, "cov_var1_translated", 0)
        boxes = _bboxes(got)
        print(f"translated n={int(got.size)} boxes={boxes} "
              f"(KLayout answered {check['klayout_n']})")
        assert boxes == check["bboxes"]


class TestTheCountGuards:
    """(9) The count arguments the command refuses, and the default."""

    @staticmethod
    def _pair(replays):
        """The relation file's two layers.

        Parameters
        ----------
        replays : dict
            From the ``replays`` fixture.

        Returns
        -------
        tuple of davinci.layer.Layer
            Subject and intruder.
        """
        layout = Layout(replays["cov_var1_relation"])
        return layout.read_layer(21, 0).raw(), layout.read_layer(55, 0).raw()

    @pytest.mark.parametrize("guard", ORACLE["guards"],
                             ids=[str(g["counts"]) for g in ORACLE["guards"]])
    def test_the_guard_raises(self, guard, replays):
        subject, arg = self._pair(replays)
        with pytest.raises(EXCEPTIONS[guard["exc"]], match=guard["match"]):
            subject.covering(arg, *guard["counts"])

    def test_the_default_is_the_counted_form_at_one(self, replays):
        subject, arg = self._pair(replays)
        plain = subject.covering(arg).index_ref.tolist()
        assert plain == subject.covering(arg, 1).index_ref.tolist()
        assert plain == RELATION_ROWS


class TestAZeroAreaRow:
    """A ring of exact area zero, which only memory can deliver.

    davinci's reader DROPS such a ring while decoding -- measured in both
    containers -- and KLayout's KEEPS it, so the oracle was able to ask
    the question on a file and davinci cannot be. What the oracle
    answered is that a subject covering three degenerate intruders
    selects NOTHING, and the guard in the predicate is what reproduces
    it: the published algebra keeps all three, because a coincident edge
    fires on two of them and a strictly-interior point on the third.
    That makes the guard a semantic choice adjudicated against a
    measurement. A constructed layer cannot reach the command (it has no
    layout), so what is left here is the ring itself and that refusal.
    """

    def test_the_ring_is_three_distinct_vertices(self):
        assert len(set(FLAT_RING)) == 3

    def test_the_command_cannot_be_reached_from_a_constructed_layer(self):
        made = _made([_box(0, 0, 10, 10)])
        with pytest.raises(NotImplementedError):
            made.covering(_made([_box(2, 2, 8, 8)]))


class TestRequireCoordBound:
    """R8b: the window every relation product is proven inside."""

    def test_the_bound_is_two_to_the_twenty_nine(self):
        assert COORD_BOUND == 1 << 29


class TestTheCounting:
    """The count arguments, read before any geometry (``_port_p3_cmds.count_bounds``;
    an open upper bound is the largest int64)."""

    OPEN = (1 << 63) - 1

    def test_as_count_passes_an_integer(self):
        assert count_bounds((3,), "covering")[0] == 3

    def test_as_count_refuses_zero_and_below(self):
        with pytest.raises(ValueError, match="positive, non-zero"):
            count_bounds((0,), "covering")
        with pytest.raises(ValueError, match="positive, non-zero"):
            count_bounds((-2,), "covering")

    def test_as_count_refuses_a_float_and_a_bool(self):
        with pytest.raises(TypeError, match="plain integer"):
            count_bounds((1.5,), "covering")
        with pytest.raises(TypeError, match="plain integer"):
            count_bounds((True,), "covering")

    def test_count_bounds_default_to_one_and_open(self):
        assert count_bounds((), "covering") == (1, self.OPEN)

    def test_count_bounds_read_one_argument_as_a_floor(self):
        assert count_bounds((2,), "covering") == (2, self.OPEN)

    def test_count_bounds_read_two_as_a_closed_window(self):
        assert count_bounds((2, 3), "covering") == (2, 3)

    def test_count_bounds_refuse_three(self):
        with pytest.raises(TypeError, match="at most two counts"):
            count_bounds((1, 2, 3), "covering")


class TestTheCommandSurface:
    """What ``Layer.covering`` adds on top of the kernel."""

    def test_it_returns_a_reference_over_the_receiver(self, replays):
        _, got = _select(replays, "cov_var2_window", 0)
        assert got.lay_type == "polygon_ref"
        assert got.size == len(got.index_ref)

    def test_it_keeps_the_receivers_layer_numbers(self, replays):
        _, got = _select(replays, "cov_var2_window", 0)
        assert (got.layer, got.datatype) == (22, 0)

    def test_a_reference_may_be_either_operand(self, replays):
        layout = Layout(replays["cov_var1_relation"])
        subject = layout.read_layer(21, 0).raw()
        arg = layout.read_layer(55, 0).raw()
        both = subject.covering(arg).raw().covering(arg)
        assert both.lay_type == "polygon_ref"
        assert set(both.index_ref.tolist()) <= set(RELATION_ROWS)

    def test_it_refuses_a_layer_that_is_not_polygons(self, replays):
        subject = Layout(replays["cov_var1_relation"]).read_layer(21, 0).raw()
        with pytest.raises(TypeError, match="polygon layer"):
            subject.covering(3)

    def test_the_columns_are_the_owners_own_objects(self, replays):
        layout = Layout(replays["cov_var1_relation"])
        subject = layout.read_layer(21, 0)
        arg = layout.read_layer(55, 0)
        got = subject.covering(arg)
        merged = subject.merged()          # the columns every command reads
        assert got.x is merged.x
        assert got.y is merged.y
        raw = subject.raw()                 # and a raw view names its own
        assert raw.covering(arg).x is raw.x


class TestTheStoredOracle:
    """Every sealed KLayout 0.30.9 cell, replayed from committed data.

    Each check is the geometry a one-time reference run measured and the
    row set that run produced, read out of the stored logs. The runs are
    not repeatable within this campaign and their reports live outside
    any repository, so this fixture is the only durable form the
    measurement has. A disagreement here is a change in what ``covering``
    MEANS, not a flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000

    def test_it_covers_all_nine_groups(self):
        groups = {c["group"] for c in ORACLE["cases"]}
        assert groups == {"relation", "donut", "window", "identity",
                          "dedup", "dup", "empty", "magnitude"}
        assert ORACLE["guards"]

    def test_every_check_cites_the_line_it_came_from(self):
        for case in ORACLE["cases"]:
            assert all(k["source"] for k in case["checks"])

    def test_every_case_carries_its_own_geometry(self):
        assert all(c["rings"] or c["empty"] for c in ORACLE["cases"])
        assert all(p for r in ORACLE["cases"][0]["rings"] for p in r["pts"])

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

# ----------------------------------------------------- the EDGE receiver


class TestTheEdgeReceiverIsRefused:
    """The reference has no such command on an Edges collection.

    ``edges.covering(region)`` answers *"Requires input of the same kind"*
    and ``edges.covering(edges)`` *"Requires a polygon layer"* -- this is
    an AREA relation and an edge has none. No deck in this workspace,
    ported or original, calls it on an edge receiver; the variant came
    from the campaign matrix doubling every relation into a polygon row
    and an edge row.
    """

    def test_an_edge_receiver_raises(self, tmp_path):
        import _cmdedges as ce

        oracle = ce.load("inside")
        layers = ce.receivers(oracle, ce.opened(oracle, str(tmp_path)))
        with pytest.raises(TypeError):
            layers["se"].covering(layers["r"])
        with pytest.raises(TypeError):
            layers["se"].covering(layers["ee"])


class TestTheOverlapVeto:
    """The reference's second clause, installed by ruling 2026-09-06.

    A subject is covering only when the covered count fits the window
    AND no intruder OVERLAPS it without being covered. The suite above
    predates the clause -- none of its fixtures put an overlapping
    uncovered intruder beside a covered one -- which is how the gap
    survived; these rows are that fixture, each case measured on
    KLayout 0.30.12 in process.
    """

    @staticmethod
    def _pair(tmp_path, name, twos):
        """One 2x2 um subject against the given intruders."""
        import klayout.db as kdb

        import davinci

        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        r1, r2 = kdb.Region(), kdb.Region()
        box = kdb.Box(0, 0, 2000, 2000)
        top.shapes(layout.layer(1, 0)).insert(box)
        r1.insert(box)
        for two in twos:                             # loop-ok: fixtures
            top.shapes(layout.layer(2, 0)).insert(two)
            r2.insert(two)
        path = str(tmp_path / f"{name}.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        return (opened.read_layer(1, 0), opened.read_layer(2, 0),
                r1, r2)

    def test_an_overlapping_uncovered_intruder_vetoes(self, tmp_path):
        """Covered box beside a straddler: deselected, both engines."""
        import klayout.db as kdb

        a, b, r1, r2 = self._pair(tmp_path, "veto", [
            kdb.Box(200, 200, 700, 700),
            kdb.Box(1500, 500, 3000, 1500)])
        assert a.covering(b).size == r1.covering(r2).count() == 0
        assert a.not_covering(b).size == r1.not_covering(r2).count() == 1

    def test_touching_does_not_veto(self, tmp_path):
        """A flush straddler shares no area: the subject stays."""
        import klayout.db as kdb

        a, b, r1, r2 = self._pair(tmp_path, "touch", [
            kdb.Box(200, 200, 700, 700),
            kdb.Box(2000, 0, 3000, 1000)])
        assert a.covering(b).size == r1.covering(r2).count() == 1

    def test_a_far_shape_does_not_veto(self, tmp_path):
        import klayout.db as kdb

        a, b, r1, r2 = self._pair(tmp_path, "far", [
            kdb.Box(200, 200, 700, 700),
            kdb.Box(50000, 0, 51000, 1000)])
        assert a.covering(b).size == r1.covering(r2).count() == 1

    def test_the_veto_reaches_the_counted_form(self, tmp_path):
        """Two covered fit (2); the straddler still kills it."""
        import klayout.db as kdb

        covered = [kdb.Box(200, 200, 700, 700),
                   kdb.Box(900, 200, 1400, 700)]
        a, b, r1, r2 = self._pair(tmp_path, "cnt", covered)
        assert a.covering(b, 2).size == r1.covering(r2, 2).count() == 1
        a2, b2, r12, r22 = self._pair(tmp_path, "cntv", covered + [
            kdb.Box(1500, 500, 3000, 1500)])
        assert a2.covering(b2, 2).size \
            == r12.covering(r22, 2).count() == 0

    def test_the_complement_carries_the_veto(self, tmp_path):
        """not_covering keeps the vetoed subject -- the plain inverse."""
        import klayout.db as kdb

        a, b, r1, r2 = self._pair(tmp_path, "cmpl", [
            kdb.Box(200, 200, 700, 700),
            kdb.Box(1500, 500, 3000, 1500)])
        got = a.not_covering(b)
        dup = r1.dup()
        dup.select_not_covering(r2)
        assert got.size == dup.count() == 1
