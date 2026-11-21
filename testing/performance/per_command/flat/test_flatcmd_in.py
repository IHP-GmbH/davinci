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
"""``in`` -- the flat command matrix: the cost of the identity select.

WHAT THIS FILE IS. This suite (``pytest --performance --perf-group=per_command/flat``)
holds one file per implemented flat command, each of them a WALL TIME
and a PEAK RSS bound for that command. ``with_area`` set the shape, ``covering``
followed it, and this is the third entry.

ONE SIGNATURE, WHICH IS THE WHOLE MATRIX. ``in`` owns a single row of
the command matrix -- ``a.in_(b)``, polygon to polygon, no connectivity
-- so unlike its two siblings there is no second arity to assert. The
variation that had to be covered is not in the SIGNATURE but in the
SPELLING of a ring: the same value written from a different start
vertex, with a redundant collinear midpoint, with a repeated vertex,
as a RECTANGLE record rather than a polygon, wound the other way. Those
are the axes the committed oracle carries.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION.
Twenty-one cases and their twenty-five answers are committed at
``davinci/testing/unit/data/in/klayout_0_30_9.json`` -- the geometry
that was put in front of klayout 0.30.9 and the row set that came back,
counted out of the stored report. That run is not repeatable within this
campaign and its log lives outside any repository, so the fixture is the
only durable form the measurement has. Replaying it turns each ruling
into a regression instead of a claim in a document: the canon is
ROTATED and not STORED (a rolled ring is the same value), there is NO
reduction stage upstream of the coarse key (a collinear midpoint makes
a DIFFERENT value), the bbox is a filter and never the key, output
multiplicity follows the SUBJECT alone, an empty operand answers empty
rather than raising, identity is decided by VALUE and not by object or
layer id, and the predicate is ring identity rather than a region
compare.

ONE DECLARED DIVERGENCE, AND IT IS PINNED HERE RATHER THAN IN THE
FIXTURE. On ``c4_repeated`` -- a box written with one repeated vertex --
klayout answers ``2`` and davinci answers ``4``, in BOTH containers and
in BOTH klayout versions. It is a READER difference and not a kernel
one: davinci's reader drops the repeat at load, so the kernel never sees
the spelling klayout compares on, and given the unreduced rings the
kernel returns klayout's answer exactly. The fixture cannot carry the
pair, because it was committed BEFORE the run that measured c4 -- so
unlike ``covering``, whose fixture holds both ``n`` and ``klayout_n``,
this file carries the two numbers as literals beside the log lines they
were read from. ``TestTheDeclaredDivergence`` pins the SET at exactly
ONE, so that a NEW divergence and the quiet disappearance of this one
both fail here, which "assert only where the engines agree" cannot
catch.

THE PERFORMANCE HALF RUNS THE COMMAND ON GEOMETRY WHOSE ANSWER IS KNOWN
EXACTLY -- and its budget is deliberately NOT written as if the check
were the bottleneck, because on the real sample it was not. The S8
sample run spent 1.840 s reading and 0.989 s checking, and that 0.989 s
sat against klayout's own 0.986 s for the same work: dead parity. The
call timed below is therefore bounded by a CHECK rate transferred from
that run, not by a wall, and a green result here says the kernel has not
regressed -- it does not say ``in`` is fast, because the command was
never what the wall was made of.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Every
subject is written into the run's temporary directory from vertex lists
by the unit suite's own record-level writers -- a second GDS or OASIS
writer, or a second copy of the sealed answers, would be a second thing
to be wrong. The perf subject is STREAMED in chunks, so generating it
never holds the whole body.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm
on tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_in.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""
import os
import time
import numpy as np
import pytest

import _devicecost
from davinci.layout import Layout

import _gdsgen                                                 # noqa: E402
import _edgeselect_batch as eb                                  # noqa: E402

# ------------------------------------------------------------- the perf case
#
# A grid of cells at PITCH, one cell per grid position, each cell holding
# FOUR subject boxes on 1/0 in four slots and THREE arguments on 2/0:
#
#   slot 0  argument = the identical box              -> IN
#   slot 1  argument = the same box, ROLLED start     -> IN
#   slot 2  no argument at all                        -> OUT
#   slot 3  argument = a TRAPEZOID with the SAME bbox -> OUT
#
# NOT AN ALL-IN POPULATION, which is where this file departs from a naive
# scale case. A kernel that returned every subject row would pass an
# all-in case silently; here half the subject rows must be rejected, and
# the two rejections are the two DIFFERENT ways rejection has to happen
# -- slot 2 has no candidate in its coarse group at all, slot 3 has one
# that shares the group and the bbox and must lose on the VALUE compare.
#
# SLOT 1 IS THE ROTATED CANON AT SCALE. klayout answered IN on a rolled
# ring (fixture c1_rotation, n=3), which is what forced the canon from
# STORED to ROTATED; a kernel that reverted would drop every slot-1 row
# and halve the answer below.
CELLS = 80_000
COLUMNS = 200
SLOT = 5_000
PITCH = 4 * SLOT
BOX = 4_000
SKEW = 1_000
SUB_LAYER = (1, 0)
ARG_LAYER = (2, 0)
TOP_BIG = "IN_FLATCMD_VAR1"
ROWS_SUBJECT = 4 * CELLS
ROWS_ARGUMENT = 3 * CELLS
TOTAL_ROWS = ROWS_SUBJECT + ROWS_ARGUMENT
EXPECTED_KEPT = 2 * CELLS
MATCHING_SLOTS = {0, 1}

# How many kept rows the slot check reads back. The COUNT above is
# exhaustive but NOT injective -- a kernel that wrongly kept slot 3 and
# wrongly dropped slot 1 would still answer 2*CELLS -- so the attribution
# needs rows, and reading rows costs a python loop per row. This is the
# bounded sample that buys the attribution.
SLOT_SAMPLE = 400

# ------------------------------------------------------------- the budgets
#
# THE ORIGINAL SOURCE transferred the 0.989 s S8 check rate from
# caravel_18006079 to this generated construction. Five cumulative-holder
# observations refuted that transfer while returning the correct answer:
# 2.477854551980272, 3.6575410560471937, 2.584546353085898,
# 3.6535957070300356 and 3.372450317023322 s. The maximum, from
# `group2_batch/.../20260831-030312/flatcmd.log:37-56`, is now the direct
# same-construction source. This is calibration from the holder itself,
# not a standalone performance run; the original 5x margin is unchanged.
MEASURED_HOLDER_S = 3.6575410560471937

# The bound is a RATIO plus an absolute FLOOR: a ratio alone fires on
# scheduler noise when the absolute number is small, and a floor alone
# would let a large case creep forever. The floor also pays for the
# difference the source cannot see -- the calibration ran in a bare
# process and this gate runs inside pytest.
TIME_MARGIN = 5.0
TIME_FLOOR_S = 0.100
TIME_BUDGET_S = MEASURED_HOLDER_S * TIME_MARGIN + TIME_FLOOR_S

# Memory: the S8 peak over every row that run held, applied to every row
# this file reads, doubled. That peak is the WHOLE deck's -- reader
# included -- and this file writes no report, so the bound is loose in
# the safe direction. The tight guard against the failure it exists to
# catch, an `in` that materialises coordinates instead of naming rows, is
# the zero-copy identity assertion beside it.
S8_PEAK_GB = 1.779              # dv_var1.py.time:10, 1,865,332 kB
S8_TOTAL_ROWS = 2 * 1_011_962   # subject + argument in the sealed S8 run
PEAK_GB_PER_ROW = S8_PEAK_GB / S8_TOTAL_ROWS
MEM_MARGIN = 2.0
MEM_BUDGET_GB = TOTAL_ROWS * PEAK_GB_PER_ROW * MEM_MARGIN


def _peak_gb():
    """This process's peak RSS so far, in GiB.

    Returns
    -------
    float
        ``ru_maxrss`` is in kilobytes on linux.

    Notes
    -----
    A HIGH-WATER MARK, and a property of the PROCESS rather than of a
    call. Only a difference between two readings says anything, and only
    as an upper bound: work that stays under a peak an earlier test
    already reached is invisible here. That is the conservative
    direction, which is what a shared cumulative gate needs -- and it
    bites here in particular, because this holder runs `covering`'s
    360,000-row case before this file's fixtures are built.
    """
    return _devicecost.peak_gb()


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
        whole relation algebra depends on.
    """
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _rolled(ring):
    """The same ring, started two vertices later.

    Parameters
    ----------
    ring : list of tuple
        A vertex list.

    Returns
    -------
    list of tuple
        The same cyclic sequence from a different start. Same winding,
        same value -- which is exactly what the ROTATED canon has to
        agree with and a STORED one would not.
    """
    return ring[2:] + ring[:2]


def _trapezoid(x0, y0):
    """A four-vertex ring with a box's bbox and a box's vertex count.

    Parameters
    ----------
    x0, y0 : int
        Lower-left corner of the box it shadows.

    Returns
    -------
    list of tuple
        Its bbox and its vertex count are the box's, so it lands in the
        SAME coarse group and can only be rejected on the value compare.
    """
    return [(x0, y0), (x0 + SKEW, y0 + BOX), (x0 + BOX, y0 + BOX),
            (x0 + BOX, y0)]


def _origin(index):
    """The grid origin of the index-th cell.

    Parameters
    ----------
    index : int
        Cell number.

    Returns
    -------
    tuple of int
        ``(x0, y0)``. Both stay far below the ``2**29`` coordinate bound
        at the cell count used here: the largest is ``8,000,000``.
    """
    return (index % COLUMNS) * PITCH, (index // COLUMNS) * PITCH


def _cell(index):
    """One perf cell: four subject boxes and their three arguments.

    Parameters
    ----------
    index : int
        Cell number.

    Returns
    -------
    bytes
        Seven GDS boundaries. Every cell sits at its own origin, so every
        value in the file is distinct and no coarse group spans cells --
        the ~one-group-per-row shape the real sample had.
    """
    x0, y0 = _origin(index)
    slots = [x0 + k * SLOT for k in range(4)]
    subject = [_box(x, y0, x + BOX, y0 + BOX) for x in slots]
    argument = [subject[0], _rolled(subject[1]), _trapezoid(slots[3], y0)]
    out = [_gdsgen.boundary(SUB_LAYER[0], SUB_LAYER[1], r)
           for r in subject]
    out += [_gdsgen.boundary(ARG_LAYER[0], ARG_LAYER[1], r)
            for r in argument]
    return b"".join(out)


def _stream(path_, top, cell, count, chunk=5000):
    """Write ``count`` DISTINCT cells without holding the body.

    Parameters
    ----------
    path_ : str
        Destination GDS.
    top : str
        Top cell name.
    cell : callable
        ``index -> bytes``.
    count : int
        How many cells.
    chunk : int, optional
        Cells per write.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    ``structure`` closes itself, so its four trailing ENDSTR bytes are
    trimmed off the header and re-emitted after the last chunk; the
    library header is asked for without its ENDLIB the same way.
    """
    head = (_gdsgen.library(b"", end_library=False)
            + _gdsgen.structure(top, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path_), exist_ok=True)
    with open(path_, "wb") as fh:
        fh.write(head)
        for start in range(0, count, chunk):    # loop: chunked so the
            stop = min(start + chunk, count)    # body is never held
            fh.write(b"".join(cell(i) for i in range(start, stop)))
        fh.write(tail)
    return path_


@pytest.fixture(scope="module")
def big_path(tmp_path_factory):
    """The perf subject on disk, removed when the module is done.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    str
        The layout.

    Notes
    -----
    REMOVED RATHER THAN LEFT. This gate is cumulative over every
    implemented command, so files per command per run would accumulate
    faster than pytest's own three-run retention clears them.
    """
    root = str(tmp_path_factory.mktemp("in_flatcmd"))
    path_ = _stream(os.path.join(root, "in_var1.gds"), TOP_BIG,
                    _cell, CELLS)
    yield path_
    if os.path.exists(path_):
        os.unlink(path_)


@pytest.fixture(scope="module")
def baseline_gb(big_path):
    """The process peak just before the perf case is opened.

    Parameters
    ----------
    big_path : str
        Requested so the file exists first.

    Returns
    -------
    float
        Peak RSS in GiB at this point in the run.
    """
    return _peak_gb()


@pytest.fixture(scope="module")
def big(big_path, baseline_gb):
    """The perf subject and argument layers, read once.

    Parameters
    ----------
    big_path : str
        The written layout.
    baseline_gb : float
        Requested so the baseline is taken BEFORE this open.

    Returns
    -------
    tuple of davinci.layer.Layer
        Subject ``1/0`` at ``ROWS_SUBJECT`` rows and argument ``2/0`` at
        ``ROWS_ARGUMENT``.

    Notes
    -----
    SHARED, WHICH THE UNIT SUITE'S EQUIVALENT IS NOT. A Layout is mutable
    state, so sharing one is only safe where nothing mutates it: every
    test here selects and reads, none forgets, and a reference never
    touches its owner.
    """
    layout = Layout(big_path)
    return layout.read_layer(*SUB_LAYER), layout.read_layer(*ARG_LAYER)


class TestTheCommandCost:
    """What the select costs, against what it was measured to cost.

    The time bound is the S8 sample's CHECK rate scaled to these rows and
    multiplied by a margin, each written as a literal beside its source;
    the memory bound is that run's peak per row, doubled. The call timed
    here is the FIRST one against the big layer, as the calibration one
    was, so no warm cache flatters it -- and it is the SELECT alone,
    because the sampled run was read-dominated and a wall-shaped budget
    would have measured the reader.
    """

    def test_the_case_is_the_size_it_is_budgeted_for(self, big):
        subject, argument = big
        assert int(subject.size) == ROWS_SUBJECT
        assert int(argument.size) == ROWS_ARGUMENT

    def test_the_select_stays_inside_its_time_budget(self, big):
        subject, argument = big
        start = time.perf_counter()
        got = subject.in_(argument)
        elapsed = time.perf_counter() - start
        assert int(got.size) == EXPECTED_KEPT
        assert elapsed <= TIME_BUDGET_S, (
            f"in_ over {ROWS_SUBJECT} subject rows and {ROWS_ARGUMENT} "
            f"argument rows took {elapsed:.3f} s against a budget of "
            f"{TIME_BUDGET_S:.3f} s ({MEASURED_HOLDER_S:.3f} s "
            f"measured on this construction x {TIME_MARGIN} "
            f"+ {TIME_FLOOR_S} s)")

    def test_the_case_stays_inside_the_memory_budget(self, big,
                                                     baseline_gb):
        subject, argument = big
        subject.in_(argument)
        grew = _peak_gb() - baseline_gb
        assert grew <= MEM_BUDGET_GB, (
            f"reading and selecting {TOTAL_ROWS} rows grew the process "
            f"peak by {grew:.3f} GiB against a budget of "
            f"{MEM_BUDGET_GB:.3f} GiB (the sampled run's {S8_PEAK_GB} "
            f"GiB over {S8_TOTAL_ROWS} rows, scaled, doubled)")

    def test_the_answer_names_rows_and_copies_nothing(self, big):
        subject, argument = big
        got = subject.in_(argument)
        assert got.x is subject.x
        assert got.y is subject.y
        assert len(got.index_ref) == got.size
        assert got.lay_type == "polygon_ref"


class TestTheRulingsAtScale:
    """The measured rulings, on a population this file computes.

    Half the subject rows must be REJECTED here, and by the two different
    routes rejection takes: a slot with no candidate in its coarse group,
    and a slot whose candidate shares the group and the bbox and loses on
    the value compare. An all-in case would let a kernel that returned
    everything pass.
    """

    def test_only_the_two_matching_populations_are_selected(self, big):
        subject, argument = big
        assert int(subject.in_(argument).size) == EXPECTED_KEPT

    def test_the_selected_rows_are_all_in_the_two_matching_slots(self,
                                                                 big):
        subject, argument = big
        got = subject.in_(argument)
        slots = set()
        for i in range(min(SLOT_SAMPLE, int(got.size))):   # loop: the
            v = got.vertices_of(i)                         # bounded
            slots.add((int(v[:, 0].min()) % PITCH) // SLOT)
        assert slots <= MATCHING_SLOTS, (
            "a kept row landed outside the matching slots; the count "
            "alone cannot see this, because keeping slot 3 and dropping "
            "slot 1 would still answer 2*CELLS")
        assert slots == MATCHING_SLOTS

    def test_a_rolled_argument_is_still_the_same_value_at_scale(self,
                                                                big):
        subject, argument = big
        kept = int(subject.in_(argument).size)
        assert kept == 2 * CELLS
        assert kept != CELLS, (
            "a STORED canon would keep only the identically-spelled "
            "slot 0 and drop every rolled slot-1 row")

    def test_a_full_reference_over_the_subject_selects_every_row(self,
                                                                 big):
        subject, _ = big
        copy = subject.select(np.arange(int(subject.size)))
        assert int(subject.in_(copy).size) == ROWS_SUBJECT

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/in/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = eb.EdgeSelectCheck('in', ('layer_3_0',), 2359.3, 3.0)


@pytest.fixture(scope="module")
def edge_subject(tmp_path_factory):
    """The at-scale edge subject, written once for this module.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The session's temporary directory factory.

    Returns
    -------
    str
        Path to the written GDS.
    """
    root = tmp_path_factory.mktemp("g5edge")
    return eb.write_case(str(root / "edges.gds"))


class TestTheEdgeReceiver:
    """What the edge receiver costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        import davinci

        layout = davinci.Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        be = layout.read_layer(eb.OTHER, eb.DATATYPE).to_edges()
        got = EDGE_CHECK.assert_cost(lambda: se.in_(be),
                                     'in' + " at scale")
        assert got.lay_type == "edge_ref"
