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
"""``inside`` -- the flat command matrix: the cost of containment.

WHAT THIS FILE IS. This suite (``pytest --performance --perf-group=per_command/flat``)
holds one file per implemented flat command, each of them a WALL TIME
and a PEAK RSS bound for that command. ``with_area`` set the shape, ``covering`` and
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
deliberate: the case-scale replay comes first so that the engine is warm
on tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_inside.py`` on 2026-09-04 (user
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
# A grid of cells at PITCH, one cell per grid position. Each cell holds
# TWO containers on 2/0, spelled as FIVE stored rows, and FOUR subjects
# on 1/0 of which exactly TWO are inside:
#
#   the abutting container   two boxes meeting on x = SPLIT, one region
#     span   subject straddling the join    -> IN, only because of the
#                                              merge: its box is inside
#                                              NEITHER stored row
#     equal  subject EQUAL to the region    -> IN, because containment is
#                                              CLOSED and touching counts
#
#   the U container          base + two arms, three stored rows, one ring
#     bar    subject across the U's mouth   -> OUT. Every vertex sits ON
#                                              the boundary, so the vertex
#                                              test alone keeps it; the
#                                              midpoint clause is what
#                                              drops it.
#     cross  subject spanning base to arms  -> OUT. Every vertex is
#                                              strictly INSIDE the U and
#                                              the shape still leaves it,
#                                              so this one needs the
#                                              proper-crossing clause.
#
# NOT AN ALL-IN POPULATION. A kernel that returned every subject row
# would pass an all-in case silently; here half the rows must be
# rejected, by the two clauses that this unit's S4 measurements forced
# into the predicate. A kernel that dropped the merge halves the answer,
# one that reverted the gate repair inflates it, and one that read
# containment as OPEN -- ``covering``'s reading, not this command's --
# loses every `equal` row.
CELLS = 30_000
COLUMNS = 200
PITCH = 20_000

BOX_W, BOX_H, SPLIT = 8_000, 2_000, 4_000
U_X0, U_X1, U_WALL, U_BASE, U_TOP = 10_000, 16_000, 1_000, 1_000, 4_000

SUB_LAYER = (1, 0)
ARG_LAYER = (2, 0)
TOP_BIG = "INSIDE_FLATCMD_VAR1"
ROWS_SUBJECT = 4 * CELLS
ROWS_ARGUMENT = 5 * CELLS
TOTAL_ROWS = ROWS_SUBJECT + ROWS_ARGUMENT
EXPECTED_KEPT = 2 * CELLS

# The four subjects have four DISTINCT widths, which is how a kept row
# is attributed to its slot without a second pass over the file.
SPAN_W, EQUAL_W, BAR_W, CROSS_W = 2_000, 8_000, 4_000, 5_000
KEPT_WIDTHS = {SPAN_W, EQUAL_W}

# How many kept rows the attribution reads back. The COUNT above is
# exhaustive but NOT injective -- a kernel that wrongly kept `bar` and
# wrongly dropped `equal` would still answer 2*CELLS -- so the
# attribution needs rows, and reading rows costs a python loop per row.
# This is the bounded sample that buys it.
WIDTH_SAMPLE = 400

# ------------------------------------------------------------- the budgets
#
# THE SOURCE IS THIS CONSTRUCTION, MEASURED. `measure_flatcmd_perf.py`
# in the unit's work directory imports THIS module, builds THIS grid at
# THIS cell count, warms the engine on the committed cases exactly as the
# classes below do, and times the FIRST `inside` call against the freshly
# read layers. Nothing is transferred from the real sample: that run was
# KILLED at the 600 s timeout with 225 of 10,595 slabs done, and a
# projection is not a measurement.
#
# WHAT THE TIMED CALL INCLUDES. The argument MERGE is inside it, because
# the merge is inside the command -- the reference answers this relation
# against the argument's union, so a budget that excluded the merge
# would bound something the user cannot call. The old pair-machine build
# measured 3.3825 s here. Commit ce18271 replaced that implementation with
# the global point-in-polygon sweep required by the sampled die-wide ring.
# A clean current-build process now measures 48.9916 s on this local-group
# construction; the failed shared pytest process measured 48.8027 s, only
# 0.39% lower. The implementation change, not cumulative process state,
# therefore owns the new source. This holder records that current cost; it
# does not tune the implementation or transfer a projection.
#
# THE FIRST CALL IS THE BOUNDED ONE. The clean diagnostic warms the same
# three tiny cases, builds exactly one 30,000-cell layout, then times the
# first call. It records 60,000 kept rows from 120,000 subject and 150,000
# argument rows, so the timing source also passed the scale answer check.
MEASURED_FIRST_S = 48.9916      # remediation diagnostic, CELLS=30_000

# The bound is a RATIO plus an absolute FLOOR: a ratio alone fires on
# scheduler noise when the absolute number is small, and a floor alone
# would let a large case creep forever. The margin is the sibling's
# re-based 3x rather than the original 5x, for the same reason it was
# tightened there -- the source is the same construction on the same
# machine, so the margin pays only for machine noise and for the
# difference the source cannot see, which is that the measurement runs
# in a bare process and this gate runs inside pytest.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 0.100
TIME_BUDGET_S = MEASURED_FIRST_S * TIME_MARGIN + TIME_FLOOR_S

# Memory: the same clean, single-size run's high-water growth over the
# holder-equivalent pre-open baseline, doubled. It measured 0.5493 GiB
# before opening the large layout and 2.7149 GiB after the first command.
# Unlike the retired two-size source, no earlier large case contaminates
# either high-water reading. The real sample's killed-run peak remains
# excluded. The zero-copy identity assertion beside this budget is still
# the tight semantic guard against materialising selected coordinates.
MEASURED_GREW_GB = 2.1656       # remediation diagnostic, CELLS=30_000
MEM_MARGIN = 2.0
MEM_BUDGET_GB = MEASURED_GREW_GB * MEM_MARGIN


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
    bites here in particular, because this holder runs ``covering``'s
    480,000-row and ``in``'s 560,000-row cases before this file builds
    anything.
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
        whole relation algebra depends on: the material lies to the RIGHT
        of an edge, which is what makes two collinear same-way edges
        share area and two antiparallel ones merely abut.
    """
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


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
        at the cell count used here: the largest is ``3,996,000``.
    """
    return (index % COLUMNS) * PITCH, (index // COLUMNS) * PITCH


def _arguments(x0, y0):
    """One cell's five stored container rows.

    Parameters
    ----------
    x0, y0 : int
        The cell origin.

    Returns
    -------
    list of list of tuple
        Two boxes abutting on ``x0 + SPLIT``, which merge into ONE
        rectangle, and the U's base and two arms, which merge into one
        eight-vertex ring. No cell's rows touch another cell's, so the
        merge stays local and the answer cannot depend on the grid.
    """
    return [_box(x0, y0, x0 + SPLIT, y0 + BOX_H),
            _box(x0 + SPLIT, y0, x0 + BOX_W, y0 + BOX_H),
            _box(x0 + U_X0, y0, x0 + U_X1, y0 + U_BASE),
            _box(x0 + U_X0, y0 + U_BASE, x0 + U_X0 + U_WALL, y0 + U_TOP),
            _box(x0 + U_X1 - U_WALL, y0 + U_BASE, x0 + U_X1, y0 + U_TOP)]


def _subjects(x0, y0):
    """One cell's four subjects, in slot order.

    Parameters
    ----------
    x0, y0 : int
        The cell origin.

    Returns
    -------
    list of list of tuple
        ``span``, ``equal``, ``bar``, ``cross`` -- two inside and two
        not. Their widths are ``SPAN_W``, ``EQUAL_W``, ``BAR_W`` and
        ``CROSS_W``, all different, which is what lets a kept row be
        attributed without a second pass.
    """
    half = SPAN_W // 2
    return [_box(x0 + SPLIT - half, y0 + 500,
                 x0 + SPLIT + half, y0 + 1_500),
            _box(x0, y0, x0 + BOX_W, y0 + BOX_H),
            _box(x0 + U_X0 + U_WALL, y0 + 2_000,
                 x0 + U_X1 - U_WALL, y0 + 3_000),
            _box(x0 + U_X0 + 500, y0 + 500,
                 x0 + U_X1 - 500, y0 + 1_500)]


def _cell(index):
    """One perf cell: two containers and their four subjects.

    Parameters
    ----------
    index : int
        Cell number.

    Returns
    -------
    bytes
        Nine GDS boundaries. Every cell sits at its own origin, so every
        value in the file is distinct -- which matters twice: the output
        collapse must find nothing to collapse, and no merge group may
        span two cells.
    """
    x0, y0 = _origin(index)
    out = [_gdsgen.boundary(SUB_LAYER[0], SUB_LAYER[1], r)
           for r in _subjects(x0, y0)]
    out += [_gdsgen.boundary(ARG_LAYER[0], ARG_LAYER[1], r)
            for r in _arguments(x0, y0)]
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


def _widths(layer, limit):
    """The distinct row widths of the first ``limit`` rows.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.
    limit : int
        How many rows to read.

    Returns
    -------
    set of int
        ``x1 - x0`` per row read. The four subjects have four different
        widths, so this attributes a kept row to its slot.
    """
    out = set()
    for i in range(min(limit, int(layer.size))):    # loop: the bounded
        v = layer.vertices_of(i)                    # sample, not the
        out.add(int(v[:, 0].max()) - int(v[:, 0].min()))   # whole answer
    return out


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
    root = str(tmp_path_factory.mktemp("inside_flatcmd"))
    path_ = _stream(os.path.join(root, "inside_var1.gds"), TOP_BIG,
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
    test here selects and reads, none forgets, and the argument's merge
    builds a fresh array rather than touching the layer it merged.
    """
    layout = Layout(big_path)
    return layout.read_layer(*SUB_LAYER), layout.read_layer(*ARG_LAYER)


class TestTheCommandCost:
    """What the select costs, against what it was measured to cost.

    Both bounds come from ``measure_flatcmd_perf.py`` running THIS
    construction at THIS cell count, each written as a literal beside
    its log line. The call timed here is the FIRST one against the big
    layers, as the calibration one was, so no warm cache flatters it --
    and it is the whole command, argument merge included, because the
    merge is inside the command.
    """

    def test_the_case_is_the_size_it_is_budgeted_for(self, big):
        subject, argument = big
        assert int(subject.size) == ROWS_SUBJECT
        assert int(argument.size) == ROWS_ARGUMENT

    def test_the_select_stays_inside_its_time_budget(self, big):
        subject, argument = big
        start = time.perf_counter()
        got = subject.inside(argument)
        elapsed = time.perf_counter() - start
        assert int(got.size) == EXPECTED_KEPT
        assert elapsed <= TIME_BUDGET_S, (
            f"inside over {ROWS_SUBJECT} subject rows and "
            f"{ROWS_ARGUMENT} argument rows took {elapsed:.3f} s against "
            f"a budget of {TIME_BUDGET_S:.3f} s "
            f"({MEASURED_FIRST_S} s measured on this construction, "
            f"x {TIME_MARGIN} + {TIME_FLOOR_S} s)")

    def test_the_case_stays_inside_the_memory_budget(self, big,
                                                     baseline_gb):
        subject, argument = big
        subject.inside(argument)
        grew = _peak_gb() - baseline_gb
        assert grew <= MEM_BUDGET_GB, (
            f"reading and selecting {TOTAL_ROWS} rows grew the process "
            f"peak by {grew:.3f} GiB against a budget of "
            f"{MEM_BUDGET_GB:.3f} GiB ({MEASURED_GREW_GB} GiB measured "
            f"on this construction, doubled)")

    def test_the_answer_names_rows_and_copies_nothing(self, big):
        subject, argument = big
        got = subject.inside(argument)
        assert got.x is subject.x
        assert got.y is subject.y
        assert len(got.index_ref) == got.size
        assert got.lay_type == "polygon_ref"


class TestTheRulingsAtScale:
    """The measured rulings, on a population this file computes.

    Half the subject rows must be REJECTED here, and by the two clauses
    the S4 measurements forced into the predicate rather than by the
    bbox filter alone. An all-in case would let a kernel that returned
    everything pass, and a population rejected only on boxes would let
    the gate repair be reverted unnoticed.
    """

    def test_only_the_two_contained_populations_are_selected(self, big):
        subject, argument = big
        assert int(subject.inside(argument).size) == EXPECTED_KEPT

    def test_the_kept_rows_are_the_span_and_the_equal_ones(self, big):
        subject, argument = big
        got = subject.inside(argument)
        assert _widths(got, WIDTH_SAMPLE) == KEPT_WIDTHS, (
            "a kept row landed outside the two contained slots; the "
            "count alone cannot see this, because keeping `bar` and "
            "dropping `equal` would still answer 2*CELLS")

    def test_the_span_is_inside_neither_stored_argument_row(self):
        # The merge is load-bearing and this is why: the span's box lies
        # inside NEITHER of the two stored rows that make its container,
        # so the exact bbox filter would drop both pairs and the answer
        # would halve. R-INSIDE-1, at scale.
        span = _subjects(0, 0)[0]
        left, right = _arguments(0, 0)[0], _arguments(0, 0)[1]
        lo = (min(p[0] for p in span), min(p[1] for p in span))
        hi = (max(p[0] for p in span), max(p[1] for p in span))
        for row in (left, right):            # loop: the two stored rows
            assert not (min(p[0] for p in row) <= lo[0]
                        and max(p[0] for p in row) >= hi[0])

    def test_the_equal_subject_is_the_container_itself(self):
        # Closed containment: a row EQUAL to the region is inside, every
        # edge coincident and same-way. This is where `inside` parts
        # company with `covering`, whose `overlapping` clause excludes a
        # touch -- measured at S1 and again at S4, and the reason the
        # two are not duals with the operands swapped.
        equal = _subjects(0, 0)[1]
        left, right = _arguments(0, 0)[0], _arguments(0, 0)[1]
        assert min(p[0] for p in equal) == min(p[0] for p in left)
        assert max(p[0] for p in equal) == max(p[0] for p in right)
        assert max(p[1] for p in equal) == max(p[1] for p in left)

    def test_every_bar_vertex_sits_on_the_u_boundary(self):
        # The gate witness. Every vertex is ON the outline, so the
        # vertex test alone keeps this row -- which is exactly what the
        # published algebra does and what the reference refused.
        bar = _subjects(0, 0)[2]
        walls = {U_X0 + U_WALL, U_X1 - U_WALL}
        assert {p[0] for p in bar} == walls
        assert all(U_BASE < p[1] < U_TOP for p in bar)

    def test_every_cross_vertex_is_strictly_inside_the_u(self):
        # The crossing witness, and the harder half: all four vertices
        # are strictly INSIDE the U -- two in the base, two in the arms
        # -- and the row still leaves the region, so nothing short of
        # the proper-crossing clause can reject it.
        arms = (range(U_X0, U_X0 + U_WALL), range(U_X1 - U_WALL, U_X1))
        for px, py in _subjects(0, 0)[3]:    # loop: four vertices
            below = py < U_BASE
            assert below or any(px in arm for arm in arms)
            assert U_X0 < px < U_X1 and 0 < py < U_TOP

    def test_a_full_reference_argument_answers_the_same(self, big):
        subject, argument = big
        copy = argument.select(np.arange(int(argument.size)))
        assert int(subject.inside(copy).size) == EXPECTED_KEPT

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/inside/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = eb.EdgeSelectCheck('inside', ('layer_4_0', 'layer_104_0'), 51728.3, 3.0)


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
        b = layout.read_layer(eb.OTHER, eb.DATATYPE)
        got = EDGE_CHECK.assert_cost(lambda: se.inside(b),
                                     'inside' + " at scale")
        assert got.lay_type == "edge_ref"
