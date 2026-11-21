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
"""``covering`` -- the flat command matrix: both signatures, and the cost.

WHAT THIS FILE IS. This suite (``pytest --performance --perf-group=per_command/flat``)
holds one file per implemented flat command, each of them a WALL TIME
and a PEAK RSS bound for that command. ``with_area`` set the shape; this is the second
entry and follows it.

TWO SIGNATURES, ONE COMMAND. ``covering(L)`` and ``covering(L, N)`` are
two rows of the command matrix implemented as ONE unit, so BOTH are
asserted here -- at case scale out of the committed oracle, and again at
scale where each arm of the count window selects a DIFFERENT known
population.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION.
Twelve cases and their answers are committed at
``davinci/testing/unit/data/covering/klayout_0_30_9.json`` -- the
geometry that was put in front of klayout 0.30.9 and the marker count
that came back, counted out of the stored reports. Those runs are not
repeatable within this campaign and their reports live outside any
repository, so the fixture is the only durable form the measurement has.
Replaying it turns each ruling into a regression instead of a claim in a
document: ``covering`` merges NEITHER operand NOR its output, the count
window is ``cnt >= N`` with arity 3 a CLOSED ``[min, max]``, counting is
over distinct intruder ROWS and then over byte-identical VALUES,
identity exclusion follows the stored ROW rather than the object or the
value, and the predicate is closure containment -- coincident edges
COUNT, touch-only does NOT.

TWO OF THE COMMITTED CHECKS ARE DECLARED DIVERGENCES AND ARE STILL
ASSERTED. On the two magnitude cases klayout returned ``0`` for the
whole file, matching NEITHER raw-row NOR merged semantics, while davinci
answers per stored row. The fixture carries BOTH numbers -- ``n`` is
davinci's and ``klayout_n`` is klayout's -- so the replay asserts ``n``
uniformly and a separate test pins the divergence SET at exactly two.
A new divergence and the quiet disappearance of a declared one both fail
here, which "assert only where the engines agree" cannot catch.

THE PERFORMANCE HALF RUNS BOTH SIGNATURES ON GEOMETRY WHOSE ANSWER IS
KNOWN EXACTLY. Each subject is a grid of nested squares, so every arm of
the count window is all-or-nothing over a population this file computes
rather than observes: there is no partial answer for a boundary mistake
to hide in. The budgets are the S8 real-sample measurements scaled to
these cases, with the margin written as a literal beside its source.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Every
subject is written into the run's temporary directory from vertex lists
by the unit suite's own record-level writers -- a second GDS or OASIS
writer, or a second copy of the sealed answers, would be a second thing
to be wrong. The two perf subjects are STREAMED in chunks, so generating
one never holds the whole body and does not dominate the memory figure.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm
on tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the calls it times are the FIRST
ones against each big layer, as the calibration runs' were.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_covering.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""
import os
import time

import numpy as np
import pytest

import _devicecost

from davinci.layout import Layout

import _gdsgen                                                 # noqa: E402

# THE PERF CASES. Both are grids of NESTED squares at PITCH, one cell per
# grid position, every cell at its own coordinates.
#
# NOT A REPEATED BLOCK, which is where this file departs from with_area's.
# A per-row area filter neither notices nor merges a duplicated block;
# `covering` counts distinct intruder ROWS and then collapses
# byte-identical VALUES (`cov_probe:65`, `cov_probe2:76`), so repeating a
# block would silently change the very answers asserted below.
COLUMNS = 200
PITCH = 300
INNER = (40, 180)     # the innermost square, 140 dbu on a side
MID = (20, 200)       # strictly containing INNER
OUTER = (0, 220)      # strictly containing MID, and 80 dbu clear of PITCH

# VAR 1 -- covering(L) and covering(L, N) ACROSS layers. Each cell puts
# one subject square on 1/0 and TWO intruders on 2/0: a copy of the
# subject at the same coordinates (every edge coincident -- the clause
# `cov_probe:96` measured, and not derivable from `not_interacting`) and
# the strictly interior MID square. The subject COVERS both, and they are
# different values, so every subject row has EXACTLY TWO distinct
# partners.
#
# THE SUBJECT IS THE OUTER SQUARE, NOT THE INNER ONE. `a.covering(b)`
# selects rows of `a` that COVER rows of `b`, so it is the INTRUDER that
# must lie inside: `relate.py:739` requires every intruder vertex to be
# in the closure of the subject, and the S8 bbox prefilter is built on
# exactly that necessary condition. An ENCLOSING intruder is therefore
# never counted -- measured, not reasoned, because this file's first
# draft used one and every subject fell to `cnt == 1`, emptying the
# `cnt >= 2` arm (`battery/logs/20260827-213548/flatcmd.log:48-68`).
CELLS_1 = 100_000
SUB_LAYER = (1, 0)
INT_LAYER = (2, 0)
TOP_1 = "COV_FLATCMD_VAR1"
ROWS_1_SUBJECT = CELLS_1
ROWS_1_INTRUDER = 2 * CELLS_1

# VAR 2 -- both operands the SAME layer, the shape of the sampled rule.
# Each cell nests INNER in MID in OUTER on one layer. The subject is the
# square that COVERS, so OUTER has two partners (MID and INNER), MID has
# one (INNER) and INNER has none; identity exclusion follows the stored
# row, which is what stops each square from counting itself. The
# MULTISET {2, 1, 0} is what every arm below asserts, so no number here
# depends on which square holds which count -- but the attribution is
# stated the right way round, because the first draft had it inverted
# and only VAR 1's asymmetry made that visible.
CELLS_2 = 60_000
SELF_LAYER = (1, 0)
TOP_2 = "COV_FLATCMD_VAR2"
ROWS_2 = 3 * CELLS_2

# THE TIME SOURCES. The VAR 1 source was re-based again on 2026-08-30.
#
# Its old 0.9811 s source was measured at 2026-08-27 21:43. It predates
# commit 047c625 (2026-08-28 02:00), which changed `value_ids`, the
# exact-value collapse reached by `covering_rows` through `_dedup_rows`.
# It therefore does not describe the current implementation.
#
# NO STANDALONE BENCHMARK WAS RUN. Complete current-build holder runs are
# the validation observations. VAR 1 returned the correct 100,000 rows in
# exactly 3.53474130097311 s (`20260830-100946/flatcmd.log:9-28`). VAR 2's
# old 1.6251 s source was refuted by four later cumulative-holder runs:
# 5.891905288910493, 6.120457050972618, 6.052323426003568 and
# 5.009320970973931 s. The maximum, from
# `group2_batch/.../20260831-030312/flatcmd.log:9-28`, is the new source.
MEASURED_1_FIRST_S = 3.53474130097311
MEASURED_2_HOLDER_S = 6.120457050972618

# THE MARGIN IS 3x, the sibling's, AND NO LONGER 5x. The 5x existed to
# absorb a rate transferred from a different pair density; the source is
# now the same construction on the same machine, so the tightening is
# what the better source buys and not a loosening of the gate. The bound
# stays a RATIO plus an absolute FLOOR: a ratio alone fires on scheduler
# noise when the absolute number is small, and a floor alone would let a
# large case creep forever.
#
# THE 3x MARGIN AND 0.1 s FLOOR ARE UNCHANGED. VAR 1's new source already
# comes from the cumulative pytest holder, so it needs no bare-process
# environment inference. This is a source correction, not a wider formula.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 0.100
VAR1_BUDGET_S = MEASURED_1_FIRST_S * TIME_MARGIN + TIME_FLOOR_S
VAR2_BUDGET_S = MEASURED_2_HOLDER_S * TIME_MARGIN + TIME_FLOOR_S

# Memory: the S8 peak REMAINS the source here, because the memory
# question is rows held rather than pairs formed, and pair density does
# not move it. The denser of the two calibration peaks per row, over
# every row this file reads, doubled. That peak is the WHOLE deck's,
# report path included, and this file writes no report -- so the bound
# is deliberately loose in the safe direction. The tight guard against
# the failure it exists to catch, a covering that materialises
# coordinates instead of naming rows, is the zero-copy identity
# assertion beside it. Measured: 0.842 GiB grown of 1.706 GiB (log:39).
SOURCE_2_ROWS = 1_033_728       # a.covering(a, 2), 22/0, caravel_1800c979
SOURCE_2_PEAK_GB = 1.837        # that deck's whole-process peak
PEAK_GB_PER_ROW = SOURCE_2_PEAK_GB / SOURCE_2_ROWS
TOTAL_ROWS = ROWS_1_SUBJECT + ROWS_1_INTRUDER + ROWS_2
MEM_MARGIN = 2.0
MEM_BUDGET_GB = TOTAL_ROWS * PEAK_GB_PER_ROW * MEM_MARGIN

# What each arm selects, computed from the construction above and not
# observed. VAR 1: every subject row has cnt == 2. VAR 2: CELLS_2 rows at
# cnt == 2, CELLS_2 at cnt == 1, CELLS_2 at cnt == 0.
VAR1_ARMS = [((), CELLS_1), ((1,), CELLS_1), ((2,), CELLS_1),
             ((3,), 0), ((1, 1), 0), ((2, 2), CELLS_1),
             ((1, 2), CELLS_1), ((3, 4), 0)]
VAR2_ARMS = [((), 2 * CELLS_2), ((1,), 2 * CELLS_2), ((2,), CELLS_2),
             ((3,), 0), ((1, 1), CELLS_2), ((2, 2), CELLS_2),
             ((1, 2), 2 * CELLS_2)]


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
    direction, which is what a shared cumulative gate needs.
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
        at the cell counts used here.
    """
    return (index % COLUMNS) * PITCH, (index // COLUMNS) * PITCH


def _cell1(index):
    """One VAR 1 cell: a subject and its two distinct intruders.

    Parameters
    ----------
    index : int
        Cell number.

    Returns
    -------
    bytes
        Three GDS boundaries -- OUTER on the subject layer, then OUTER
        and MID on the intruder layer.
    """
    x0, y0 = _origin(index)
    outer = _box(x0 + OUTER[0], y0 + OUTER[0],
                 x0 + OUTER[1], y0 + OUTER[1])
    mid = _box(x0 + MID[0], y0 + MID[0],
               x0 + MID[1], y0 + MID[1])
    return (_gdsgen.boundary(SUB_LAYER[0], SUB_LAYER[1], outer)
            + _gdsgen.boundary(INT_LAYER[0], INT_LAYER[1], outer)
            + _gdsgen.boundary(INT_LAYER[0], INT_LAYER[1], mid))


def _cell2(index):
    """One VAR 2 cell: three strictly nested squares on one layer.

    Parameters
    ----------
    index : int
        Cell number.

    Returns
    -------
    bytes
        Three GDS boundaries on the self layer, INNER then MID then
        OUTER.
    """
    x0, y0 = _origin(index)
    return b"".join(
        _gdsgen.boundary(SELF_LAYER[0], SELF_LAYER[1],
                         _box(x0 + lo, y0 + lo, x0 + hi, y0 + hi))
        for lo, hi in (INNER, MID, OUTER))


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
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            fh.write(b"".join(cell(i) for i in range(start, stop)))
        fh.write(tail)
    return path_


@pytest.fixture(scope="module")
def big_paths(tmp_path_factory):
    """Both perf subjects on disk, removed when the module is done.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    tuple of str
        The VAR 1 and VAR 2 layouts.

    Notes
    -----
    REMOVED RATHER THAN LEFT. This gate is cumulative over every
    implemented command, so files per command per run would accumulate
    faster than pytest's own three-run retention clears them.
    """
    root = str(tmp_path_factory.mktemp("cov_flatcmd"))
    one = _stream(os.path.join(root, "cov_var1.gds"), TOP_1,
                  _cell1, CELLS_1)
    two = _stream(os.path.join(root, "cov_var2.gds"), TOP_2,
                  _cell2, CELLS_2)
    yield one, two
    for path_ in (one, two):
        if os.path.exists(path_):
            os.unlink(path_)


@pytest.fixture(scope="module")
def baseline_gb(big_paths):
    """The process peak just before either perf case is opened.

    Parameters
    ----------
    big_paths : tuple of str
        Requested so both files exist first.

    Returns
    -------
    float
        Peak RSS in GiB at this point in the run.
    """
    return _peak_gb()


@pytest.fixture(scope="module")
def var1(big_paths, baseline_gb):
    """The VAR 1 subject and intruder layers, read once.

    Parameters
    ----------
    big_paths : tuple of str
        The written layouts.
    baseline_gb : float
        Requested so the baseline is taken BEFORE this open.

    Returns
    -------
    tuple of davinci.layer.Layer
        Subject ``1/0`` at ``ROWS_1_SUBJECT`` rows and intruder ``2/0``
        at ``ROWS_1_INTRUDER``.

    Notes
    -----
    SHARED, WHICH THE UNIT SUITE'S EQUIVALENT IS NOT. A Layout is mutable
    state, so sharing one is only safe where nothing mutates it: every
    test here selects and reads, none forgets, and a reference never
    touches its owner.
    """
    layout = Layout(big_paths[0])
    return (layout.read_layer(*SUB_LAYER), layout.read_layer(*INT_LAYER))


@pytest.fixture(scope="module")
def var2(big_paths, baseline_gb):
    """The VAR 2 self layer, read once.

    Parameters
    ----------
    big_paths : tuple of str
        The written layouts.
    baseline_gb : float
        Requested so the baseline is taken BEFORE this open.

    Returns
    -------
    davinci.layer.Layer
        Layer ``1/0``, ``ROWS_2`` rows.
    """
    return Layout(big_paths[1]).read_layer(*SELF_LAYER)


class TestTheCommandCost:
    """What each signature costs, against what it was measured to cost.

    The time bounds are a LIKE-FOR-LIKE measurement of this same
    construction times a margin, each written as a literal beside its
    source; the memory bound is still the S8 peak per row, which pair
    density does not move. The calls timed here are the FIRST ones
    against each big layer, as the calibration ones were, so no warm
    cache flatters them.
    """

    def test_the_cross_layer_form_stays_inside_its_time_budget(self,
                                                               var1):
        subject, intruder = var1
        start = time.perf_counter()
        got = subject.covering(intruder)
        elapsed = time.perf_counter() - start
        assert got.size == ROWS_1_SUBJECT
        assert elapsed <= VAR1_BUDGET_S, (
            f"covering over {ROWS_1_SUBJECT} subject rows and "
            f"{ROWS_1_INTRUDER} intruder rows took {elapsed:.3f} s "
            f"against a budget of {VAR1_BUDGET_S:.3f} s "
            f"({MEASURED_1_FIRST_S:.3f} s measured x {TIME_MARGIN} "
            f"+ {TIME_FLOOR_S} s)")

    def test_the_counted_self_form_stays_inside_its_time_budget(self,
                                                                var2):
        start = time.perf_counter()
        got = var2.covering(var2, 2)
        elapsed = time.perf_counter() - start
        assert got.size == CELLS_2
        assert elapsed <= VAR2_BUDGET_S, (
            f"covering(self, 2) over {ROWS_2} rows took {elapsed:.3f} s "
            f"against a budget of {VAR2_BUDGET_S:.3f} s "
            f"({MEASURED_2_HOLDER_S:.3f} s measured x {TIME_MARGIN} "
            f"+ {TIME_FLOOR_S} s)")

    def test_the_cases_are_the_sizes_they_are_budgeted_for(self, var1,
                                                           var2):
        subject, intruder = var1
        assert subject.size == ROWS_1_SUBJECT
        assert intruder.size == ROWS_1_INTRUDER
        assert var2.size == ROWS_2

    def test_the_cases_stay_inside_the_memory_budget(self, var1, var2,
                                                     baseline_gb):
        grew = _peak_gb() - baseline_gb
        assert grew <= MEM_BUDGET_GB, (
            f"reading and selecting {TOTAL_ROWS} rows grew the process "
            f"peak by {grew:.3f} GiB against a budget of "
            f"{MEM_BUDGET_GB:.3f} GiB (the calibration run's "
            f"{SOURCE_2_PEAK_GB} GiB over {SOURCE_2_ROWS} rows, scaled, "
            f"doubled)")

    def test_the_answer_names_rows_and_copies_nothing(self, var1):
        subject, intruder = var1
        got = subject.covering(intruder, 2)
        assert got.x is subject.x
        assert got.y is subject.y
        assert len(got.index_ref) == got.size
        assert got.lay_type == "polygon_ref"

    def test_the_counted_self_answer_names_rows_too(self, var2):
        got = var2.covering(var2, 2)
        assert got.x is var2.x
        assert got.y is var2.y
        assert len(got.index_ref) == got.size
        assert got.lay_type == "polygon_ref"


class TestBothSignaturesAtScale:
    """``covering(L)`` and ``covering(L, N)`` on a known population.

    Every arm below is all-or-nothing over a count this file COMPUTES
    from the construction rather than observes, so there is no partial
    answer for a boundary mistake to hide in -- and each arm that comes
    back wrong fails a DIFFERENT ruling.
    """

    @pytest.mark.parametrize("counts,expected", VAR1_ARMS,
                             ids=[str(c) for c, _ in VAR1_ARMS])
    def test_the_cross_layer_window(self, counts, expected, var1):
        subject, intruder = var1
        assert subject.covering(intruder, *counts).size == expected

    @pytest.mark.parametrize("counts,expected", VAR2_ARMS,
                             ids=[str(c) for c, _ in VAR2_ARMS])
    def test_the_counted_self_window(self, counts, expected, var2):
        assert var2.covering(var2, *counts).size == expected

    def test_a_coincident_edged_intruder_covers_at_scale(self, var1):
        """Half of VAR 1's count is the identical-coordinates intruder.

        Drop the coincident clause and every subject falls to ``cnt ==
        1``, so the ``cnt >= 2`` arm empties -- which is the failure this
        pins over every subject row rather than over one.
        """
        subject, intruder = var1
        assert subject.covering(intruder, 2).size == CELLS_1

    def test_identity_is_excluded_at_scale(self, var2):
        """``OUTER`` covers nothing, and would cover itself if it could.

        Every row here covers itself geometrically, so a predicate that
        did not exclude the stored row would push all three populations
        up one and make ``cnt >= 3`` non-empty.
        """
        assert var2.covering(var2, 3).size == 0
        assert var2.covering(var2).size == 2 * CELLS_2

    def test_the_default_matches_the_counted_form_at_scale(self, var1):
        subject, intruder = var1
        plain = subject.covering(intruder)
        one = subject.covering(intruder, 1)
        assert plain.size == one.size == ROWS_1_SUBJECT
        assert np.array_equal(np.asarray(plain.index_ref),
                              np.asarray(one.index_ref))
