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
"""``with_area`` -- the flat command matrix: the cost.

WHAT THIS FILE IS. This suite (``pytest --performance --perf-group=per_command/flat``)
holds one file per implemented flat command, each of them a WALL TIME
and a PEAK RSS bound for that command. This is the first, so it also sets the shape.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION. Ten
one-time KLayout 0.30.9 measurements are committed at
``davinci/testing/unit/data/with_area/klayout_0_30_9.json`` -- the
geometry that was put in front of KLayout and the marker count that came
back, counted out of the stored reports. Those runs are not repeatable
within this campaign and their reports live outside any repository, so
the fixture is the only durable form the measurement has. Replaying it
turns each ruling into a regression instead of a claim in a document:
the window is HALF-OPEN, a row's area is the FLOORED HALF of the doubled
shoelace against a SINGLE threshold, ``0`` and ``nil`` are DIFFERENT
minimum bounds, an inverted window is empty and does NOT raise, and the
micron conversion rounds HALF AWAY FROM ZERO.

THE PERFORMANCE HALF RUNS THE COMMAND ON THE GEOMETRY CLASS IT WAS
MEASURED ON. The calibration subject was GF180 layer 33/0 of
``caravel_180056c6``: 14,186,833 rectangles of four vertices each, every
one of area 48,400 dbu**2 -- a SINGLE-VALUED layer. The case below is
the same thing at ``ROWS`` rows, so the per-row scaling is like for like
rather than an extrapolation across shapes, and the same all-or-nothing
selection the oracle confirmed at 14 M rows is asserted again here.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Both
subjects are written into the run's temporary directory from vertex
lists, by the unit suite's own record-level writer -- a second GDS
writer, or a second copy of the ten sealed answers, would be a second
thing to be wrong. The perf subject is STREAMED block by block, so
generating it never holds the whole body and does not dominate the
memory figure the perf test reports.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm
on tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_with_area.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import json
import os
import time

import numpy as np
import pytest

import _devicecost

from davinci.layout import Layout

# Four dirnames up from this file is ``testing``: the helpers it borrows
# are the unit suite's own. The check below is not decoration: a walk
# that is off by one lands on a plausible directory and then fails as a
# bare ModuleNotFoundError on _gdsgen, which names the symptom and not
# the cause.
TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")

import _gdsgen                                                # noqa: E402

ORACLE_DIR = os.path.join(UNIT, "data", "with_area")

# THE PERF CASE. One block of BLOCK distinct rectangles, laid on a grid
# and written REPEATS times: ROWS rows of four vertices each, all of area
# SIDE**2 = 48,400 dbu**2 = 0.0484 um**2, which is exactly what the
# calibration layer holds. The repeats overlap the earlier blocks, which
# a per-row area filter neither notices nor merges -- and the row count
# is asserted, so a reader that ever collapsed them would fail loudly
# rather than quietly measure less work.
ROWS = 2_000_000
BLOCK = 5_000
REPEATS = ROWS // BLOCK
COLUMNS = 100
PITCH = 300
SIDE = 220
CASE_LAYER = 1
CASE_DATATYPE = 0
TOP = "WITH_AREA_PERF"
CASE_AREA = SIDE * SIDE

# The five arms, in microns, against a layer whose every row is
# 0.0484 um**2. Each is the literal class its sealed 33/0 reference run
# used, so the answers below are the same all-or-nothing answers KLayout
# gave at 14 M rows.
MIN_ONLY_UM2 = 0.048          # below the area, with 400 dbu**2 of margin
EXACT_UM2 = 0.0484            # equal to it -- converts to 48400 exactly
MAX_ONLY_UM2 = 0.0485         # above it, with 100 dbu**2 of margin
WINDOW_UM2 = (0.048, 0.049)   # both bounds numeric, area inside both

# THE SOURCE MEASUREMENT, from the calibration run recorded 2026-08-27
# (davinci CPU, one process, the deck's own phase timers):
#
#     rows        14,186,833
#     check            0.980 s   ->  69.1 ns per row
#     peak process      5.86 GB  -> 433 B per row
#
# The peak is the WHOLE deck's, report path included, and this file
# writes no report -- so the memory budget below is deliberately loose in
# the safe direction. The tight guard against the failure it exists to
# catch, a with_area that materialises coordinates instead of naming
# rows, is the zero-copy identity assertion beside it.
SOURCE_ROWS = 14_186_833
SOURCE_CHECK_S = 0.980
SOURCE_PEAK_GB = 5.86

# Scaled to this case, with margin. The time bound is a RATIO plus an
# absolute FLOOR, the shape the port gate already uses here: a ratio
# alone fires on scheduler noise when the absolute number is small, and
# a floor alone would let a large case creep forever.
SCALE = ROWS / SOURCE_ROWS
PREDICTED_S = SOURCE_CHECK_S * SCALE
TIME_MARGIN = 3.0
TIME_FLOOR_S = 0.050
TIME_BUDGET_S = PREDICTED_S * TIME_MARGIN + TIME_FLOOR_S
PEAK_BUDGET_GB = SOURCE_PEAK_GB * SCALE * 2.0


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
    with open(os.path.join(ORACLE_DIR, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()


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


def _row_areas(layer):
    """The area of every row, the floored half of the doubled shoelace.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    numpy.ndarray
        int64 dbu**2, one per row, in the layer's own row order.

    Notes
    -----
    The command's own measure, written here in NumPy from the layer's
    public columns, so the shape check below asks nothing of the command
    it is checking the subject of.
    """
    x = np.asarray(layer.x, dtype=np.int64)
    y = np.asarray(layer.y, dtype=np.int64)
    sizes = np.asarray(layer.sizes, dtype=np.int64)
    ends = np.cumsum(sizes)
    starts = ends - sizes
    following = np.arange(1, x.size + 1, dtype=np.int64)
    following[ends - 1] = starts
    cross = x * y[following] - x[following] * y
    return np.abs(np.add.reduceat(cross, starts)) >> 1


def _rect(index):
    """The index-th rectangle of one block, on a grid.

    Parameters
    ----------
    index : int
        Position within the block, ``0 <= index < BLOCK``.

    Returns
    -------
    list of tuple
        Four vertices, counter-clockwise, first point not repeated.
    """
    x0 = (index % COLUMNS) * PITCH
    y0 = (index // COLUMNS) * PITCH
    return [(x0, y0), (x0 + SIDE, y0), (x0 + SIDE, y0 + SIDE),
            (x0, y0 + SIDE)]


def _write_case(path_):
    """Write the perf subject, streamed rather than assembled.

    Parameters
    ----------
    path_ : str
        Destination GDS.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    ONE BLOCK IS BUILT ONCE AND WRITTEN REPEATS TIMES, so the writer
    never holds the whole body and the memory the perf test reports
    belongs to reading and filtering rather than to generating.

    ``structure`` closes itself, so its four trailing ENDSTR bytes are
    trimmed off the header and re-emitted after the last block; the
    library header is asked for without its ENDLIB the same way.
    """
    block = b"".join(_gdsgen.boundary(CASE_LAYER, CASE_DATATYPE, _rect(i))
                     for i in range(BLOCK))
    head = (_gdsgen.library(b"", end_library=False)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path_), exist_ok=True)
    with open(path_, "wb") as fh:
        fh.write(head)
        for _ in range(REPEATS):
            fh.write(block)
        fh.write(tail)
    return path_


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject on disk, removed when the module is done.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    str
        Path to the written GDS.

    Notes
    -----
    REMOVED RATHER THAN LEFT. This gate is cumulative over every
    implemented command, so a file per command per run would accumulate
    faster than pytest's own three-run retention clears it.
    """
    root = str(tmp_path_factory.mktemp("wa_flatcmd"))
    path_ = _write_case(os.path.join(root, "with_area_perf.gds"))
    yield path_
    if os.path.exists(path_):
        os.unlink(path_)


@pytest.fixture(scope="module")
def baseline_gb(big):
    """The process peak just before the perf case is opened.

    Parameters
    ----------
    big : str
        The written GDS -- requested so the file exists first.

    Returns
    -------
    float
        Peak RSS in GiB at this point in the run.
    """
    return _peak_gb()


@pytest.fixture(scope="module")
def big_layout(big, baseline_gb):
    """The perf subject, opened once for the module.

    Parameters
    ----------
    big : str
        The written GDS.
    baseline_gb : float
        Requested so the baseline is taken BEFORE this open.

    Returns
    -------
    davinci.layout.Layout
        The opened layout.
    """
    return Layout(big)


@pytest.fixture(scope="module")
def big_layer(big_layout):
    """The perf subject's polygon layer, read once for the module.

    Parameters
    ----------
    big_layout : davinci.layout.Layout
        The opened layout.

    Returns
    -------
    davinci.layer.Layer
        Layer 1/0, ``ROWS`` rows.

    Notes
    -----
    SHARED, WHICH THE UNIT SUITE'S EQUIVALENT IS NOT. A Layout is
    mutable state, so sharing one is only safe where nothing mutates it:
    every test here filters and reads, none forgets, and a reference
    never touches its owner. Re-reading a two-million-row layout per
    test would cost more than the gate is worth.
    """
    return big_layout.read_layer(CASE_LAYER, CASE_DATATYPE)


class TestTheCommandCost:
    """What the command costs, against what it was measured to cost.

    The bounds are the calibration run's own numbers scaled to this
    case, with the margin written as a literal beside its source. The
    call timed here is the FIRST one against the big layer, as the
    calibration run's was, so no warm cache flatters it.
    """

    def test_the_command_stays_inside_its_time_budget(self, big_layer):
        start = time.perf_counter()
        got = big_layer.with_area(MIN_ONLY_UM2, None)
        elapsed = time.perf_counter() - start
        assert got.size == ROWS
        assert elapsed <= TIME_BUDGET_S, (
            f"with_area over {ROWS} rows took {elapsed:.3f} s against a "
            f"budget of {TIME_BUDGET_S:.3f} s "
            f"({PREDICTED_S:.3f} s predicted x {TIME_MARGIN} "
            f"+ {TIME_FLOOR_S} s)")

    def test_the_case_is_the_shape_it_was_calibrated_for(self, big_layer):
        scalar = _row_areas(big_layer)
        assert scalar.size == ROWS
        assert int(scalar.min()) == CASE_AREA
        assert int(scalar.max()) == CASE_AREA

    def test_it_reads_at_the_dbu_the_bounds_assume(self, big_layout):
        assert int(big_layout.dbu) == ORACLE["dbu"]

    def test_the_case_stays_inside_its_memory_budget(self, big_layer,
                                                     baseline_gb):
        grew = _peak_gb() - baseline_gb
        assert grew <= PEAK_BUDGET_GB, (
            f"opening and filtering {ROWS} rows grew the process peak by "
            f"{grew:.3f} GiB against a budget of {PEAK_BUDGET_GB:.3f} GiB "
            f"(the calibration run's {SOURCE_PEAK_GB} GiB over "
            f"{SOURCE_ROWS} rows, scaled, doubled)")

    def test_the_answer_names_rows_and_copies_nothing(self, big_layer):
        got = big_layer.with_area(MIN_ONLY_UM2, None)
        assert got.x is big_layer.x
        assert got.y is big_layer.y
        assert got.offsets is big_layer.offsets
        assert len(got.index_ref) == got.size


class TestTheSignaturesAtScale:
    """The five signatures, on two million rows of one area.

    A single-valued layer makes every arm all-or-nothing, which is what
    makes it a sharp test rather than a vague one: on the four arms
    below that select everything there is no partial answer to hide a
    boundary mistake in, and the three that select nothing each fail a
    DIFFERENT ruling if they come back non-empty.
    """

    def test_min_only_selects_every_row(self, big_layer):
        assert big_layer.with_area(MIN_ONLY_UM2, None).size == ROWS

    def test_the_exact_form_selects_every_row(self, big_layer):
        assert big_layer.with_area(EXACT_UM2).size == ROWS

    def test_both_bounds_select_every_row(self, big_layer):
        assert big_layer.with_area(*WINDOW_UM2).size == ROWS

    def test_max_only_selects_every_row(self, big_layer):
        assert big_layer.with_area(None, MAX_ONLY_UM2).size == ROWS

    def test_a_minimum_equal_to_the_area_is_inclusive(self, big_layer):
        assert big_layer.with_area(EXACT_UM2, None).size == ROWS

    def test_a_maximum_equal_to_the_area_is_exclusive(self, big_layer):
        assert big_layer.with_area(None, EXACT_UM2).size == 0

    def test_a_minimum_above_the_area_selects_nothing(self, big_layer):
        assert big_layer.with_area(MAX_ONLY_UM2, None).size == 0

    def test_the_degenerate_window_selects_nothing(self, big_layer):
        assert big_layer.with_area(EXACT_UM2, EXACT_UM2).size == 0

    def test_an_inverted_window_is_empty_and_does_not_raise(self, big_layer):
        got = big_layer.with_area(MAX_ONLY_UM2, MIN_ONLY_UM2)
        assert got.size == 0
        assert got.lay_type == "polygon_ref"

    def test_both_bounds_open_selects_every_row(self, big_layer):
        assert big_layer.with_area(None, None).size == ROWS
