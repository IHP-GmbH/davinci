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
"""Shared replay and calibration for the commands that BUILD geometry.

The third holder, and a sibling of the two before it rather than a fork
of either. ``_group1_batch``'s ``CommandCheck`` replays a SELECT -- a
bbox multiset, plus the assertion that the answer names rows without
copying them. ``_scalar_batch``'s ``ScalarCheck`` replays a REDUCTION,
where the answer is one record and there is no layer at all. Group 4's
answer is a LAYER THAT OWNS ITS COORDINATES, so what there is to
compare is a third thing again: how many rows, how much area, and where
the box is -- all three exact integers.

WHAT IT REPLAYS. ``data/<command>/klayout_0_30_9.json``, one projection
of the group's shared manifest, through the unit suite's own case
helper. The correctness half is the same nineteen rings in both
containers.

WHAT IT BOUNDS. A subject built from OVERLAPPING PAIRS, which is the
shape that makes these commands do work: a corpus of disjoint
rectangles would put every ring in a group of one and never enter the
union at all, so a budget measured on it would bound the carry-through
and nothing else. Every pair here interacts with its partner and with
nothing else, so the cost is linear in rows and the answer is
arithmetic -- which is what lets a wrong one fail loudly rather than
look plausible.
"""

import os
import sys
import time

import _devicecost

# Four dirnames up from this file is ``davinci/testing``: the helpers it
# borrows are the unit suite's own, and both live inside the repo.
TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if not os.path.isdir(UNIT):
    raise RuntimeError("unit-suite helpers not found at " + UNIT)
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen                                                # noqa: E402
from _flatoracle import BuilderOracle                          # noqa: E402

# THE PERF SUBJECT. PAIRS overlapping rectangles per layer, on a grid,
# with the second layer shifted so it overlaps the first as well. Two
# layers, because half this group takes an argument.
PAIRS = 60_000
ROWS = 2 * PAIRS
COLUMNS = 400
# THE PITCH CLEARS THE GROW. A pair spans SIDE + NUDGE = 300 dbu, and
# the at-scale `sized` grows it by 50 on each side to 400 -- so a 400
# pitch makes every pair TOUCH its neighbours and the whole subject one
# component, which is not the cost this bounds and is not what the row
# counts below assert. 600 leaves 200 dbu clear after the grow.
PITCH = 600
SIDE = 200
NUDGE = 100
LAYER, OTHER, DATATYPE = 55, 56, 0
TOP = "PERF"

# The wall budget is the P5 measurement scaled to ROWS, times a margin,
# plus an absolute floor so a fast command is not gated on scheduler
# noise. The margin is wide on purpose: this bound exists to catch a
# REGRESSION, and the optimization phase re-derives it from a settled
# number.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 2.0
SOURCE = ("calibrated 2026-09-02 on THIS subject, not scaled from the "
          "corpus: the P5 baseline's caravel layers are real routed metal "
          "with large interaction clusters and their per-row cost does not "
          "transfer to independent pairs. Each file's constant carries its "
          "own measurement")


def peak_gb():
    """This process's peak resident set so far, in GiB.

    Returns
    -------
    float
        ``ru_maxrss``, which linux reports in kilobytes.

    Notes
    -----
    A HIGH-WATER MARK of the PROCESS. Only a difference between two
    readings says anything, and only as an upper bound -- work that
    stays under a peak an earlier test already reached is invisible.
    That is the conservative direction, which is what a cumulative gate
    needs.
    """
    return _devicecost.peak_gb()


def _pair(index, shift):
    """The index-th overlapping pair of rectangles.

    Parameters
    ----------
    index : int
        Position on the grid.
    shift : int
        Displacement of the whole pair, which is what makes the second
        layer overlap the first.

    Returns
    -------
    tuple of list
        Two rings, overlapping by ``SIDE - NUDGE`` in each axis.
    """
    x0 = (index % COLUMNS) * PITCH + shift
    y0 = (index // COLUMNS) * PITCH + shift
    first = [(x0, y0), (x0 + SIDE, y0), (x0 + SIDE, y0 + SIDE),
             (x0, y0 + SIDE)]
    x1, y1 = x0 + NUDGE, y0 + NUDGE
    second = [(x1, y1), (x1 + SIDE, y1), (x1 + SIDE, y1 + SIDE),
              (x1, y1 + SIDE)]
    return first, second


def write_case(path):
    """Write the perf subject, streamed rather than assembled.

    Parameters
    ----------
    path : str
        Destination GDS.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    STREAMED IN BLOCKS so the writer never holds the whole body: at
    120 000 rings on each of two layers the assembled bytes would be
    the largest allocation in the test, which is not what is being
    measured. ``structure`` closes itself, so its four trailing ENDSTR
    bytes are trimmed off the header and re-emitted after the last
    block.
    """
    head = (_gdsgen.library(b"", end_library=False)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(head)
        for start in range(0, PAIRS, 5_000):             # loop-ok: slab
            handle.write(_block(start, min(start + 5_000, PAIRS)))
        handle.write(tail)
    return path


def _block(start, stop):
    """One slab of the subject's boundary records.

    Parameters
    ----------
    start, stop : int
        Half-open pair range.

    Returns
    -------
    bytes
        The records.
    """
    out = []
    for index in range(start, stop):                     # loop-ok: slab
        first, second = _pair(index, 0)
        out.append(_gdsgen.boundary(LAYER, DATATYPE, first))
        out.append(_gdsgen.boundary(LAYER, DATATYPE, second))
        other_first, other_second = _pair(index, NUDGE // 2)
        out.append(_gdsgen.boundary(OTHER, DATATYPE, other_first))
        out.append(_gdsgen.boundary(OTHER, DATATYPE, other_second))
    return b"".join(out)


class BuilderCheck(BuilderOracle):
    """One builder's committed oracle and its calibrated bound.

    The oracle half -- ``assert_matrix``, ``receivers`` and
    ``assert_answer``, ``adjudicated=`` included -- is the unit suite's
    ``_flatoracle.BuilderOracle`` and is inherited, not copied.
    """

    __slots__ = ("per_row_ns", "time_budget_s", "memory_budget_gb")

    def __init__(self, command, keys, per_row_ns, memory_budget_gb,
                 adjudicated=None):
        """Bind one command's fixture and its two budgets.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        keys : tuple of str
            The variant categories this command owns.
        per_row_ns : float
            What the P5 baseline measured, per source row.
        memory_budget_gb : float
            How much the command may add to the process peak.
        adjudicated : dict, optional
            Variant to the area gap in dbu^2 it is held to, for a
            recorded difference from the reference.
        """
        super().__init__(command, keys, adjudicated)
        self.per_row_ns = float(per_row_ns)
        self.time_budget_s = (per_row_ns * ROWS * 1e-9 * TIME_MARGIN
                              + TIME_FLOOR_S)
        self.memory_budget_gb = float(memory_budget_gb)

    def assert_cost(self, call, label):
        """Time one command against its calibrated budget.

        Parameters
        ----------
        call : callable
            The command, taking no argument.
        label : str
            What is being bounded, for the failure message.

        Returns
        -------
        object
            Whatever ``call`` returned.

        Notes
        -----
        The peak is read before and after, so the memory assertion is a
        GROWTH and not a level -- the gate is cumulative and an earlier
        command's peak would otherwise be charged to this one.
        """
        before = peak_gb()
        started = time.perf_counter()
        got = call()
        _devicecost.sync()
        elapsed = time.perf_counter() - started
        grew = max(0.0, peak_gb() - before)
        assert elapsed <= _devicecost.budget(self.time_budget_s, elapsed, f"{label} wall s"), (
            f"{label} over {ROWS} rows took {elapsed:.4f} s against a "
            f"budget of {self.time_budget_s:.4f} s "
            f"({self.per_row_ns} ns/row x {TIME_MARGIN} + {TIME_FLOOR_S} s); "
            f"source={SOURCE}")
        assert grew <= _devicecost.budget(self.memory_budget_gb, grew, f"{label} peak GiB"), (
            f"{label} over {ROWS} rows grew the process peak by "
            f"{grew:.4f} GiB against a budget of "
            f"{self.memory_budget_gb:.4f} GiB; source={SOURCE}")
        return got
