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
"""Shared replay and calibration for the EDGE-receiver commands.

The fourth holder, and a sibling of the three before it rather than a
fork of any of them. ``_group1_batch``'s ``CommandCheck`` replays a
polygon SELECT as a bbox multiset; ``_scalar_batch``'s ``ScalarCheck``
replays a REDUCTION; ``_builder_batch``'s ``BuilderCheck`` replays a
layer that owns its coordinates. Group 5's answer is a set of EDGES,
and comparing it needs a fourth thing again.

AN EDGE HAS NO AREA, so counting is not enough and neither is a box:
two engines that disagree about WHICH edges survive can still agree
about how many and about the extent of the answer. Every assertion here
compares the sorted list of ``(x1, y1, x2, y2)`` in dbu, DIRECTION
INCLUDED -- the reference's own ``in`` is direction-sensitive, so
normalising the endpoints would hide a real class of difference.

WHAT IT REPLAYS. ``data/<command>/klayout_0_30_9_edges.json``, one
projection of group 5's shared manifest, through the unit suite's own
case helper. It is a SECOND fixture beside group 1's polygon one, never
a replacement: the same command asked of edges is a different question
with a different answer, and both oracles are kept.

WHAT IT BOUNDS. A subject of overlapping pairs, the same construction
group 4 measures on and at a third of its size -- the receiver here is
the EDGES of those rings, so 20 000 pairs per layer is 160 000 edge rows
before the merge every command applies. Every pair interacts with its
partner and with nothing else, so the cost is linear in rows and a
wrong answer fails loudly rather than looking plausible.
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
from _flatoracle import EdgeOracle                            # noqa: E402

# THE PERF SUBJECT. PAIRS overlapping rectangles per layer, on a grid,
# with the second layer shifted so it overlaps the first as well. A
# third of group 4's count because the receiver is the EDGES of these
# rings and every command merges them first.
PAIRS = 20_000
ROWS = 2 * PAIRS
EDGE_ROWS = 4 * ROWS
COLUMNS = 200
PITCH = 600
SIDE = 200
NUDGE = 100
LAYER, OTHER, DATATYPE = 55, 56, 0
TOP = "PERF"

# The wall budget is a measurement on THIS subject times a margin, plus
# an absolute floor so a fast command is not gated on scheduler noise.
# Wide on purpose: this bound exists to catch a REGRESSION, and the
# optimization phase re-derives it from a settled number.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 2.0
SOURCE = ("calibrated 2026-09-02 on THIS subject, not scaled from the "
          "corpus: the P5 baseline's caravel layers are real routed metal "
          "whose per-row cost does not transfer to independent pairs")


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
        Displacement of the whole pair.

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


class EdgeSelectCheck(EdgeOracle):
    """One edge command's committed oracle and its calibrated bound.

    The oracle half -- ``assert_matrix``, ``receivers`` and
    ``assert_answers`` -- is the unit suite's ``_flatoracle.EdgeOracle``
    and is inherited, not copied.
    """

    __slots__ = ("per_row_ns", "time_budget_s", "memory_budget_gb")

    def __init__(self, command, categories, per_row_ns, memory_budget_gb):
        """Bind one command's edge fixture and its two budgets.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.
        per_row_ns : float
            What the calibration measured, per source EDGE row.
        memory_budget_gb : float
            How much the command may add to the process peak.
        """
        super().__init__(command, categories)
        self.per_row_ns = float(per_row_ns)
        self.time_budget_s = (per_row_ns * EDGE_ROWS * 1e-9 * TIME_MARGIN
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
            f"{label} over {EDGE_ROWS} edge rows took {elapsed:.4f} s "
            f"against a budget of {self.time_budget_s:.4f} s "
            f"({self.per_row_ns} ns/row x {TIME_MARGIN} + {TIME_FLOOR_S} s); "
            f"source={SOURCE}")
        assert grew <= _devicecost.budget(self.memory_budget_gb, grew, f"{label} peak GiB"), (
            f"{label} over {EDGE_ROWS} edge rows grew the process peak by "
            f"{grew:.4f} GiB against a budget of "
            f"{self.memory_budget_gb:.4f} GiB; source={SOURCE}")
        return got
