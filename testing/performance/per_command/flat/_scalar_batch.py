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
"""Shared replay and calibration for the whole-layer REDUCTIONS.

A sibling of ``_group1_batch``, not a fork of it. That holder replays a
select command: it compares a bbox MULTISET and asserts the answer names
rows without copying them. These three commands return a scalar, a box
and a bool -- there is no answer layer to compare and no index to check
-- so the shared part is the same JOB done against a different fixture
shape and a different result kind.

WHAT IT REPLAYS. ``data/<command>/klayout_0_30_9.json`` is one
projection of the group's shared manifest: the ring lists five layouts
were written from, and the canonical record KLayout 0.30.9 returned for
each. The comparison is record equality, which is exact by construction
-- an integer numerator and its scale, or four integer corners and an
explicit empty flag.

WHAT IT BOUNDS. One large single-valued layer, written into the run's
temporary directory and streamed block by block so generating it never
dominates the memory figure. The wall bound is the basilisk calibration
scaled to that layer with a margin and an absolute floor; the memory
bound is deliberately TIGHT rather than scaled, because the calibration
measured these reductions adding NOTHING to the process high-water mark
and a budget scaled off a 12 GB read would be a gate that cannot fail.
"""

import json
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
from _flatoracle import ScalarOracle                          # noqa: E402

# THE PERF SUBJECT. One block of BLOCK distinct rectangles on a grid,
# written REPEATS times: ROWS rows of four vertices each, every one of
# side SIDE. Single-valued on purpose -- the area is then ROWS * SIDE**2
# exactly and the box is the block's own, so a reader that ever
# collapsed the repeats would fail loudly rather than quietly measure
# less work.
ROWS = 2_000_000
BLOCK = 5_000
REPEATS = ROWS // BLOCK
COLUMNS = 100
PITCH = 300
SIDE = 220
LAYER, DATATYPE = 1, 0
TOP = "SCALAR_PERF"

# The block's own extent, and therefore the whole layer's: the repeats
# land on the same grid.
SPAN_X = (COLUMNS - 1) * PITCH + SIDE
SPAN_Y = (BLOCK // COLUMNS - 1) * PITCH + SIDE
CASE_BOX = (0, 0, SPAN_X, SPAN_Y)
CASE_AREA = ROWS * SIDE * SIDE

# THE CALIBRATION, from the P5 baseline of 2026-09-02: davinci CPU, one
# process, IHP `basilisk.oas` layer 1/0 at 22,758,814 polygons and
# 95,957,410 vertices.
#
#     area          1.839 s   ->  80.8 ns per row
#     bbox polygon  0.010 s   ->  0.104 ns per vertex
#     bbox edges    0.031 s   ->  0.326 ns per edge
#     is_empty      8.1 us    ->  metadata, not proportional to anything
#
# Peak RSS was 12.177 GB after `read_layer` and 12.177 GB after all four
# commands -- they moved it by nothing measurable.
SOURCE = "basilisk.oas 1/0, 22,758,814 rows, P5 baseline 2026-09-02"
SOURCE_ROWS = 22_758_814
SOURCE_VERTICES = 95_957_410

# A ratio plus an absolute FLOOR, the shape the port gate and
# `test_flatcmd_with_area.py` already use here: a ratio alone fires on
# scheduler noise when the absolute number is small, and a floor alone
# would let a large case creep forever.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 0.050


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


def _rect(index):
    """The index-th rectangle of one block, on a grid.

    Parameters
    ----------
    index : int
        Position within the block.

    Returns
    -------
    list of tuple
        Four vertices, first point not repeated.
    """
    x0 = (index % COLUMNS) * PITCH
    y0 = (index // COLUMNS) * PITCH
    return [(x0, y0), (x0 + SIDE, y0), (x0 + SIDE, y0 + SIDE),
            (x0, y0 + SIDE)]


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
    ONE BLOCK IS BUILT ONCE AND WRITTEN REPEATS TIMES, so the writer
    never holds the whole body. ``structure`` closes itself, so its four
    trailing ENDSTR bytes are trimmed off the header and re-emitted
    after the last block.
    """
    block = b"".join(_gdsgen.boundary(LAYER, DATATYPE, _rect(i))
                     for i in range(BLOCK))
    head = (_gdsgen.library(b"", end_library=False)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(head)
        for _ in range(REPEATS):                         # loop-ok: slab
            handle.write(block)
        handle.write(tail)
    return path


class ScalarCheck(ScalarOracle):
    """One reduction's committed oracle and its calibrated bound.

    The oracle half -- ``assert_matrix``, ``records``, ``ids``,
    ``source`` and ``receivers`` -- is the unit suite's
    ``_flatoracle.ScalarOracle`` and is inherited, not copied.
    """

    __slots__ = ("per_row_ns", "time_budget_s", "memory_budget_gb")

    def __init__(self, command, variants, per_row_ns, memory_budget_gb):
        """Load one command's fixture and derive its bounds.

        Parameters
        ----------
        command : str
            ``area``, ``bbox`` or ``is_empty``.
        variants : tuple of int
            MATRIX rows this command owns.
        per_row_ns : float
            The calibration's cost per ROW of the perf subject. Zero for
            a metadata operation, which then takes the floor alone.
        memory_budget_gb : float
            How much the process peak may grow. An ABSOLUTE number, not
            a scaled one -- see the module docstring.
        """
        super().__init__(command, variants)
        self.per_row_ns = float(per_row_ns)
        self.time_budget_s = (
            ROWS * self.per_row_ns * 1e-9 * TIME_MARGIN + TIME_FLOOR_S)
        self.memory_budget_gb = float(memory_budget_gb)

    def assert_cost(self, call, label):
        """Time one reduction against its calibrated budget.

        Parameters
        ----------
        call : callable
            The reduction, taking no argument.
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

    def write_json(self, path, payload):
        """Record what this run measured, beside the log.

        Parameters
        ----------
        path : str
            Destination file.
        payload : dict
            What to write.

        Returns
        -------
        None
            The file is the result.
        """
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
