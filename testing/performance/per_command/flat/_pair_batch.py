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
"""Shared replay and calibration for the EDGE-PAIR commands.

The fifth holder, beside the four before it and a fork of none: group
1's replays a reference as a bbox multiset, group 3's a scalar, group
4's an owning layer's count and area, group 5's an edge SET. Group 7's
answer is a set of EDGE PAIRS -- two edges and a symmetry flag per
marker -- and comparing it needs a fifth thing.

WHAT IT REPLAYS, it inherits: the oracle half -- ``assert_matrix``,
``receivers`` and ``assert_answers`` over
``data/<command>/klayout_0_30_9.json`` -- is the unit suite's
``_flatoracle.PairOracle``, subclassed here, not copied, so the two
halves cannot drift apart. The unit suite runs that half on every
change (``test_flatoracle_<command>.py``); this tree adds the cost.

WHAT IT BOUNDS. The correctness corpus TILED: its twelve blocks -- one
kernel predicate each, from the 0.4-wide wire to the off-grid donut --
stamped on a 20 x 20 grid out of the fixture's own ring lists, 14,800
rings in one flat cell. Every violation class recurs 400 times, so the
timed command does the whole kernel's work in proportion, and a wrong
answer fails the replay loudly rather than looking plausible.
"""

import os
import sys
import time

import _devicecost

TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if not os.path.isdir(UNIT):
    raise RuntimeError("unit-suite helpers not found at " + UNIT)
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _cmdpairs as cp                                        # noqa: E402
import _gdsgen                                                # noqa: E402
from _flatoracle import PairOracle                            # noqa: E402

# THE PERF SUBJECT: the corpus's rings on a COLS x ROWS grid.
COLS, ROWS = 20, 20
TILES = COLS * ROWS
X_PITCH = 11 * cp.TILE
Y_PITCH = 10000
A_LAYER, B_LAYER = (1, 0), (2, 0)
TOP = "PERF"

# The wall budget is a measurement on THIS subject times a margin, plus
# an absolute floor so a fast command is not gated on scheduler noise.
# Wide on purpose: this bound exists to catch a REGRESSION, and the
# optimization phase re-derives it from a settled number.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 2.0
SOURCE = ("calibrated 2026-09-04 on THIS subject: the corpus tiled 20 x 20, "
          "one process, in call order")


def peak_gb():
    """This process's peak resident set so far, in GiB."""
    return _devicecost.peak_gb()


def write_case(path, fixture=None):
    """Write the tiled subject, streamed row by row.

    Parameters
    ----------
    path : str
        Destination GDS.
    fixture : dict, optional
        Any of the group's fixtures; they share the rings.

    Returns
    -------
    str
        The path written.
    """
    fixture = fixture or cp.load("width")
    dbu = fixture["dbu_per_um"]
    rings = [(r["layer"], r["datatype"], [tuple(p) for p in r["points"]])
             for r in fixture["rings"]]
    head = (_gdsgen.library(b"", end_library=False, user_per_db=1.0 / dbu,
                            metres_per_db=1e-6 / dbu)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(head)
        for r in range(ROWS):                            # loop-ok: slab
            dy = r * Y_PITCH
            out = []
            for c in range(COLS):                        # loop-ok: slab
                dx = c * X_PITCH
                for layer, datatype, pts in rings:       # loop-ok: slab
                    out.append(_gdsgen.boundary(
                        layer, datatype, [(x + dx, y + dy) for x, y in pts]))
            handle.write(b"".join(out))
        handle.write(tail)
    return path


class PairCheck(PairOracle):
    """One edge-pair command's committed oracle and its calibrated bound.

    The oracle half -- ``assert_matrix``, ``receivers`` and
    ``assert_answers`` -- is the unit suite's ``_flatoracle.PairOracle``
    and is inherited, not copied.
    """

    __slots__ = ("per_tile_us", "time_budget_s", "memory_budget_gb")

    def __init__(self, command, categories, per_tile_us, memory_budget_gb):
        """Bind one command's fixture and its two budgets.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.
        per_tile_us : float
            What the calibration measured, per corpus TILE (37 rings).
        memory_budget_gb : float
            How much the command may add to the process peak.
        """
        super().__init__(command, categories)
        self.per_tile_us = float(per_tile_us)
        self.time_budget_s = (per_tile_us * TILES * 1e-6 * TIME_MARGIN
                              + TIME_FLOOR_S)
        self.memory_budget_gb = float(memory_budget_gb)

    def assert_cost(self, call, label):
        """Time one command against its calibrated budget.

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
            f"{label} over {TILES} tiles took {elapsed:.4f} s against a "
            f"budget of {self.time_budget_s:.4f} s ({self.per_tile_us} us/tile "
            f"x {TIME_MARGIN} + {TIME_FLOOR_S} s); source={SOURCE}")
        assert grew <= _devicecost.budget(self.memory_budget_gb, grew, f"{label} peak GiB"), (
            f"{label} over {TILES} tiles grew the process peak by "
            f"{grew:.4f} GiB against a budget of "
            f"{self.memory_budget_gb:.4f} GiB; source={SOURCE}")
        return got
